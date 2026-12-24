"""Verify vLLM's recovery policy when part of an external prefix is lost.

A single-table engine reports invalid block IDs and recomputes from the first
missing block. The surviving head blocks must still be bit-exact. A hybrid
engine reports the failed request ID. The scheduler either finishes it with
an error or discards the load and recomputes from an empty prefix.
"""

import logging
import os
import unittest
from types import SimpleNamespace
from urllib.parse import urlparse

import requests
from e2e_lib import (
    ScenarioEnv,
    capture_keys,
    compare_captures,
    make_base_prompts,
    send_completions,
    tokenize,
    wait_for_captures,
    wait_for_prefix_cached,
)
from lib_utils import SERVED_MODEL_NAME

logger = logging.getLogger("vllm_e2e")


def get_block_files(
    manager_uri: str,
    instance_id: str,
    token_ids: list[int],
    spec_name: str | None = None,
) -> list[str]:
    """Per-manager-block storage file paths, in block order, from the manager's
    getCacheLocation response.

    Hybrid scenarios select an attention shard so the affected request needs
    the selected spec at every block. Single-table scenarios use a spec from
    the intersection of the returned locations.
    """
    r = requests.post(
        f"{manager_uri}/api/getCacheLocation",
        json={
            "trace_id": "e2e_block_files",
            "token_ids": token_ids,
            "instance_id": instance_id,
            "query_type": "QT_PREFIX_MATCH",
            "block_mask": {"offset": 0},
        },
        timeout=10,
    )
    r.raise_for_status()
    locations = r.json().get("locations", [])
    if spec_name is None:
        # Each single-table attention shard is present at every block.
        common = None
        for location in locations:
            names = {s["name"] for s in location.get("location_specs", [])}
            common = names if common is None else (common & names)
        assert common, f"no spec is common to all {len(locations)} locations"
        spec_name = min(common)
        logger.info(
            "using spec %s (present on all %d blocks)", spec_name, len(locations)
        )
    files = []
    for location in locations:
        for spec in location.get("location_specs", []):
            if spec["name"] == spec_name:
                # uri: file://<path>?size=...
                files.append(urlparse(spec["uri"]).path)
    return files


MAX_COMPLETION_TOKENS = 8
OBSERVATION = r"load failure observation req=(\S+) (\w+)=(.+)$"


def request_completion(base_url, prompt_ids):
    return requests.post(
        f"{base_url}/v1/completions",
        json={
            "model": SERVED_MODEL_NAME,
            "prompt": prompt_ids,
            "max_tokens": MAX_COMPLETION_TOKENS,
            "temperature": 0,
            "ignore_eos": True,
            "return_token_ids": True,
        },
        timeout=300,
    )


def completion_tokens(case, response):
    case.assertEqual(response.status_code, 200, response.text)
    choice = response.json()["choices"][0]
    case.assertEqual(choice["finish_reason"], "length")
    tokens = choice["token_ids"]
    case.assertEqual(len(tokens), MAX_COMPLETION_TOKENS)
    return tokens


def assert_hybrid_outcome(
    case,
    observations,
    policy,
    response,
    kept_tokens,
    kept_files,
    deleted_files,
    reference,
):
    loads = [
        (req_id, int(value)) for req_id, event, value in observations if event == "load"
    ]
    case.assertEqual(len(loads), 1, f"expected one external load: {observations}")
    req_id, load_tokens = loads[0]
    case.assertGreater(load_tokens, kept_tokens, f"{req_id} loaded only intact blocks")

    def values(event):
        return [
            value
            for observed_id, name, value in observations
            if observed_id == req_id and name == event
        ]

    case.assertTrue(
        set(values("read_success")) & kept_files,
        f"{req_id} did not read any retained block of the selected spec",
    )
    case.assertTrue(
        set(values("read_failure")) & deleted_files,
        f"{req_id} did not fail an SDK read of a deleted block",
    )
    case.assertEqual(
        values("receipt"), ["True"], f"{req_id} did not finish a failed load"
    )
    if policy == "fail":
        case.assertEqual(values("finish"), ["FINISHED_ERROR"], req_id)
        case.assertEqual(values("retry"), [], req_id)
        case.assertEqual(values("prefill_start"), [], req_id)
        case.assertEqual(response.status_code, 500, response.text)
        body = response.json()
        case.assertTrue(body.get("error", body).get("message"), body)
    else:
        # The match hook sees a block-aligned local hit. The scheduler's
        # dispatched prefill start also catches any retained partial block.
        case.assertEqual(set(values("retry")), {"0,0,0,False"}, req_id)
        case.assertEqual(values("prefill_start"), ["0"], req_id)
        case.assertEqual(values("finish"), ["FINISHED_LENGTH_CAPPED"], req_id)
        case.assertEqual(completion_tokens(case, response), reference, req_id)


class TestLoadFailure(unittest.TestCase):
    def test_load_failure(self):
        self.run_load_failure("recompute")

    def test_hybrid_load_failure_fail(self):
        self.run_load_failure("fail")

    def run_load_failure(self, policy):
        env = ScenarioEnv(
            f"load_failure_{policy}",
            extra_config_overrides={
                "block_per_load_task": 1,
                "block_per_save_task": 4,
                "staging_pool_blocks": 32,
            },
            key_count_per_file=1,  # one file per block -> per-block failures
            kv_load_failure_policy=policy,
        )
        try:
            expected_plan = os.environ.get("KVCM_E2E_EXPECT_PLAN")
            if expected_plan:
                self.assertTrue(env.hybrid, "expected a hybrid fault scenario")
            if policy == "fail" and not env.hybrid:
                self.skipTest("request-level failure scenario requires a hybrid model")
            if env.hybrid:
                env.connector_name = "LoadFailureConnector"
            env.start_manager()
            vllm = env.start_vllm(log_suffix="_p1" if env.hybrid else "")
            attention_spec = None
            if env.hybrid:
                recovery = env.scan_connector_logs(
                    r"load failure scenario request-level recovery enabled=(True|False)",
                    log_suffix="_p1",
                )
                self.assertEqual(
                    len(recovery), 1, "missing or repeated scheduler capability report"
                )
                if recovery == [("False",)]:
                    if expected_plan or os.environ.get("VLLM_KV_CACHE_LAYOUT") == "BLNHC":
                        self.fail("hybrid fault scenario requires request-level failure reporting")
                    self.skipTest("vLLM lacks request-level hybrid load failure recovery")
                specs = env.scan_connector_logs(
                    r"load failure scenario attention spec=(\w+)", log_suffix="_p1"
                )
                self.assertEqual(len(specs), 1, "expected one attention spec to fault")
                attention_spec = specs[0][0]
            mbs = env.manager_block_size()
            if expected_plan:
                self.assertEqual(mbs, int(expected_plan.split(",", 1)[0]))

            prompt = make_base_prompts(1, env.hybrid)[0]
            suffix = " Now answer: what is 2+2?"
            toks = tokenize(vllm.base_url(), prompt)
            save_blocks = len(toks) // mbs
            self.assertGreaterEqual(save_blocks, 2)

            # The hybrid case uses explicit IDs so the cold and faulted runs
            # share the exact same token sequence and saved prefix.
            send_completions(vllm.base_url(), [toks if env.hybrid else prompt])
            if not env.hybrid:
                wait_for_captures(
                    env.capture_dir,
                    "ref",
                    expected=env.tp_size * save_blocks,
                    timeout=180,
                )
            self.assertTrue(
                wait_for_prefix_cached(
                    env.manager.manager_uri(),
                    env.instance_id,
                    toks,
                    min_blocks=save_blocks,
                )
            )

            if env.hybrid:
                reload_ids = toks + tokenize(vllm.base_url(), suffix)
                reference = None
                if policy == "recompute":
                    env.connector_name = None
                    cold = env.restart_vllm(log_suffix="_ref")
                    reference = completion_tokens(
                        self, request_completion(cold.base_url(), reload_ids)
                    )
                    env.connector_name = "LoadFailureConnector"

            # ---- Sabotage: delete the tail half of the blocks' files. The
            # head blocks remain readable to exercise a partially failed load.
            files = get_block_files(
                env.manager.manager_uri(), env.instance_id, toks, attention_spec
            )
            self.assertEqual(len(files), save_blocks)
            keep = save_blocks // 2
            deleted_files = set(files[keep:])
            for path in files[keep:]:
                os.remove(path)
            logger.info(
                "deleted %d/%d block files (kept blocks 0..%d)",
                save_blocks - keep,
                save_blocks,
                keep - 1,
            )

            if env.hybrid:
                vllm = env.restart_vllm(log_suffix="_p2")
                response = request_completion(vllm.base_url(), reload_ids)
                observations = env.scan_connector_logs(OBSERVATION, log_suffix="_p2")
                assert_hybrid_outcome(
                    self,
                    observations,
                    policy,
                    response,
                    keep * mbs,
                    set(files[:keep]),
                    deleted_files,
                    reference,
                )
                # A distinct request still completes on the same engine.
                completion_tokens(self, request_completion(vllm.base_url(), [toks[-1]]))
                return

            response = send_completions(vllm.base_url(), [prompt + suffix])[0]
            self.assertTrue(response["choices"][0]["text"])
            healthy = send_completions(vllm.base_url(), ["engine alive?"])[0]
            self.assertTrue(healthy["choices"][0]["text"])
            self.assertTrue(
                env.scan_connector_logs(r"load task failed"),
                "deleted blocks did not cause a load failure",
            )

            # Full-attention: vLLM was told about the invalid blocks...
            reported = env.scan_connector_logs(r"block_ids_with_load_errors")
            self.assertTrue(reported, "failed loads were not reported to vLLM")

            # ...and every surviving head block's loaded KV is bit-exact,
            # while any mismatch belongs to a deleted (recomputed) block.
            # Key sets cover every tp rank: the sabotage deletes one rank's
            # files, but vLLM's invalid-block truncation is rank-global, so
            # on the other ranks the tail blocks are loaded and then
            # recomputed over -- their captures mismatch in low bits (a
            # different attention kernel path), which is exactly the
            # "recomputed" disposition, not a transfer failure.
            wait_for_captures(
                env.capture_dir, "loaded", expected=env.tp_size * keep, timeout=180
            )
            report = compare_captures(env.capture_dir)
            kept_keys = capture_keys(toks, mbs, env.tp_size, keep)
            deleted_keys = capture_keys(toks, mbs, env.tp_size, save_blocks) - kept_keys
            failed_keys = {f["key"] for f in report["failures"]}
            self.assertFalse(
                failed_keys & kept_keys,
                f"surviving loaded blocks mismatched: {failed_keys & kept_keys}",
            )
            self.assertTrue(
                failed_keys <= deleted_keys,
                f"mismatches outside the deleted blocks: {failed_keys - deleted_keys}",
            )
            matched_kept = kept_keys & set(report["matched_keys"])
            self.assertEqual(
                len(matched_kept),
                keep * env.tp_size,
                f"only {len(matched_kept)}/{keep * env.tp_size} surviving "
                f"blocks verified",
            )
        finally:
            env.stop()


class TestHybridOutcomeAssertions(unittest.TestCase):
    def setUp(self):
        self.tokens = list(range(MAX_COMPLETION_TOKENS))
        self.deleted = "/cache/rank 0/missing"
        self.load = ("affected", "load", "32")
        self.read_success = ("affected", "read_success", "/cache/intact")
        self.read_failure = ("affected", "read_failure", self.deleted)
        self.receipt = ("affected", "receipt", "True")
        self.failed = ("affected", "finish", "FINISHED_ERROR")
        self.ok = self.response(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "token_ids": self.tokens,
                    }
                ]
            },
        )
        self.error = self.response(500, {"error": {"message": "generation failed"}})

    @staticmethod
    def response(status_code, body):
        return SimpleNamespace(
            status_code=status_code, text=str(body), json=lambda: body
        )

    def check_outcome(self, observations, policy="fail", response=None, kept_tokens=16):
        if response is None:
            response = self.error if policy == "fail" else self.ok
        assert_hybrid_outcome(
            self,
            observations,
            policy,
            response,
            kept_tokens,
            {"/cache/intact"},
            {self.deleted},
            self.tokens,
        )

    def test_fail_requires_an_error_for_the_affected_request(self):
        observations = [
            self.load,
            self.read_success,
            self.read_failure,
            self.receipt,
            self.failed,
        ]
        self.check_outcome(observations)
        with self.assertRaises(AssertionError):
            self.check_outcome(observations, response=self.ok)
        with self.assertRaises(AssertionError):
            self.check_outcome(
                [*observations[:-1], ("unrelated", "finish", "FINISHED_ERROR")]
            )

    def test_recompute_requires_zero_cache_hits_and_the_cold_tokens(self):
        finished = ("affected", "finish", "FINISHED_LENGTH_CAPPED")
        replayed = ("affected", "retry", "0,0,0,False")
        prefill = ("affected", "prefill_start", "0")
        observations = [
            self.load,
            self.read_success,
            self.read_failure,
            self.receipt,
            finished,
        ]
        self.check_outcome([*observations, replayed, prefill], "recompute")
        for retry in (
            ("affected", "retry", "16,0,0,False"),
            ("affected", "retry", "0,16,0,False"),
            ("affected", "retry", "0,0,16,True"),
            ("unrelated", "retry", "0,0,0,False"),
        ):
            with self.subTest(retry=retry), self.assertRaises(AssertionError):
                self.check_outcome([*observations, retry, prefill], "recompute")
        for actual in (
            ("affected", "prefill_start", "7"),
            ("unrelated", "prefill_start", "0"),
        ):
            with self.subTest(actual=actual), self.assertRaises(AssertionError):
                self.check_outcome([*observations, replayed, actual], "recompute")
        self.tokens = self.tokens[::-1]
        with self.assertRaises(AssertionError):
            self.check_outcome([*observations, replayed, prefill], "recompute")

    def test_worker_failure_requires_a_correlated_scheduler_receipt(self):
        for receipt in (
            None,
            ("unrelated", "receipt", "True"),
            ("affected", "receipt", "False"),
        ):
            observations = [
                self.load,
                self.read_success,
                self.read_failure,
                self.failed,
            ]
            if receipt:
                observations.append(receipt)
            with self.subTest(receipt=receipt), self.assertRaises(AssertionError):
                self.check_outcome(observations)

    def test_all_failed_or_unrelated_success_is_not_partial_recovery(self):
        for head in (
            ("affected", "read_failure", "/cache/intact"),
            ("another", "read_success", "/cache/intact"),
            ("affected", "read_success", "/cache/different-spec"),
        ):
            with self.subTest(head=head), self.assertRaises(AssertionError):
                self.check_outcome(
                    [self.load, head, self.read_failure, self.receipt, self.failed]
                )

    def test_plan_failure_or_another_read_cannot_stand_in_for_the_deleted_tail(self):
        observations = [self.load, self.read_success, self.receipt, self.failed]
        for observed in (
            None,
            ("affected", "read_failure", "/cache/intact"),
            ("unrelated", "read_failure", self.deleted),
        ):
            readings = [] if observed is None else [observed]
            with self.subTest(observed=observed), self.assertRaises(AssertionError):
                self.check_outcome([*observations, *readings])
        with self.assertRaises(AssertionError):
            self.check_outcome([*observations, self.read_failure], kept_tokens=32)


if __name__ == "__main__":
    unittest.main()
