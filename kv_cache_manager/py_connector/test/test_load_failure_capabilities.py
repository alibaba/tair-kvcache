"""External load admission and rank-level failure reporting with CPU stubs."""

import unittest
from dataclasses import dataclass, field, make_dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from kv_cache_manager.py_connector.test.vllm_stubs import (
    AttentionSpec,
    FakeLocationQueries,
    KVCacheGroup,
    KVConnectorOutput,
    KVConnectorTransferResults,
    LayerMLAAttentionSpec,
    make_extra_config,
    make_connector as make_worker,
)
from kv_cache_manager.py_connector.common.tp_coordinator import (
    CoordinateMsgSerializer,
    LoadBlockFinishedEvent,
    LoadCompletion,
    LoadContext,
    LoadId,
)
from kv_cache_manager.py_connector.test.test_scheduler_state import (
    FakeRequest,
    alloc,
    fake_scheduler_output,
)
from kv_cache_manager.py_connector.vllm import v1_connector
from kv_cache_manager.py_connector.vllm.data_transfer import DataTransferManager
from kv_cache_manager.py_connector.vllm.metadata import (
    LoadRequest,
    TairKvCacheConnectorMetadata,
)
from kv_cache_manager.py_connector.vllm.vllm_common import PageGroupMeta
from vllm.distributed.kv_transfer.kv_connector.v1 import base
from vllm.v1 import kv_cache_interface, outputs
from vllm.v1.kv_cache_interface import MLAAttentionSpec

FullAttentionSpec = getattr(kv_cache_interface, "FullAttentionSpec")
MambaSpec = getattr(kv_cache_interface, "MambaSpec")


@dataclass(slots=True)
class LegacyOutput:
    finished_sending: set[str] | None = None
    finished_recving: set[str] | None = None
    invalid_block_ids: set[int] = field(default_factory=set)


class TestExternalLoadAdmission(unittest.TestCase):
    def make_connector(
        self,
        groups,
        *,
        hook=True,
        transfer_envelope=KVConnectorTransferResults,
        output_envelope=KVConnectorOutput,
        block_hook=True,
        mla_spec=MLAAttentionSpec,
        reclaim_window=None,
        force_hybrid_support=False,
        hash_block_size=16,
    ):
        with (
            patch.object(base, "KVConnectorTransferResults", transfer_envelope),
            patch.object(outputs, "KVConnectorOutput", output_envelope),
            patch.object(
                base.KVConnectorBase_V1,
                "get_transfer_results",
                getattr(base.KVConnectorBase_V1, "get_transfer_results")
                if hook
                else None,
            ),
            patch.object(
                base.KVConnectorBase_V1,
                "get_block_ids_with_load_errors",
                getattr(base.KVConnectorBase_V1, "get_block_ids_with_load_errors")
                if block_hook
                else None,
            ),
            patch.object(kv_cache_interface, "MLAAttentionSpec", mla_spec),
            patch.object(v1_connector, "KvCacheManagerClient"),
            patch.object(v1_connector, "TpCoordinatorClient"),
        ):
            connector = v1_connector.TairKvCacheConnector(
                MagicMock(
                    kv_transfer_config=SimpleNamespace(
                        kv_connector_extra_config={
                            "instance_group": "test",
                            "location_reclaim_window_seconds": reclaim_window,
                            "instance_id": "test",
                            "manager_uri": "unused",
                            "coordinator_base_port": 5000,
                            "force_hybrid_support": force_hybrid_support,
                        }
                    ),
                    model_config=SimpleNamespace(
                        dtype="float16", served_model_name="test"
                    ),
                    parallel_config=SimpleNamespace(
                        pipeline_parallel_size=1,
                        tensor_parallel_size=2,
                        data_parallel_size=1,
                    ),
                    cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
                    scheduler_config=SimpleNamespace(async_scheduling=False),
                    num_speculative_tokens=0,
                ),
                base.KVConnectorRole.SCHEDULER,
                MagicMock(
                    kv_cache_groups=groups,
                    kv_cache_layout="BLNHC",
                    cache_hit_alignment_tokens=16,
                    hash_block_size=hash_block_size,
                ),
            )
        self.addCleanup(connector.shutdown)
        self.assertIsInstance(connector, base.SupportsHMA)
        core = connector.connector_scheduler
        assert core is not None
        locations = [
            {
                "location_specs": [
                    {
                        "name": v1_connector.spec_name(
                            rank, meta.group_idx, whole_page=core._whole_page_mode
                        ),
                        "uri": "unused",
                    }
                    for rank in range(2)
                    for meta in connector._group_metas
                ]
            }
        ]
        queries = MagicMock(wraps=FakeLocationQueries(locations))
        core._location_query_manager = queries
        return connector, queries

    @staticmethod
    def group(spec=FullAttentionSpec, *, drafter=False):
        return SimpleNamespace(
            layer_names=["layer"], kv_cache_spec=spec(16, 128), is_eagle_group=drafter
        )

    def assert_gated(self, connector, queries, tables):
        req = FakeRequest("historical-hit", list(range(64)))
        self.assertEqual(connector.get_num_new_matched_tokens(req, 16), (0, False))
        queries.get_locations_for_query.assert_not_called()
        alloc(connector, req, 0, tables)
        core = connector.connector_scheduler
        assert core is not None
        ledger = core._tracked[req.request_id]
        self.assertEqual(ledger.local_matched_token_num, 16)
        self.assertEqual(ledger.remote_matched_token_num, 0)
        self.assertEqual(core._waiting_to_load_requests, [])
        return req

    def assert_admitted(self, connector, queries, tables, *, request_failure):
        req = FakeRequest("hit", list(range(64)))
        self.assertEqual(connector.get_num_new_matched_tokens(req, 0), (16, True))
        queries.get_locations_for_query.assert_called_once_with(req, 0)
        alloc(connector, req, 16, tables)
        core = connector.connector_scheduler
        assert core is not None
        (load,) = core._waiting_to_load_requests
        self.assertEqual(load.report_request_failure, request_failure)

    def test_legacy_drafter_table_counts_even_when_not_transferred(self):
        connector, queries = self.make_connector(
            [self.group(), self.group(drafter=True)],
            hook=False,
        )
        self.assertEqual(len(connector._group_metas), 1)
        req = self.assert_gated(connector, queries, [[10, 11], [20, 21]])
        core = connector.connector_scheduler
        assert core is not None
        with patch.object(core._http_executor, "submit") as submit:
            meta = core.build_connector_meta(
                fake_scheduler_output(num_scheduled={req.request_id: 32})
            )
        submit.assert_called_once()
        self.assertEqual(
            submit.call_args.args[:4],
            (core.start_save_kvcache_async, req.request_id, list(range(32)), 2),
        )
        self.assertFalse(meta.to_load_requests)
        queries.get_locations_for_query.assert_not_called()

    def test_missing_public_request_contract_disables_hybrid_queries(self):
        for capability in (
            {"hook": False},
            {"transfer_envelope": None},
            {"transfer_envelope": LegacyOutput},
            {"output_envelope": LegacyOutput},
            {
                "output_envelope": make_dataclass(
                    "NoReceive", ["failed_recving", "finished_sending"]
                )
            },
        ):
            with self.subTest(capability=capability):
                connector, queries = self.make_connector(
                    [self.group(), self.group(MambaSpec)],
                    reclaim_window=60,
                    force_hybrid_support=True,
                    **capability,
                )
                self.assertFalse(connector._supports_request_load_failures)
                self.assert_gated(connector, queries, [[10, 11], [20, 21]])

    def test_release_contract_admits_hybrid_with_public_layer_specs(self):
        connector, queries = self.make_connector(
            [
                KVCacheGroup({"attn": AttentionSpec()}),
                KVCacheGroup({"state": MambaSpec(16, 32)}),
            ]
        )
        self.assertIsInstance(connector._group_metas[0], PageGroupMeta)
        self.assertEqual(connector._group_metas[1].per_block_bytes, 32)
        self.assert_admitted(connector, queries, [[10], [20]], request_failure=True)

    def test_release_groups_keep_the_original_table_index(self):
        connector, queries = self.make_connector(
            [
                KVCacheGroup({}, enable_kv_transfer=False),
                KVCacheGroup({"attn": AttentionSpec()}),
            ]
        )
        self.assertEqual([meta.group_idx for meta in connector._group_metas], [1])
        self.assert_admitted(connector, queries, [[10], [20]], request_failure=True)

    def test_legacy_single_table_attention_and_mla_keep_block_recovery(self):
        for spec in (FullAttentionSpec, MLAAttentionSpec):
            with self.subTest(spec=spec):
                connector, queries = self.make_connector(
                    [self.group(spec)],
                    hook=False,
                    output_envelope=LegacyOutput,
                )
                self.assert_admitted(connector, queries, [[10]], request_failure=False)

    def test_release_single_table_attention_and_mla_keep_block_recovery(self):
        for spec in (AttentionSpec(), LayerMLAAttentionSpec()):
            with self.subTest(spec=spec):
                connector, queries = self.make_connector(
                    [KVCacheGroup({"layer": spec})],
                    mla_spec=LayerMLAAttentionSpec,
                )
                self.assertNotIsInstance(connector._group_metas[0], PageGroupMeta)
                self.assert_admitted(connector, queries, [[10]], request_failure=False)

    def test_release_token_path_preserves_cache_key_eligibility(self):
        connector, queries = self.make_connector(
            [KVCacheGroup({"attn": AttentionSpec()})]
        )
        req = FakeRequest("salted", list(range(64)))
        setattr(req, "cache_salt", "private-cache")
        self.assertEqual(connector.get_num_new_matched_tokens(req, 0), (0, False))
        queries.get_locations_for_query.assert_not_called()
        alloc(connector, req, 0, [[10, 11]])
        core = connector.connector_scheduler
        assert core is not None
        with patch.object(core._http_executor, "submit") as submit:
            core.build_connector_meta(
                fake_scheduler_output(num_scheduled={req.request_id: 32})
            )
        submit.assert_not_called()

    def test_legacy_engine_without_block_failure_delivery_cannot_admit_load(self):
        for option in (
            {"block_hook": False},
            {"output_envelope": KVConnectorTransferResults},
        ):
            with self.subTest(option=option):
                connector, queries = self.make_connector(
                    [self.group()], hook=False, **option
                )
                self.assert_gated(connector, queries, [[10]])

    def test_single_table_whole_pages_require_request_failure_and_alignment(self):
        group = KVCacheGroup(
            {
                "a": AttentionSpec(real_page_size_bytes=128),
                "b": AttentionSpec(real_page_size_bytes=192),
            }
        )
        for option in ({}, {"output_envelope": LegacyOutput}, {"hash_block_size": 8}):
            with self.subTest(option=option):
                connector, queries = self.make_connector([group], **option)
                self.assertEqual(connector._group_metas[0].per_block_bytes, 320)
                if option:
                    self.assert_gated(connector, queries, [[10]])
                else:
                    self.assert_admitted(
                        connector, queries, [[10]], request_failure=True
                    )


class TestRankLoadFailures(unittest.TestCase):
    def test_any_rank_failure_reaches_the_engine_envelope(self):
        req_id = "hybrid-load"
        meta = TairKvCacheConnectorMetadata(epoch=9)
        meta.add_load_request(
            LoadRequest(
                req_id,
                [0],
                [{"location_specs": []}],
                [[10], [20]],
                report_request_failure=True,
            )
        )

        for failed_rank, no_plan in (
            (None, False),
            (0, False),
            (1, False),
            (1, True),
        ):
            with self.subTest(failed_rank=failed_rank, no_plan=no_plan):
                context = LoadContext()
                for rank in range(2):
                    worker = make_worker(num_state_groups=1, tp_size=2)
                    if rank == 0:
                        rank_zero = worker
                    worker._tp_rank = rank
                    worker._report_request_failure = True
                    worker._extra_config = make_extra_config(block_per_load_task=1)
                    worker._plan_group_transfers = MagicMock(
                        return_value=None if no_plan and rank == failed_rank else []
                    )
                    worker._iter_task_chunks = MagicMock(return_value=[()])
                    transfer = DataTransferManager.__new__(DataTransferManager)
                    transfer._coordinator_client = MagicMock()
                    worker._data_transfer = MagicMock(
                        create_load_done_callback=transfer.create_load_done_callback,
                    )
                    worker._data_transfer.submit_task.side_effect = (
                        lambda _, result, index, *, deadline: result.submit_result(
                            index, [True, rank != failed_rank]
                        )
                    )
                    worker.start_load_kv(MagicMock(), meta)
                    if no_plan and rank == failed_rank:
                        worker._data_transfer.submit_task.assert_not_called()
                    payload = transfer._coordinator_client.send.call_args.args[0]
                    event = CoordinateMsgSerializer.loads(payload).content
                    assert isinstance(event, LoadBlockFinishedEvent)
                    context.add_new_rank(event)
                self.assertEqual(context.get_size(), 2)
                rank_zero._coordinator_server = MagicMock()
                rank_zero._coordinator_server.drain_finished_tasks.return_value = (
                    [],
                    [
                        LoadCompletion(
                            LoadId(req_id, 9),
                            context.failed_block_idxs,
                            context.load_failed,
                        )
                    ],
                )
                shell = v1_connector.TairKvCacheConnector.__new__(
                    v1_connector.TairKvCacheConnector
                )
                shell.connector_worker = rank_zero
                shell._connector_metadata = meta
                result = shell.get_transfer_results(set())
                self.assertEqual(result.finished_recving, {req_id})
                self.assertEqual(
                    result.failed_recving,
                    {req_id} if failed_rank is not None else set(),
                )
                self.assertEqual(shell.get_block_ids_with_load_errors(), set())

    def test_incapable_rank_rejects_multitable_step_before_device_dispatch(self):
        meta = TairKvCacheConnectorMetadata(epoch=9)
        meta.add_load_request(
            LoadRequest(
                "hybrid",
                [0],
                [{"location_specs": []}],
                [[10], [20]],
                report_request_failure=True,
            )
        )
        for failed_rank in (0, 1):
            with self.subTest(failed_rank=failed_rank):
                for rank in range(2):
                    worker = make_worker(num_state_groups=1, tp_size=2)
                    worker._tp_rank = rank
                    worker._report_request_failure = rank != failed_rank
                    worker._plan_group_transfers = MagicMock(return_value=None)
                    transfer = DataTransferManager.__new__(DataTransferManager)
                    transfer._coordinator_client = MagicMock()
                    worker._data_transfer = MagicMock(
                        create_load_done_callback=transfer.create_load_done_callback
                    )
                    if rank == failed_rank:
                        with self.assertRaisesRegex(
                            RuntimeError,
                            f"rank {rank}: incompatible KV load failure protocol",
                        ):
                            worker.start_load_kv(MagicMock(), meta)
                        worker._plan_group_transfers.assert_not_called()
                        worker._data_transfer.submit_task.assert_not_called()
                        transfer._coordinator_client.send.assert_not_called()
                        self.assertEqual(worker._active_load_epochs, {})
                    else:
                        worker.start_load_kv(MagicMock(), meta)
                        message = transfer._coordinator_client.send.call_args.args[0]
                        event = CoordinateMsgSerializer.loads(message).content
                        assert isinstance(event, LoadBlockFinishedEvent)
                        self.assertTrue(event.load_failed)

    def test_incompatible_instruction_rejects_the_whole_step_before_submit(self):
        worker = make_worker(tp_size=2)
        worker._tp_rank = 1
        worker._data_transfer = MagicMock()
        meta = TairKvCacheConnectorMetadata(epoch=9)
        for request, report_request_failure in (("valid", False), ("mismatch", True)):
            meta.add_load_request(
                LoadRequest(
                    request,
                    [0],
                    [{"location_specs": []}],
                    [[31]],
                    report_request_failure=report_request_failure,
                )
            )
        with self.assertRaisesRegex(RuntimeError, "rank 1: .*mismatch"):
            worker.start_load_kv(MagicMock(), meta)
        worker._data_transfer.create_load_done_callback.assert_not_called()
        worker._data_transfer.submit_task.assert_not_called()

    def test_incapable_rank_cannot_drop_a_legacy_block_failure(self):
        worker = make_worker(tp_size=2)
        worker._report_block_failure = False
        worker._data_transfer = MagicMock()
        meta = TairKvCacheConnectorMetadata(epoch=9)
        meta.add_load_request(
            LoadRequest("block-load", [0], [{"location_specs": []}], [[31]])
        )
        with self.assertRaisesRegex(RuntimeError, "rank 0: .*block-load"):
            worker.start_load_kv(MagicMock(), meta)
        self.assertEqual(worker._active_load_epochs, {})
        worker._data_transfer.submit_task.assert_not_called()

    def test_missing_failure_field_cannot_return_a_successful_receive(self):
        worker = MagicMock()
        worker.get_finished.return_value = (set(), {"failed"})
        worker.get_failed_receives.return_value = {"failed"}
        shell = v1_connector.TairKvCacheConnector.__new__(
            v1_connector.TairKvCacheConnector
        )
        shell.connector_worker = worker
        shell._connector_metadata = TairKvCacheConnectorMetadata(epoch=9)
        with (
            patch.object(
                base,
                "KVConnectorTransferResults",
                LegacyOutput,
            ),
            self.assertRaisesRegex(RuntimeError, "cannot report failed KV receives"),
        ):
            shell.get_transfer_results(set())

    def test_legacy_completion_cannot_drop_request_failure(self):
        worker = MagicMock()
        worker.get_finished.return_value = (set(), {"failed"})
        worker.get_failed_receives.return_value = {"failed"}
        shell = v1_connector.TairKvCacheConnector.__new__(
            v1_connector.TairKvCacheConnector
        )
        shell.connector_worker = worker
        metadata = TairKvCacheConnectorMetadata(epoch=9)
        shell._connector_metadata = metadata

        with self.assertRaisesRegex(
            RuntimeError, "legacy get_finished cannot report failed KV receives"
        ):
            shell.get_finished(set())
        worker.get_finished.assert_called_once_with(set(), metadata)

    def test_legacy_completion_still_reports_block_failure(self):
        worker = make_worker()
        worker._active_load_epochs["failed"] = 9
        worker._coordinator_server = MagicMock()
        worker._coordinator_server.drain_finished_tasks.return_value = (
            [],
            [LoadCompletion(LoadId("failed", 9), [31])],
        )
        worker.wait_for_save = MagicMock()
        shell = v1_connector.TairKvCacheConnector.__new__(
            v1_connector.TairKvCacheConnector
        )
        shell.connector_worker = worker
        metadata = TairKvCacheConnectorMetadata(epoch=9)
        shell._connector_metadata = metadata

        self.assertEqual(shell.get_finished(set()), (set(), {"failed"}))
        self.assertEqual(shell.get_block_ids_with_load_errors(), {31})
        self.assertEqual(shell.get_block_ids_with_load_errors(), set())
        worker.wait_for_save.assert_called_once_with(metadata)


if __name__ == "__main__":
    unittest.main()
