"""Unit tests for the connector's scheduler-side logic.

Covers, against fake vLLM SchedulerOutput / Request objects:

* ``get_num_new_matched_tokens`` -- including the full-prompt external hit cap
  (a fully cached prompt must leave >= 1 token to recompute, otherwise vLLM's
  synchronous-load scheduling path asserts ``num_new_tokens > 0``);
* ``parse_block_mask_to_save_indices`` -- ``offset`` and ``bool_masks`` forms;
* ``_parse_groups`` -- full-attention single group, hybrid multi group, eagle
  group skip, unsupported spec error;
* ``build_connector_meta`` -- new request, cached deltas (``new_block_ids``
  None / non-None), preemption resume via both the 0.26 ``resumed_req_ids`` and
  the legacy ``resumed_from_preemption`` interfaces, save-threshold trigger,
  and the two ``request_finished`` paths (saves landed / in-flight).
"""

from array import array
import socket
import threading
import time
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, cast
from unittest.mock import MagicMock, patch

from kv_cache_manager.py_connector.common.tp_coordinator import (
    CoordinateMsgSerializer,
    EventDeliveryError,
    EventRejected,
    LoadBlockFinishedEvent,
    LoadCompletion,
    LoadId,
    RunningId,
    SaveContext,
    TpCoordinatorClient,
    TpCoordinatorServer,
)
from kv_cache_manager.py_connector.test.vllm_stubs import (
    STUBBED,
    make_connector,
    make_connector_scheduler,
    make_extra_config,
)
from kv_cache_manager.py_connector.vllm.connector_scheduler import RequestLedger
from kv_cache_manager.py_connector.vllm.data_transfer import (
    DataTransferManager,
    _StagingPool,
    kvcm_py_client,
)
from kv_cache_manager.py_connector.vllm.location_query_manager import (
    LocationQueryManager,
)
from kv_cache_manager.py_connector.vllm.transfer_types import (
    KVCacheInfo,
    PageTransferGroup,
    StateTransferGroup,
    TransferGroup,
)
import torch
from kv_cache_manager.py_connector.vllm.vllm_common import (
    AttentionGroupMeta,
    PageGroupMeta,
    StateGroupMeta,
    parse_groups,
)
from kv_cache_manager.py_connector.vllm.metadata import (
    FinishRequest,
    SaveRequest,
    LoadRequest,
    SavePinCompletions,
    TairKvCacheConnectorMetadata,
)
from kv_cache_manager.py_connector.vllm.v1_connector import TairKvCacheConnector
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1

if TYPE_CHECKING:
    from vllm.v1.request import Request


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
@dataclass
class FakeRequest:
    request_id: str
    prompt_token_ids: list
    output_token_ids: list = field(default_factory=list)
    num_computed_tokens: int = 0
    num_in_flight_tokens: int = 0

    @property
    def num_tokens(self):
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def all_token_ids(self):
        return self.prompt_token_ids + self.output_token_ids


def make_scheduler_connector(
    mbs=16, vllm_bs=None, locations=None, num_groups=1, num_state_groups=0, tp_size=1
):
    """ConnectorScheduler with the scheduler-loop state and a mocked query manager."""
    return make_connector_scheduler(
        manager_block_size=mbs,
        vllm_block_size=vllm_bs,
        num_groups=num_groups,
        num_state_groups=num_state_groups,
        tp_size=tp_size,
        locations=locations,
    )


def fake_scheduler_output(
    new_reqs=(),
    cached_req_ids=(),
    num_scheduled=None,
    new_block_ids=(),
    resumed_req_ids=frozenset(),
    legacy_resumed=None,
    block_state=None,
):
    """Build a fake SchedulerOutput. legacy_resumed switches the cached-reqs
    container to the pre-0.26 interface (resumed_from_preemption list, no
    resumed_req_ids attribute). block_state attaches the engine's state
    hand-off; an engine that has none leaves the attribute off entirely."""
    if legacy_resumed is not None:
        cached = SimpleNamespace(
            req_ids=list(cached_req_ids),
            resumed_from_preemption=list(legacy_resumed),
            new_block_ids=list(new_block_ids),
        )
    else:
        cached = SimpleNamespace(
            req_ids=list(cached_req_ids),
            resumed_req_ids=set(resumed_req_ids),
            new_block_ids=list(new_block_ids),
        )
    out = SimpleNamespace(
        scheduled_new_reqs=list(new_reqs),
        scheduled_cached_reqs=cached,
        num_scheduled_tokens=dict(num_scheduled or {}),
    )
    if block_state is not None:
        out.kv_connector_block_state = block_state
    return out


def block_state(offers, live):
    """Engine hand-off with the nightly's same-step table resolver."""
    return SimpleNamespace(boundary_state_offloads=offers, get_block_ids=live.get)


def make_locations(n):
    return [
        {"location_specs": [{"name": "tp0_g0", "uri": f"file://blk{i}"}]}
        for i in range(n)
    ]


def alloc(conn, req, ext_tokens, blocks):
    """Simulate update_state_after_alloc: vLLM allocated blocks (per group)
    for a match of ext_tokens."""
    conn.update_state_after_alloc(
        req,
        SimpleNamespace(get_block_ids=lambda: [list(b) for b in blocks]),
        ext_tokens,
    )


# --------------------------------------------------------------------------- #
# get_num_new_matched_tokens
# --------------------------------------------------------------------------- #
class TestGetNumNewMatchedTokens(unittest.TestCase):
    MBS = 16

    def _run(self, prompt_len, num_computed, num_locations):
        conn = make_scheduler_connector(
            mbs=self.MBS, locations=make_locations(num_locations)
        )
        conn._location_query_manager.last_computed_blocks = num_computed // self.MBS
        req = FakeRequest("r0", list(range(prompt_len)))
        matched, async_load = conn.get_num_new_matched_tokens(req, num_computed)
        return conn, matched, async_load

    def test_partial_hit_no_cap(self):
        conn, matched, async_load = self._run(4 * self.MBS + 5, 0, 4)
        self.assertEqual(matched, 4 * self.MBS)
        self.assertTrue(async_load)  # a pending load is reported as async
        self.assertEqual(conn._waiting_to_load_requests, [])
        req = FakeRequest("r0", list(range(4 * self.MBS + 5)))
        alloc(conn, req, matched, [[100, 101, 102, 103]])
        self.assertEqual(
            conn._waiting_to_load_requests[0].manager_block_idxes, [0, 1, 2, 3]
        )
        self.assertEqual(
            conn._waiting_to_load_requests[0].all_block_ids, [[100, 101, 102, 103]]
        )

    def test_full_hit_capped_to_leave_one_token(self):
        # Prompt is exactly 4 manager blocks, all externally cached: the last
        # block must be dropped so vLLM still schedules >= 1 new token.
        conn, matched, _ = self._run(4 * self.MBS, 0, 4)
        self.assertEqual(matched, 3 * self.MBS)
        req = FakeRequest("r0", list(range(4 * self.MBS)))
        alloc(conn, req, matched, [[100, 101, 102]])
        self.assertEqual(
            conn._waiting_to_load_requests[0].manager_block_idxes, [0, 1, 2]
        )
        # The ledger counts only the blocks actually treated as hit.
        self.assertEqual(conn._tracked["r0"].has_saved_block_num, 3)

    def test_full_hit_with_local_prefix(self):
        # 2 blocks locally computed + 2 remote = whole prompt -> drop one remote.
        conn, matched, _ = self._run(4 * self.MBS, 2 * self.MBS, 2)
        self.assertEqual(matched, self.MBS)
        req = FakeRequest("r0", list(range(4 * self.MBS)))
        alloc(conn, req, matched, [[100, 101, 102]])
        self.assertEqual(conn._waiting_to_load_requests[0].manager_block_idxes, [2])

    def test_single_block_full_hit_degrades_to_zero(self):
        conn, matched, async_load = self._run(self.MBS, 0, 1)
        self.assertEqual(matched, 0)
        self.assertFalse(async_load)
        self.assertEqual(conn._waiting_to_load_requests, [])

    def test_no_locations(self):
        conn, matched, async_load = self._run(100, 0, 0)
        self.assertEqual(matched, 0)
        self.assertFalse(async_load)

    def test_query_in_flight_answers_none(self):
        # The manager query runs async; until it lands the connector answers
        # None, vLLM re-asks next step instead of blocking the scheduler loop.
        conn = make_scheduler_connector(mbs=self.MBS, locations=None)  # in flight
        req = FakeRequest("r0", list(range(4 * self.MBS + 5)))
        matched, async_load = conn.get_num_new_matched_tokens(req, 0)
        self.assertIsNone(matched)
        self.assertFalse(async_load)
        self.assertEqual(conn._waiting_to_load_requests, [])
        # No request state exists while the query is pending: the match hook
        # is a pure query now; the ledger starts at the first allocation.
        self.assertNotIn("r0", conn._tracked)

    def test_requery_after_load_failure_skips_external(self):
        # A failed load comes back to the scheduler as invalid block ids
        # (update_connector_output); the re-query under kv_load_failure_policy
        # =recompute must not re-match: the manager still advertises the
        # blocks whose bytes are gone, and re-matching loops
        # fail -> reschedule forever.
        conn = make_scheduler_connector(mbs=self.MBS, locations=make_locations(2))
        req = FakeRequest("r0", list(range(4 * self.MBS + 5)))
        matched, _ = conn.get_num_new_matched_tokens(req, 0)
        self.assertEqual(matched, 2 * self.MBS)
        # vLLM allocates blocks for the load attempt; the load then fails.
        alloc(conn, req, matched, [[100, 101, 102]])
        conn.update_connector_output(SimpleNamespace(invalid_block_ids={101}))
        self.assertIn("r0", conn._load_failed)
        # Retry: same request re-enters the waiting queue with 0 computed.
        matched2, async2 = conn.get_num_new_matched_tokens(req, 0)
        self.assertEqual(matched2, 0)
        self.assertFalse(async2)
        self.assertEqual(len(conn._waiting_to_load_requests), 1)  # no new load

    def test_preempted_requery_keeps_external_match(self):
        # Preemption alone is not a failure: the loaded KV is healthy, only
        # the scheduling position was lost, so the re-query matches again
        # (single-table shapes only -- multi-table cannot tell failure from
        # preemption, see test_hybrid_load_attempt_burns_the_match).
        conn = make_scheduler_connector(mbs=self.MBS, locations=make_locations(2))
        req = FakeRequest("r0", list(range(4 * self.MBS + 5)))
        matched, _ = conn.get_num_new_matched_tokens(req, 0)
        alloc(conn, req, matched, [[100, 101, 102]])
        conn.update_connector_output(SimpleNamespace(invalid_block_ids=set()))
        matched2, _ = conn.get_num_new_matched_tokens(req, 0)
        self.assertEqual(matched2, matched)  # re-matched, not fast-failed
        alloc(conn, req, matched2, [[100, 101, 102]])
        self.assertEqual(len(conn._waiting_to_load_requests), 2)

    def test_hybrid_load_attempt_burns_the_match(self):
        # Hybrid load failures cannot be reported to vLLM (single-group
        # invalid-block recovery only), so no explicit signal exists: any
        # allocation for an external hint burns the match conservatively.
        conn = make_scheduler_connector(
            mbs=self.MBS,
            num_groups=1,
            num_state_groups=1,
            locations=hybrid_locations([True, True]),
        )
        req = FakeRequest("r0", list(range(4 * self.MBS + 5)))
        matched, _ = conn.get_num_new_matched_tokens(req, 0)
        self.assertEqual(matched, 2 * self.MBS)
        alloc(conn, req, matched, [[100, 101], [50, 51]])
        # Even with no failure signal at all, the re-query fast-fails.
        matched2, async2 = conn.get_num_new_matched_tokens(req, 0)
        self.assertEqual(matched2, 0)
        self.assertFalse(async2)

    def test_skipped_drafter_shape_burns_the_match(self):
        # A skipped drafter group leaves two vLLM block tables even for an
        # attention-only model: failures cannot be reported (single-group
        # recovery unpack), so the conservative one-shot burn applies by
        # block-table shape, not by hybridness.
        conn = make_scheduler_connector(mbs=self.MBS, locations=make_locations(2))
        req = FakeRequest("r0", list(range(4 * self.MBS + 5)))
        matched, _ = conn.get_num_new_matched_tokens(req, 0)
        self.assertEqual(matched, 2 * self.MBS)
        # Two tables: group 0 (skipped drafter) + group 1 (transferred).
        alloc(conn, req, matched, [[900], [100, 101, 102]])
        matched2, async2 = conn.get_num_new_matched_tokens(req, 0)
        self.assertEqual(matched2, 0)
        self.assertFalse(async2)

    def test_multi_attention_group_shape_burns_the_match(self):
        # Two transferred attention groups: the same multi-table shape, the
        # same one-shot burn, despite the model being attention-only.
        conn = make_scheduler_connector(
            mbs=self.MBS, num_groups=2, locations=make_locations(2)
        )
        req = FakeRequest("r0", list(range(4 * self.MBS + 5)))
        matched, _ = conn.get_num_new_matched_tokens(req, 0)
        self.assertEqual(matched, 2 * self.MBS)
        alloc(conn, req, matched, [[100, 101], [200, 201]])
        matched2, async2 = conn.get_num_new_matched_tokens(req, 0)
        self.assertEqual(matched2, 0)
        self.assertFalse(async2)

    def test_load_attempted_flag_tracks_the_one_external_load(self):
        # load_attempted is explicit state, not inference from other fields:
        # set exactly when vLLM allocates blocks for an external hit. It only
        # burns the re-query for multi-table shapes (which get no failure
        # signal); single-table requests burn theirs through load_failed.
        conn = make_scheduler_connector(mbs=self.MBS, locations=make_locations(2))
        req = FakeRequest("r0", list(range(4 * self.MBS + 5)))
        conn.get_num_new_matched_tokens(req, 0)
        # Query done, but no allocation yet (vLLM may still re-ask us).
        self.assertNotIn("r0", conn._load_attempted)
        # An allocation with no external hit is not a load attempt.
        alloc(conn, req, 0, [[100]])
        self.assertNotIn("r0", conn._load_attempted)
        # Blocks allocated for an external hit: the load attempt begins.
        alloc(conn, req, 2 * self.MBS, [[100, 101, 102]])
        self.assertIn("r0", conn._load_attempted)


# --------------------------------------------------------------------------- #
# Per-block spec coverage (hybrid sparse recurrent state)
# --------------------------------------------------------------------------- #
def hybrid_locations(coverage, tp_size=1, num_attn=1, num_state=1):
    """Manager locations whose per-block spec set encodes ``coverage``:
    True -> every group's spec (state included), False -> attention specs only.
    """
    locs = []
    for complete in coverage:
        names = [f"tp{r}_g{g}" for r in range(tp_size) for g in range(num_attn)]
        if complete:
            names += [
                f"tp{r}_g{num_attn + g}"
                for r in range(tp_size)
                for g in range(num_state)
            ]
        locs.append({"location_specs": [{"name": n, "uri": f"u_{n}"} for n in names]})
    return locs


class TestSpecGroups(unittest.TestCase):
    """Registration must advertise the two spec groups a hybrid model needs to
    express per-block state sparsity -- and must stay silent for models that
    have no sparsity (byte-identical requests, old-manager compatible)."""

    def test_full_attention_declares_no_groups(self):
        conn = make_connector_scheduler(num_groups=1, tp_size=2)
        self.assertEqual(conn._spec_groups(), [])

    def test_hybrid_declares_attn_and_full(self):
        conn = make_connector_scheduler(num_groups=1, num_state_groups=2, tp_size=2)
        groups = {g["name"]: g["spec_names"] for g in conn._spec_groups()}
        self.assertEqual(sorted(groups), ["attn", "full"])
        # attn: the attention spec of every rank; full: every group of every rank.
        self.assertEqual(groups["attn"], ["tp0_g0", "tp1_g0"])
        self.assertEqual(
            groups["full"], ["tp0_g0", "tp0_g1", "tp0_g2", "tp1_g0", "tp1_g1", "tp1_g2"]
        )


class TestStateCompleteMask(unittest.TestCase):
    """Which manager blocks have a materialized recurrent state comes from the
    engine's hand-off (``boundary_state_offloads``), not from the state group's
    block table: that table is an allocation log, and the engine replaces a
    boundary's page (copy-on-write) and frees the old ones while vLLM reports
    only *newly allocated* blocks, so an append-only mirror keeps pages the
    engine has already released. This mask is what start_write_cache announces
    per key: a block without a hand-off at its boundary is announced
    attention-only, so no reader resumes on a state nobody wrote."""

    MBS = 16

    def _conn(self, num_groups=1, num_state_groups=1):
        conn = make_connector_scheduler(
            manager_block_size=self.MBS,
            num_groups=num_groups,
            num_state_groups=num_state_groups,
        )
        conn.bind_kv_cache_manager(MagicMock())
        return conn

    def _mask(self, conn, offers, live=None, num_blocks=3):
        """Feed one step's hand-off, then read the mask the way the save path
        does: per manager block, for blocks 0 .. num_blocks-1."""
        ledger = conn._tracked.setdefault(
            "r0",
            RequestLedger(FakeRequest("r0", []), [], 0),  # ty: ignore[invalid-argument-type]
        )
        conn._record_state_offers(
            fake_scheduler_output(
                num_scheduled={"r0": 1},
                block_state=block_state(offers, live or {}),
            )
        )
        return conn._state_complete_mask(ledger, range(num_blocks))

    def test_detached_pages_survive_until_later_groups_offer_same_boundary(self):
        conn = self._conn(num_state_groups=2)
        live = {"r0": [[100], [50], [60]]}
        self.assertEqual(self._mask(conn, {"r0": [(1, 77, 16)]}, live, 1), [False])
        self.assertEqual(self._mask(conn, {"r0": [(2, 88, 16)]}, live, 1), [True])
        ledger = conn._tracked["r0"]
        self.assertEqual(ledger.state_pages[1][16].block_id, 77)
        self.assertTrue(ledger.state_pages[1][16].detached)
        conn._release_state_offers(ledger)
        conn._kv_cache_manager.free_block_ids.assert_called_once_with([77, 88])

    def test_full_attention_is_always_complete(self):
        # No state group: nothing can be missing, whatever the hand-off says.
        self.assertEqual(
            self._mask(self._conn(num_state_groups=0), {}, num_blocks=3), [True] * 3
        )

    def test_only_handed_off_boundaries_are_complete(self):
        # Boundary 16 (block 0's end) was handed off; 32 and 48 were not.
        conn = self._conn()
        mask = self._mask(conn, {"r0": [(1, 77, 16)]}, {"r0": [[100], [77, 78, 79]]})
        self.assertEqual(mask, [True, False, False])

    def test_every_state_group_must_have_its_page(self):
        # Group 1 has pages at both boundaries, group 2 only at the first: a
        # reader would get no state for group 2 on block 1 -> incomplete.
        conn = self._conn(num_state_groups=2)
        mask = self._mask(
            conn,
            {"r0": [(1, 77, 16), (2, 88, 16), (1, 78, 32)]},
            {"r0": [[100], [77, 78], [88, 89]]},
        )
        self.assertEqual(mask, [True, False, False])

    def test_allocation_log_pages_are_not_a_hand_off(self):
        # The state table holds three real pages, but a page sitting in the
        # allocation log says nothing about the boundary the manager block
        # promises: only an offer does. Offers that name a non-state group, a
        # boundary that is not a state-slot end, or the null page are dropped.
        conn = self._conn()
        ledger = RequestLedger(
            vllm_request=FakeRequest("r0", []),  # ty: ignore[invalid-argument-type]
            block_ids_per_group=[[100, 101], [55, 56, 57]],
            has_saved_block_num=0,
        )
        conn._tracked["r0"] = ledger
        conn._record_state_offers(
            fake_scheduler_output(
                block_state=block_state(
                    # attention group, off-boundary, and null-page offers
                    {"r0": [(0, 99, 16), (1, 58, 8), (1, 0, 16)]},
                    {"r0": [[100], [55, 56, 57]]},
                )
            )
        )
        self.assertEqual(conn._state_complete_mask(ledger, range(2)), [False, False])

    def test_a_freed_page_stops_counting(self):
        # The engine copies a boundary's state into a fresh page and frees the
        # old one; the hand-off map is pruned against the same step's block
        # table so a released page can never be published.
        conn = self._conn()
        self.assertEqual(
            self._mask(conn, {"r0": [(1, 77, 16)]}, {"r0": [[100], [77]]}),
            [True, False, False],
        )
        self.assertEqual(
            self._mask(conn, {"r0": [(0, 100, 16)]}, {"r0": [[100], [90]]}),
            [False, False, False],
        )


class TestExternalHitTruncation(unittest.TestCase):
    """A hybrid request can only resume where the recurrent state ends, so an
    external match must be cut back to the last state-complete block. The
    attention KV of a longer prefix is worthless without that state."""

    MBS = 16

    def _matched(self, coverage, prompt_len=None, num_state_groups=1, tp_size=1):
        conn = make_scheduler_connector(
            mbs=self.MBS,
            num_state_groups=num_state_groups,
            tp_size=tp_size,
            locations=hybrid_locations(
                coverage, tp_size=tp_size, num_state=num_state_groups
            ),
        )
        req = FakeRequest(
            "r0", list(range(prompt_len or (len(coverage) + 2) * self.MBS))
        )
        matched, _ = conn.get_num_new_matched_tokens(req, 0)
        if matched:
            alloc(
                conn, req, matched, [[100 + i for i in range(matched // self.MBS + 1)]]
            )
        return conn, matched

    def test_truncates_to_last_state_complete_block(self):
        conn, matched = self._matched([True, True, False, False])
        self.assertEqual(matched, 2 * self.MBS)
        self.assertEqual(conn._waiting_to_load_requests[0].manager_block_idxes, [0, 1])

    def test_interior_gap_is_kept(self):
        # Only the *end* of the match must carry state; earlier state-less
        # blocks are fine (their state is never read).
        conn, matched = self._matched([True, False, True, False])
        self.assertEqual(matched, 3 * self.MBS)
        self.assertEqual(
            conn._waiting_to_load_requests[0].manager_block_idxes, [0, 1, 2]
        )

    def test_no_state_anywhere_drops_the_match(self):
        conn, matched = self._matched([False, False, False])
        self.assertEqual(matched, 0)
        alloc(conn, FakeRequest("r0", list(range(5 * 16))), 0, [[100]])
        self.assertEqual(conn._waiting_to_load_requests, [])

    def test_all_complete_is_untouched(self):
        conn, matched = self._matched([True, True, True])
        self.assertEqual(matched, 3 * self.MBS)

    def test_every_rank_must_have_the_state(self):
        # tp2: block 1 has the state spec of rank 0 only -- rank 1 would read
        # nothing, so the block cannot end the match.
        conn = make_scheduler_connector(mbs=self.MBS, num_state_groups=1, tp_size=2)
        locs = hybrid_locations([True, True], tp_size=2, num_state=1)
        locs[1]["location_specs"] = [
            s for s in locs[1]["location_specs"] if s["name"] != "tp1_g1"
        ]
        conn._location_query_manager.locations = locs
        conn._location_query_manager.in_flight = False
        req = FakeRequest("r0", list(range(6 * self.MBS)))
        matched, _ = conn.get_num_new_matched_tokens(req, 0)
        self.assertEqual(matched, self.MBS)

    def test_full_attention_never_truncates(self):
        # Single group: the state specs do not exist, so coverage is uniform
        # and the match must be untouched (no hit-rate regression).
        conn = make_scheduler_connector(mbs=self.MBS, locations=make_locations(3))
        req = FakeRequest("r0", list(range(6 * self.MBS)))
        matched, _ = conn.get_num_new_matched_tokens(req, 0)
        self.assertEqual(matched, 3 * self.MBS)

    def test_truncation_runs_before_the_full_hit_cap(self):
        # Prompt is exactly 3 blocks; coverage allows 3 but the last carries no
        # state -> truncate to 2, and the full-hit cap then has nothing to drop.
        conn, matched = self._matched([True, True, False], prompt_len=3 * self.MBS)
        self.assertEqual(matched, 2 * self.MBS)

    def test_full_hit_cap_retruncates_to_state_complete(self):
        # The cap drops trailing blocks without looking at their coverage, so
        # it can move the match end onto a state-less block: coverage
        # [True, False, True] truncates to all 3, the cap (prompt == 3 blocks)
        # drops block 2, and the new match end (block 1) has no state. The
        # match must be re-truncated -- loading it would end a hybrid request
        # on a state nobody wrote, unreportably (report_failures=False).
        conn, matched = self._matched([True, False, True], prompt_len=3 * self.MBS)
        self.assertEqual(matched, self.MBS)
        self.assertEqual(conn._waiting_to_load_requests[0].manager_block_idxes, [0])
        end = max(conn._waiting_to_load_requests[0].manager_block_idxes)
        self.assertTrue(
            conn._location_covers_states(
                conn._waiting_to_load_requests[0].need_load_locations[end]
            )
        )


class TestStartWriteCacheSpecGroups(unittest.TestCase):
    """start_write_cache must tell the manager, per key, which specs the block
    will really hold -- that is how "no state here" becomes visible instead of
    being encoded as a successful write."""

    def _conn(self, num_state_groups):
        conn = make_scheduler_connector(mbs=16, num_state_groups=num_state_groups)
        conn._manager_client = MagicMock()
        conn._manager_client.start_write_cache.return_value = {
            "locations": [],
            "write_session_id": "sess",
        }
        return conn

    def _request_sent(self, conn):
        (req,), _ = conn._manager_client.start_write_cache.call_args
        return req

    def test_write_protocol_is_explicit_and_stable_across_prefix_growth(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                conn = self._conn(num_state_groups=1)
                conn._hybrid_explicit_block_keys = explicit
                conn.start_save_kvcache_async("r", array("q", range(16)), 1, [True])
                conn.start_save_kvcache_async(
                    "r", array("q", range(32)), 2, [False, True]
                )
                first, second = [
                    call.args[0]
                    for call in conn._manager_client.start_write_cache.call_args_list
                ]
                self.assertEqual(second["location_spec_group_names"], ["attn", "full"])
                if explicit:
                    self.assertNotIn("token_ids", second)
                    self.assertEqual(first["block_keys"], second["block_keys"][:1])
                    self.assertEqual(len(second["block_keys"]), 2)
                else:
                    self.assertEqual(second["token_ids"], list(range(32)))
                    self.assertEqual(second["block_keys"], [])

    def test_hybrid_sends_per_key_group_names(self):
        conn = self._conn(num_state_groups=1)
        conn.start_save_kvcache_async("r0", list(range(48)), 3, [True, False, True])
        self.assertEqual(
            self._request_sent(conn)["location_spec_group_names"],
            ["full", "attn", "full"],
        )

    def test_full_attention_omits_group_names(self):
        conn = self._conn(num_state_groups=0)
        conn.start_save_kvcache_async("r0", list(range(32)), 2, [True, True])
        self.assertNotIn("location_spec_group_names", self._request_sent(conn))

    def test_slow_write_admission_cancels_known_session(self):
        conn = self._conn(num_state_groups=0)
        clock = [100.0]

        def start_write(_request):
            clock[0] += 30.0
            return {
                "write_session_id": "slow",
                "locations": [{}],
                "block_mask": {"offset": 0},
            }

        conn._manager_client.start_write_cache.side_effect = start_write
        with patch.object(time, "monotonic", side_effect=lambda: clock[0]):
            conn.start_save_kvcache_async("req", list(range(16)), 1, [True])

        conn._coordinator_client.register_saves.assert_not_called()
        self.assertEqual(conn._waiting_to_save_requests, [])
        self.assertEqual(conn._canceled_save_request_ids, [("req", None)])
        conn._manager_client.finish_write_cache.assert_not_called()
        conn.handle_canceled_save_req()
        finish = conn._manager_client.finish_write_cache.call_args.args[0]
        self.assertEqual(finish["write_session_id"], "slow")
        self.assertEqual(finish["success_blocks"], {"bool_masks": {"offset": 0}})

    def test_write_lease_uses_manager_limit_for_request_and_budget(self):
        for configured in (1800, 3600):
            with self.subTest(configured=configured):
                conn = self._conn(num_state_groups=0)
                conn._extra_config = make_extra_config(write_timeout_seconds=configured)
                conn._manager_client.start_write_cache.return_value = {
                    "write_session_id": "lease",
                    "locations": [{}],
                    "block_mask": {"offset": 0},
                }
                with patch.object(time, "monotonic", return_value=100.0):
                    conn.start_save_kvcache_async("req", list(range(16)), 1, [True])
                request = conn._manager_client.start_write_cache.call_args.args[0]
                self.assertEqual(request["write_timeout_seconds"], 1800)
                self.assertEqual(conn._waiting_to_save_requests[0].deadline, 1900.0)
        for invalid in (0, -1, 1.5, "invalid"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                make_extra_config(write_timeout_seconds=invalid)

    def test_impossible_write_budget_never_starts_a_lease(self):
        conn = self._conn(num_state_groups=0)
        conn._extra_config = make_extra_config(write_timeout_seconds=16)
        conn.start_save_kvcache_async("req", list(range(16)), 1, [True])
        conn._manager_client.start_write_cache.assert_not_called()
        conn._manager_client.finish_write_cache.assert_not_called()
        self.assertEqual(conn._canceled_save_request_ids, [("req", None)])

    def test_mask_length_is_checked(self):
        conn = self._conn(num_state_groups=1)
        with self.assertRaises(AssertionError):
            conn.start_save_kvcache_async("r0", list(range(48)), 3, [True])


# --------------------------------------------------------------------------- #
# parse_block_mask_to_save_indices
# --------------------------------------------------------------------------- #
class TestParseBlockMask(unittest.TestCase):
    def setUp(self):
        self.conn = make_connector_scheduler(manager_block_size=16)

    def test_offset_branch(self):
        resp = {"block_mask": {"offset": 2}}
        self.assertEqual(self.conn.parse_block_mask_to_save_indices(resp, 5), [2, 3, 4])

    def test_offset_zero(self):
        resp = {"block_mask": {"offset": 0}}
        self.assertEqual(self.conn.parse_block_mask_to_save_indices(resp, 3), [0, 1, 2])

    def test_bool_masks_branch(self):
        resp = {"block_mask": {"bool_masks": {"values": [True, False, True, False]}}}
        self.assertEqual(self.conn.parse_block_mask_to_save_indices(resp, 4), [1, 3])

    def test_missing_mask(self):
        self.assertEqual(self.conn.parse_block_mask_to_save_indices({}, 3), [])


# --------------------------------------------------------------------------- #
# _parse_groups
# --------------------------------------------------------------------------- #
class TestParseGroups(unittest.TestCase):
    def _kv_cache_config(self, groups):
        return SimpleNamespace(kv_cache_groups=groups)

    def _parse(self, groups, mbs):
        return parse_groups(self._kv_cache_config(groups), mbs)

    def _attn_group(
        self, layers, block_size=16, page_size_bytes=32768, page_size_padded=None
    ):
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        return SimpleNamespace(
            layer_names=layers,
            kv_cache_spec=FullAttentionSpec(  # ty: ignore[missing-argument]
                block_size,
                page_size_bytes,  # ty: ignore[too-many-positional-arguments]
                page_size_padded=page_size_padded,
            ),
        )

    def _mamba_group(self, layers, block_size=528, page_size_bytes=1024):
        from vllm.v1.kv_cache_interface import MambaSpec

        return SimpleNamespace(
            layer_names=layers,
            kv_cache_spec=MambaSpec(  # ty: ignore[missing-argument]
                block_size,
                page_size_bytes,  # ty: ignore[invalid-argument-type]
            ),
        )

    def _mla_group(
        self,
        layers,
        block_size=16,
        # bf16 latent: block * (kv_lora_rank + qk_rope_head_dim) * 2 bytes.
        page_size_bytes=16 * 576 * 2,
        cache_dtype_str=None,
        compress_ratio=1,
        kv_quant_mode=0,
    ):
        from vllm.v1.kv_cache_interface import MLAAttentionSpec

        return SimpleNamespace(
            layer_names=layers,
            kv_cache_spec=MLAAttentionSpec(  # ty: ignore[missing-argument]
                block_size,
                page_size_bytes,  # ty: ignore[too-many-positional-arguments]
                cache_dtype_str=cache_dtype_str,
                compress_ratio=compress_ratio,
                kv_quant_mode=kv_quant_mode,  # ty: ignore[invalid-argument-type]
            ),
        )

    def test_mla_single_group(self):
        # Plain MLA (one latent vector per token, num_kv_heads == 1): parses
        # as an ordinary attention group with the latent-sized per-token bytes
        # (the spec's real_page_size_bytes has no K+V factor of 2).
        mbs = 32
        metas = self._parse([self._mla_group(["l0", "l1"])], mbs)
        self.assertEqual(len(metas), 1)
        m = metas[0]
        self.assertIsInstance(m, AttentionGroupMeta)
        self.assertEqual(m.block_size, 16)
        # per_token = 16 * 576 * 2 // 16 = 1152 bytes.
        self.assertEqual(m.per_block_bytes, 1152 * 32 * 2)

    def test_mla_compressed_rejected(self):
        # DeepSeek V4 compress_ratio > 1: one stored row covers multiple
        # tokens; the token-granular slot mapping has nothing to gather.
        with self.assertRaisesRegex(NotImplementedError, "compress_ratio"):
            self._parse([self._mla_group(["l0"], compress_ratio=2)], 16)

    def test_mla_fp8_ds_layout_rejected(self):
        # DeepSeek V3.2 "fp8_ds_mla": custom packed 656 B/token layout, not
        # head_size * dtype_size.
        with self.assertRaisesRegex(NotImplementedError, "fp8_ds_mla"):
            self._parse([self._mla_group(["l0"], cache_dtype_str="fp8_ds_mla")], 16)

    def test_mla_quantized_kv_rejected(self):
        # Quantized MLA KV: scales live outside the paged tensor, so a byte
        # round trip would lose them.
        for mode in (1, 3, 5):  # FP8_PER_TENSOR, FP8_PER_TOKEN_HEAD, NVFP4
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(NotImplementedError, "kv_quant_mode"):
                    self._parse([self._mla_group(["l0"], kv_quant_mode=mode)], 16)

    def test_mla_windowed_rejected(self):
        # A windowed MLA spec (e.g. a SWA merged group) is not full-prefix KV
        # and must be refused like the non-MLA windowed case.
        group = self._mla_group(["l0"])
        group.kv_cache_spec.sliding_window = 1024
        with self.assertRaises(NotImplementedError):
            self._parse([group], 16)

    def test_full_attention_single_group(self):
        mbs = 32
        metas = self._parse(
            [self._attn_group(["l0", "l1"], block_size=16, page_size_bytes=32768)], mbs
        )
        self.assertEqual(len(metas), 1)
        m = metas[0]
        self.assertIsInstance(m, AttentionGroupMeta)
        self.assertEqual(m.group_idx, 0)
        self.assertEqual(m.block_size, 16)
        # per_token = 32768 // 16 = 2048; per_block = 2048 * 32 (manager) * 2 layers
        self.assertEqual(m.per_block_bytes, 2048 * 32 * 2)

    def test_pure_mamba_is_refused_before_init(self):
        # A mamba-only model would otherwise reach register_kv_caches and
        # die on the 'first attention tensor' lookup with an obscure
        # StopIteration; refuse it explicitly in parse_groups instead.
        with self.assertRaisesRegex(
            NotImplementedError, "pure-mamba / attention-free models"
        ):
            self._parse([self._mamba_group(["m0"])], mbs=528)

    def test_hybrid_multi_group(self):
        mbs = 528
        metas = self._parse(
            [
                self._mamba_group(["m0", "m1"], page_size_bytes=1000),
                self._mamba_group(["m2"], page_size_bytes=2000),
                self._attn_group(["a0"], block_size=528, page_size_bytes=528 * 64),
            ],
            mbs,
        )
        self.assertEqual([m.group_idx for m in metas], [0, 1, 2])
        self.assertEqual(
            [type(m).__name__ for m in metas],
            ["StateGroupMeta", "StateGroupMeta", "AttentionGroupMeta"],
        )
        self.assertEqual(metas[0].per_block_bytes, 1000 * 2)  # page * layers
        self.assertEqual(metas[1].per_block_bytes, 2000)
        self.assertEqual(metas[2].per_block_bytes, 64 * 528)  # per_token * mbs

    def test_eagle_group_skipped(self):
        mbs = 16
        eagle = self._attn_group(["drafter"])
        eagle.is_eagle_group = True
        metas = self._parse([eagle, self._attn_group(["a0"])], mbs)
        self.assertEqual(len(metas), 1)
        self.assertEqual(metas[0].layer_names, ["a0"])
        self.assertEqual(metas[0].group_idx, 1)  # group_idx keeps vLLM numbering

    def test_padded_attention_page_uses_compact_size(self):
        # page_size_padded inflates spec.page_size_bytes with an allocation
        # gap the gather kernel never copies; per_block_bytes must come from
        # the compact real_page_size_bytes.
        mbs = 16
        metas = self._parse(
            [
                self._attn_group(
                    ["l0", "l1"],
                    block_size=16,
                    page_size_bytes=32768,
                    page_size_padded=40960,
                )
            ],
            mbs,
        )
        # per_token = 32768 // 16 = 2048 (not 40960 // 16 = 2560).
        self.assertEqual(metas[0].per_block_bytes, 2048 * 16 * 2)

    def test_padded_attention_without_compact_size_raises(self):
        # A padded spec that exposes no real_page_size_bytes cannot be sized
        # correctly -- must refuse, not silently over-allocate.
        mbs = 16
        group = self._attn_group(
            ["l0"], block_size=16, page_size_bytes=32768, page_size_padded=40960
        )
        del group.kv_cache_spec.real_page_size_bytes
        with self.assertRaises(NotImplementedError):
            self._parse([group], mbs)

    def test_unpadded_attention_without_compact_size_falls_back(self):
        # No padding + no real_page_size_bytes: page_size_bytes is already
        # compact, use it.
        mbs = 16
        group = self._attn_group(["l0"], block_size=16, page_size_bytes=32768)
        del group.kv_cache_spec.real_page_size_bytes
        metas = self._parse([group], mbs)
        self.assertEqual(metas[0].per_block_bytes, 2048 * 16)

    def test_windowed_attention_spec_rejected(self):
        # vLLM can merge SWA / chunked-attention layers into a
        # FullAttentionSpec that keeps sliding_window / attention_chunk_size
        # set; such blocks are not full-prefix KV and must be refused.
        for window_field in ("sliding_window", "attention_chunk_size"):
            with self.subTest(field=window_field):
                mbs = 16
                group = self._attn_group(["l0"])
                setattr(group.kv_cache_spec, window_field, 1024)
                with self.assertRaises(NotImplementedError) as cm:
                    self._parse([group], mbs)
                self.assertIn(window_field, str(cm.exception))

    def test_windowed_fields_none_accepted(self):
        # Real FullAttentionSpec objects carry the fields as None; that is the
        # ordinary full-attention case and must still parse.
        mbs = 16
        group = self._attn_group(["l0"])
        group.kv_cache_spec.sliding_window = None
        group.kv_cache_spec.attention_chunk_size = None
        metas = self._parse([group], mbs)
        self.assertEqual(len(metas), 1)

    def test_unsupported_spec_raises(self):
        mbs = 16
        bad = SimpleNamespace(layer_names=["x"], kv_cache_spec=object())
        with self.assertRaises(NotImplementedError):
            self._parse([bad], mbs)

    def test_no_usable_groups_is_refused(self):
        mbs = 16
        with self.assertRaisesRegex(NotImplementedError, "no usable kv cache groups"):
            self._parse([], mbs)


# --------------------------------------------------------------------------- #
# Skipped (EAGLE/MTP drafter) groups: block tables indexed by vLLM group idx
# --------------------------------------------------------------------------- #
class TestSkippedGroupIndexing(unittest.TestCase):
    """When parse_groups skips a group (EAGLE/MTP drafter), its block table is
    still present in block_ids_per_group / all_block_ids at its vLLM group
    index. Consumers must index by GroupMeta.group_idx, never assume the
    transferred groups start at 0 or include every table."""

    MBS = 16

    def _skipped_group0_connector(self):
        """ConnectorScheduler where vLLM group 0 is a skipped drafter and group 1
        is the transferred attention group."""
        conn = make_connector_scheduler(manager_block_size=self.MBS)
        conn._group_metas = [
            AttentionGroupMeta(
                group_idx=1, layer_names=["a0"], block_size=self.MBS, per_block_bytes=0
            )
        ]
        conn._num_groups = 1
        return conn

    def test_num_allocated_blocks_ignores_skipped_group(self):
        conn = self._skipped_group0_connector()
        ledger = RequestLedger(
            vllm_request=FakeRequest("r0", list(range(64))),  # ty: ignore[invalid-argument-type]
            # Drafter table (group 0) lags with 1 block; attention has 4.
            block_ids_per_group=[[100], [200, 201, 202, 203]],
            has_saved_block_num=0,
        )
        self.assertEqual(conn._num_allocated_blocks(ledger), 4)

    def test_num_allocated_blocks_still_mins_transferred_groups(self):
        # Two transferred groups (1 and 2), one skipped drafter (0): min is
        # taken over the transferred ones only.
        conn = make_connector_scheduler(manager_block_size=self.MBS)
        conn._group_metas = [
            AttentionGroupMeta(
                group_idx=1, layer_names=["a0"], block_size=self.MBS, per_block_bytes=0
            ),
            StateGroupMeta(
                group_idx=2,
                layer_names=["m0"],
                block_size=self.MBS,
                per_block_bytes=0,
                page_size_bytes=0,
            ),
        ]
        conn._num_groups = 2
        ledger = RequestLedger(
            vllm_request=FakeRequest("r0", []),  # ty: ignore[invalid-argument-type]
            block_ids_per_group=[[9], [1, 2, 3], [4, 5]],
            has_saved_block_num=0,
        )
        self.assertEqual(conn._num_allocated_blocks(ledger), 2)

    def test_num_allocated_blocks_empty(self):
        conn = self._skipped_group0_connector()
        ledger = RequestLedger(
            vllm_request=FakeRequest("r0", []),  # ty: ignore[invalid-argument-type]
            block_ids_per_group=[],
            has_saved_block_num=0,
        )
        self.assertEqual(conn._num_allocated_blocks(ledger), 0)

    def test_single_group_reports_failures_against_group0_table(self):
        # Exactly one vLLM block table: the transferred group is 0 and the
        # failure report maps manager blocks into its table.
        conn = make_connector(manager_block_size=self.MBS)
        conn._extra_config = (  # ty: ignore[invalid-assignment]
            SimpleNamespace(block_per_load_task=8)
        )
        conn._data_transfer = MagicMock()
        conn._plan_group_transfers = MagicMock(return_value=None)
        meta = TairKvCacheConnectorMetadata(epoch=0)
        meta.add_load_request(
            LoadRequest(
                req_id="r0",
                manager_block_idxes=[0, 1],
                need_load_locations=[{"location_specs": []}] * 2,
                all_block_ids=[[10, 11, 12]],
            )
        )
        conn.start_load_kv(MagicMock(), meta)
        args, kwargs = conn._data_transfer.create_load_done_callback.call_args
        self.assertEqual(args[3], [10, 11])  # report_ids from group 0's table
        self.assertTrue(kwargs["report_failures"])

    def test_skipped_drafter_shape_disables_block_id_reporting(self):
        # Two vLLM block tables (skipped drafter group 0 + transferred
        # attention group 1): upstream recovery unpacks exactly one table,
        # so reporting would crash the scheduler. Failures must NOT be
        # reported for this shape even though the model is attention-only.
        conn = make_connector(manager_block_size=self.MBS)
        conn._group_metas = [
            AttentionGroupMeta(
                group_idx=1, layer_names=["a0"], block_size=self.MBS, per_block_bytes=0
            )
        ]
        conn._num_groups = 1
        conn._extra_config = (  # ty: ignore[invalid-assignment]
            SimpleNamespace(block_per_load_task=8)
        )
        conn._data_transfer = MagicMock()
        conn._plan_group_transfers = MagicMock(return_value=None)
        meta = TairKvCacheConnectorMetadata(epoch=0)
        meta.add_load_request(
            LoadRequest(
                req_id="r0",
                manager_block_idxes=[0, 1],
                need_load_locations=[{"location_specs": []}] * 2,
                # Group 0 (drafter) has a lagging 1-entry table.
                all_block_ids=[[999], [10, 11]],
            )
        )
        conn.start_load_kv(MagicMock(), meta)
        args, kwargs = conn._data_transfer.create_load_done_callback.call_args
        self.assertEqual(args[3], [])  # no report ids when not reporting
        self.assertFalse(kwargs["report_failures"])

    def test_multi_attention_group_shape_disables_block_id_reporting(self):
        # Two transferred attention groups (e.g. unmerged sw + full): two
        # vLLM block tables, attention-only, still breaks the single-table
        # recovery unpack -- must not be reported.
        conn = make_connector(manager_block_size=self.MBS, num_groups=2)
        conn._extra_config = (  # ty: ignore[invalid-assignment]
            SimpleNamespace(block_per_load_task=8)
        )
        conn._data_transfer = MagicMock()
        conn._plan_group_transfers = MagicMock(return_value=None)
        meta = TairKvCacheConnectorMetadata(epoch=0)
        meta.add_load_request(
            LoadRequest(
                req_id="r0",
                manager_block_idxes=[0],
                need_load_locations=[{"location_specs": []}],
                all_block_ids=[[10], [20]],
            )
        )
        conn.start_load_kv(MagicMock(), meta)
        args, kwargs = conn._data_transfer.create_load_done_callback.call_args
        self.assertEqual(args[3], [])
        self.assertFalse(kwargs["report_failures"])

    def test_hybrid_shape_disables_block_id_reporting(self):
        # Attention + mamba: two vLLM block tables, the original hybrid case.
        conn = make_connector(
            manager_block_size=self.MBS, num_groups=1, num_state_groups=1
        )
        conn._extra_config = (  # ty: ignore[invalid-assignment]
            SimpleNamespace(block_per_load_task=8)
        )
        conn._data_transfer = MagicMock()
        conn._plan_group_transfers = MagicMock(return_value=None)
        meta = TairKvCacheConnectorMetadata(epoch=0)
        meta.add_load_request(
            LoadRequest(
                req_id="r0",
                manager_block_idxes=[0],
                need_load_locations=[{"location_specs": []}],
                all_block_ids=[[10], [20]],
            )
        )
        conn.start_load_kv(MagicMock(), meta)
        args, kwargs = conn._data_transfer.create_load_done_callback.call_args
        self.assertEqual(args[3], [])
        self.assertFalse(kwargs["report_failures"])

    def test_lone_state_group_reports_nothing(self):
        # A single vLLM block table that is not attention (pure mamba): the
        # failure report speaks upstream's token-granular recovery, which
        # divides by an *attention* group's block size, so state block ids must
        # never reach it. With no attention group among the transferred ones
        # there is nothing to express the report in, and the load proceeds
        # unreported; parse_groups already refuses a pure-mamba model, so this
        # shape is only a safety net, and a traceback in it would kill the
        # engine for a model the connector never adopts.
        conn = make_connector(manager_block_size=self.MBS)
        conn._group_metas = [
            StateGroupMeta(
                group_idx=0,
                layer_names=["m0"],
                block_size=self.MBS,
                per_block_bytes=0,
                page_size_bytes=0,
            )
        ]
        conn._num_groups = 1
        conn._extra_config = (  # ty: ignore[invalid-assignment]
            SimpleNamespace(block_per_load_task=8)
        )
        conn._data_transfer = MagicMock()
        conn._plan_group_transfers = MagicMock(return_value=None)
        meta = TairKvCacheConnectorMetadata(epoch=0)
        meta.add_load_request(
            LoadRequest(
                req_id="r0",
                manager_block_idxes=[0],
                need_load_locations=[{"location_specs": []}],
                all_block_ids=[[10]],
            )
        )
        conn.start_load_kv(MagicMock(), meta)
        args, kwargs = conn._data_transfer.create_load_done_callback.call_args
        self.assertEqual(args[3], [])
        self.assertFalse(kwargs["report_failures"])


class TestWorkerLoadLifetime(unittest.TestCase):
    def setUp(self):
        self.worker = make_connector()
        self.server = MagicMock()
        self.worker._coordinator_server = self.server
        self.worker._active_load_epochs["r"] = 8
        self.meta = TairKvCacheConnectorMetadata(epoch=9)

    def test_only_current_epoch_reports_completion_and_block_errors(self):
        server = self.server
        server.drain_finished_tasks.return_value = (
            [],
            [LoadCompletion(LoadId("r", 7), [11])],
        )
        self.assertEqual(self.worker.get_finished(set(), self.meta), (set(), set()))
        self.assertEqual(self.worker.get_block_ids_with_load_errors(), set())
        server.drain_finished_tasks.return_value = (
            [],
            [LoadCompletion(LoadId("r", 8), [22])],
        )
        self.assertEqual(self.worker.get_finished(set(), self.meta), (set(), {"r"}))
        self.assertEqual(self.worker.get_block_ids_with_load_errors(), {22})

    def test_whole_page_abort_reports_receive_after_rank_barrier(self):
        for failed in (False, True):
            for immediate in (False, True):
                with self.subTest(failed=failed, immediate=immediate):
                    scheduler = make_scheduler_connector()
                    scheduler._whole_page_mode = True
                    req = FakeRequest("r", list(range(32)))
                    scheduler._tracked["r"] = RequestLedger(
                        cast("Request", req), [[2]], 1, load_pending=True
                    )
                    self.assertTrue(scheduler.request_finished(req, [2])[0])
                    self.assertEqual(
                        scheduler._waiting_to_finish_requests,
                        [FinishRequest("r", True)],
                    )
                    self.worker._active_load_epochs["r"] = 8
                    meta = TairKvCacheConnectorMetadata(epoch=9)
                    scheduler._collect_finish_instructions(meta)
                    completion = LoadCompletion(LoadId("r", 8), [], load_failed=failed)
                    self.server.drain_finished_tasks.return_value = (
                        [],
                        [completion] if immediate else [],
                    )
                    result = self.worker.get_finished({"r"}, meta)
                    following = TairKvCacheConnectorMetadata(epoch=10)
                    if not immediate:
                        self.assertEqual(result, (set(), set()))
                        self.server.drain_finished_tasks.return_value = [], [completion]
                        result = self.worker.get_finished(set(), following)
                    self.assertEqual(result, (set(), {"r"}))
                    self.assertEqual(self.worker.get_failed_receives(), set())
                    self.assertEqual(self.worker._aborted_loads, set())
                    self.server.drain_finished_tasks.return_value = [], []
                    self.assertEqual(
                        self.worker.get_finished(set(), following), (set(), set())
                    )

    def test_receive_already_returned_never_generates_a_second_retirement(self):
        self.server.drain_finished_tasks.return_value = (
            [],
            [LoadCompletion(LoadId("r", 8), [])],
        )
        self.assertEqual(self.worker.get_finished(set(), self.meta), (set(), {"r"}))
        scheduler = make_scheduler_connector(locations=make_locations(1))
        req = FakeRequest("r", list(range(32)))
        matched, _ = scheduler.get_num_new_matched_tokens(req, 0)
        alloc(scheduler, req, matched, [[100, 101]])
        scheduler.build_connector_meta(fake_scheduler_output())  # load handed to engine
        scheduler._http_executor.submit.assert_not_called()
        scheduler.request_finished(
            req, [100, 101]
        )  # abort before consuming worker output
        scheduler.update_connector_output(SimpleNamespace(finished_recving={"r"}))
        followup = scheduler.build_connector_meta(fake_scheduler_output())
        self.assertTrue(followup.to_finish_requests[0].receive_owns_retirement)
        self.server.drain_finished_tasks.return_value = [], []
        self.assertEqual(self.worker.get_finished({"r"}, followup), (set(), set()))
        self.server.publish_finished_saving.assert_called_with({"r"})

    def test_load_refuses_deadline_from_a_different_clock_domain(self):
        worker = make_connector()
        worker._clock_domain = "worker"
        worker._data_transfer = DataTransferManager.__new__(DataTransferManager)
        coordinator = MagicMock()
        worker._data_transfer._coordinator_client = coordinator
        worker._data_transfer.submit_task = MagicMock()
        meta = TairKvCacheConnectorMetadata(1, "scheduler")
        meta.add_load_request(LoadRequest("req", [0], make_locations(1), [[7]], 120.0))
        with patch.object(time, "monotonic", return_value=100.0):
            worker.start_load_kv(MagicMock(), meta)

        worker._data_transfer.submit_task.assert_not_called()
        event = CoordinateMsgSerializer.loads(
            coordinator.send.call_args.args[0]
        ).content
        assert isinstance(event, LoadBlockFinishedEvent)
        self.assertEqual(event.failed_block_idxs, [7])
        self.assertEqual(event.epoch, 1)

    def test_finalizer_cancels_when_tp_results_consume_write_budget(self):
        worker = make_connector(tp_size=2)
        worker._manager_client = MagicMock()
        meta = TairKvCacheConnectorMetadata(1, worker._clock_domain)
        meta.add_save_request(SaveRequest("req", [{}], [0], "session", deadline=110.0))
        worker._account_saves(meta)
        context = SaveContext([{}], {0: [True], 1: [True]})
        with patch.object(time, "monotonic", return_value=109.0):
            worker.on_save_finished("session", context)
        self.assertEqual(worker._save_deadlines, {})
        call = worker._manager_client.finish_write_cache.call_args
        self.assertEqual(call.kwargs["deadline"], 110.0)
        finish = call.args[0]
        self.assertEqual(finish["success_blocks"], {"bool_masks": {"values": [False]}})

    def test_deferred_save_is_counted_before_draft_finalizes_it(self):
        self.meta.add_save_request(SaveRequest("another", [], [], "s1"))
        self.meta.add_finish_request(FinishRequest("another"))
        self.worker.wait_for_save = MagicMock()
        self.server.drain_finished_tasks.return_value = [], []
        self.assertEqual(
            self.worker.get_finished(set(), self.meta, submit_saves=False),
            (set(), set()),
        )
        self.worker.wait_for_save.assert_not_called()
        self.server.drain_finished_tasks.return_value = [RunningId("s1", "another")], []
        self.assertEqual(
            self.worker.get_finished(set(), self.meta, submit_saves=False),
            ({"another"}, set()),
        )

    @unittest.skipIf("zmq" in STUBBED, "requires loopback ZMQ")
    def test_peer_acknowledges_last_retirement_without_another_engine_step(self):
        peer = make_connector(tp_size=2)
        peer._tp_rank = 1
        with socket.socket() as events, socket.socket() as queries:
            events.bind(("127.0.0.1", 0))
            queries.bind(("127.0.0.1", 0))
            port = events.getsockname()[1]
            query_port = queries.getsockname()[1]
        server = TpCoordinatorServer("127.0.0.1", port, 2, lambda *_: None, query_port)
        self.addCleanup(server.close)
        peer._coordinator_client = TpCoordinatorClient("127.0.0.1", port, query_port)
        self.addCleanup(peer.shutdown)
        first_query = threading.Event()
        real_query = peer._coordinator_client.finished_saves
        real_ack = peer._coordinator_client.acknowledge_finished_saves
        attempts = []

        def query(*args, **kwargs):
            first_query.set()
            return real_query(*args, **kwargs)

        def ack(*args, **kwargs):
            attempts.append(real_ack(*args, **kwargs))
            return len(attempts) > 1 and attempts[-1]

        with (
            patch.object(peer._coordinator_client, "finished_saves", side_effect=query),
            patch.object(
                peer._coordinator_client, "acknowledge_finished_saves", side_effect=ack
            ),
        ):
            self.meta.add_finish_request(FinishRequest("r"))
            self.assertEqual(peer.get_finished(set(), self.meta), (None, None))
            self.assertTrue(first_query.wait(2))
            server.publish_finished_saving({"r", "next"})
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                with peer._peer_finished:
                    if not peer._peer_retirements:
                        break
                time.sleep(0.01)
            self.assertEqual(peer._peer_retirements, set())
            self.assertEqual(attempts, [True, True])
        self.assertEqual(
            peer._coordinator_client.finished_saves(1, {"r", "next"}), {"next"}
        )

    def test_engine_envelope_reports_request_failure_and_pin_once(self):
        self.worker._pending_saves["other"] = 1
        self.worker._save_pin_ids[RunningId("save-session", "other")] = 3
        self.server.drain_finished_tasks.return_value = (
            [RunningId("save-session", "other")],
            [LoadCompletion(LoadId("r", 8), [], load_failed=True)],
        )
        shell = TairKvCacheConnector.__new__(TairKvCacheConnector)
        shell.connector_worker = self.worker
        shell._connector_metadata = self.meta

        def base_envelope(connector, finished):
            sending, receiving = connector.get_finished(finished)
            return SimpleNamespace(
                finished_sending=sending,
                finished_recving=receiving,
                failed_recving=set(),
                engine_field="retained",
            )

        with patch.object(
            KVConnectorBase_V1, "get_transfer_results", base_envelope, create=True
        ):
            result = shell.get_transfer_results(set())
        self.assertEqual(result.finished_recving, {"r"})
        self.assertEqual(result.failed_recving, {"r"})
        self.assertEqual(result.engine_field, "retained")
        self.assertEqual(shell.get_block_ids_with_load_errors(), set())
        self.assertEqual(shell.build_connector_worker_meta(), SavePinCompletions({3}))
        self.assertIsNone(shell.build_connector_worker_meta())

    def test_abort_waits_for_load_and_save_then_releases_once(self):
        server = self.server
        self.worker._pending_saves["r"] = 1
        self.worker._save_pin_ids[RunningId("s1", "r")] = None
        self.meta.add_finish_request(FinishRequest("r"))
        server.drain_finished_tasks.return_value = [], []
        self.assertEqual(self.worker.get_finished({"r"}, self.meta), (set(), set()))
        followup = TairKvCacheConnectorMetadata(epoch=10)
        server.drain_finished_tasks.return_value = (
            [],
            [LoadCompletion(LoadId("r", 8), [42])],
        )
        self.assertEqual(self.worker.get_finished(set(), followup), (set(), set()))
        self.assertEqual(self.worker.get_block_ids_with_load_errors(), set())
        server.drain_finished_tasks.return_value = [RunningId("s1", "r")], []
        self.assertEqual(self.worker.get_finished(set(), followup), (set(), {"r"}))
        server.drain_finished_tasks.return_value = [], []
        self.assertEqual(self.worker.get_finished(set(), followup), (set(), set()))

    def test_duplicate_save_completion_cannot_retire_another_pending_session(self):
        first = RunningId("first", "r")
        second = RunningId("second", "r")
        self.worker._pending_saves["r"] = 2
        self.worker._save_pin_ids.update({first: 5, second: 6})
        self.worker._active_load_epochs.clear()
        self.meta.add_finish_request(FinishRequest("r"))
        self.server.drain_finished_tasks.return_value = [first, first], []
        self.assertEqual(self.worker.get_finished(set(), self.meta), (set(), set()))
        pins = self.worker.build_connector_worker_meta()
        assert pins is not None
        self.assertEqual(pins.pin_ids, {5})
        self.assertIsNone(self.worker.build_connector_worker_meta())
        self.server.drain_finished_tasks.return_value = [first, second, second], []
        next_meta = TairKvCacheConnectorMetadata(epoch=10)
        self.assertEqual(self.worker.get_finished(set(), next_meta), ({"r"}, set()))
        pins = self.worker.build_connector_worker_meta()
        assert pins is not None
        self.assertEqual(pins.pin_ids, {6})
        self.assertEqual(self.worker.get_finished(set(), next_meta), (set(), set()))
        self.assertIsNone(self.worker.build_connector_worker_meta())

    def test_rank_drain_waits_for_inline_page_staging(self):
        worker = self.worker
        worker._whole_page_mode = True
        worker._device_mod = MagicMock()
        transfer = worker._data_transfer = MagicMock()
        worker._plan_group_transfers = MagicMock(return_value=[])
        worker._iter_task_chunks = MagicMock(return_value=[()])
        entered, release = threading.Event(), threading.Event()
        closing, drained = threading.Event(), threading.Event()
        alive = threading.Event()
        client = worker._coordinator_client = MagicMock()
        client.rank_progress.side_effect = lambda rank: alive.set()
        client.rank_drained.side_effect = lambda rank: drained.set()
        self.meta.add_save_request(SaveRequest("r", [{}], [0], "s", pin_id=42))

        def stage(*args, **kwargs):
            entered.set()
            if not release.wait(timeout=3):
                raise AssertionError("staging was not released")

        def close():
            closing.set()
            worker.shutdown()

        transfer.stage_page_save.side_effect = stage
        with ThreadPoolExecutor(max_workers=2) as pool:
            saving = pool.submit(worker.wait_for_save, self.meta)
            try:
                self.assertTrue(entered.wait(timeout=1))
                stopped = pool.submit(close)
                self.assertTrue(closing.wait(timeout=1))
                self.assertTrue(alive.wait(timeout=1.5))
                self.assertFalse(drained.is_set())
                transfer.shutdown.assert_not_called()
                self.assertIsNone(worker.build_connector_worker_meta())
            finally:
                release.set()
            saving.result(timeout=1)
            stopped.result(timeout=1)
        self.assertTrue(drained.is_set())
        with self.assertRaisesRegex(RuntimeError, "shutting down"):
            worker.wait_for_save(self.meta)

    def test_worker_drains_local_io_before_rank_receipt(self):
        worker = self.worker
        client = worker._coordinator_client = MagicMock()
        worker._extra_config = make_extra_config(
            sdk_get_timeout_ms=3000, sdk_put_timeout_ms=9000
        )
        worker._data_transfer = MagicMock()
        lifecycle = MagicMock()
        lifecycle.attach_mock(self.server.stop_accepting_writes, "stop_writes")
        lifecycle.attach_mock(worker._data_transfer.shutdown, "drain_io")
        lifecycle.attach_mock(client.rank_drained, "rank_drained")
        lifecycle.attach_mock(self.server.close_after_workers, "close_server")
        lifecycle.attach_mock(client.close, "close_client")
        worker.shutdown()
        worker.shutdown()
        self.assertEqual(
            [(call[0], call.args) for call in lifecycle.mock_calls],
            [
                ("stop_writes", ()),
                ("drain_io", ()),
                ("rank_drained", (0,)),
                ("close_server", (9.0,)),
                ("close_client", ()),
            ],
        )
        with self.assertRaisesRegex(RuntimeError, "worker is shutting down"):
            worker.get_finished(set(), self.meta)


@unittest.skipIf(
    bool({"torch", "zmq"} & STUBBED), "requires CPU tensors and loopback ZMQ"
)
class TestWholePageSaveLifetime(unittest.TestCase):
    def test_final_boundary_and_detached_checkpoint_stage_before_tp_settlement(self):
        with socket.socket() as events, socket.socket() as queries:
            events.bind(("127.0.0.1", 0))
            queries.bind(("127.0.0.1", 0))
            port = events.getsockname()[1]
            query_port = queries.getsockname()[1]
        workers = [make_connector(num_state_groups=1, tp_size=2) for _ in range(2)]
        rank0 = workers[0]
        server = TpCoordinatorServer(
            "127.0.0.1", port, 2, rank0.on_save_finished, query_port
        )
        self.addCleanup(server.close)
        client = TpCoordinatorClient("127.0.0.1", port, query_port)
        self.addCleanup(client.close)
        rank0._coordinator_server = server
        scheduler = make_scheduler_connector(num_state_groups=1, tp_size=2)
        scheduler._whole_page_mode = True
        scheduler._group_metas[0] = PageGroupMeta(0, ["a"], 16, 4, (4,))
        scheduler._extra_config = make_extra_config(instance_id="offline")
        scheduler._coordinator_client = client
        cache_manager = MagicMock()
        scheduler.bind_kv_cache_manager(cache_manager)
        scheduler._http_executor = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(scheduler._http_executor.shutdown)

        rank0._manager_client = scheduler._manager_client
        rank0._extra_config = make_extra_config(
            instance_id="offline", block_per_save_task=1
        )
        uris = {
            "location_specs": [
                {
                    "name": f"tp{rank}_g{group}_blnhc_v1",
                    "uri": f"memory://{rank}/{group}",
                }
                for rank in range(2)
                for group in range(2)
            ]
        }
        scheduler._manager_client.start_write_cache.side_effect = [
            {
                "write_session_id": f"session{idx}",
                "locations": [uris],
                "block_mask": {"offset": 0},
            }
            for idx in range(2)
        ]
        tables = [[1], [1]]
        req = FakeRequest("last", list(range(16)))
        req.num_computed_tokens = req.num_in_flight_tokens = 0
        alloc(scheduler, req, 0, tables)
        last_step = fake_scheduler_output(
            num_scheduled={"last": 16},
            block_state=block_state({"last": [(1, 1, 16)]}, {"last": tables}),
        )
        meta = scheduler.build_connector_meta(last_step)
        self.assertEqual(len(meta.to_save_requests), 1)
        self.assertEqual(meta.to_save_requests[0].all_block_ids, tables)
        self.assertTrue(scheduler.request_finished(req, [1])[0])
        detached = FakeRequest("detached", list(range(17)))
        detached.num_computed_tokens = detached.num_in_flight_tokens = 0
        alloc(scheduler, detached, 0, tables)
        step = fake_scheduler_output(
            num_scheduled={"detached": 17},
            block_state=block_state({"detached": [(1, 2, 16)]}, {"detached": tables}),
        )
        step.mamba_prefill_checkpoints = {1: {"detached": (16, 2)}}
        detached_meta = scheduler.build_connector_meta(step)
        self.assertEqual(detached_meta.to_save_requests[0].all_block_ids, [[1], [2]])
        self.assertFalse(scheduler._tracked["detached"].state_pages[1])
        self.assertEqual(detached_meta.to_finish_requests, [FinishRequest("last")])

        write_release = threading.Event()
        self.addCleanup(write_release.set)
        staged_at_write = []
        observations = []
        for rank, worker in enumerate(workers):
            worker._tp_rank = rank
            worker._whole_page_mode = True
            worker._coordinator_client = client
            worker._extra_config = make_extra_config(
                instance_id="offline", block_per_save_task=1
            )
            worker._device_mod = MagicMock()
            worker._device_mod.stream.side_effect = lambda _: nullcontext()
            dtm = DataTransferManager.__new__(DataTransferManager)
            worker._data_transfer = dtm
            dtm._extra_config = worker._extra_config
            dtm._save_stream = MagicMock()
            dtm._device_mod = worker._device_mod
            dtm._coordinator_client = client
            dtm._transfer_client = MagicMock()
            dtm._io_executor = ThreadPoolExecutor(max_workers=1)
            dtm._io_progress = threading.Condition()
            dtm._io_inflight = 0
            self.addCleanup(dtm.shutdown)
            self.addCleanup(write_release.set)
            memory = torch.arange(12, dtype=torch.uint8).view(3, 4)
            groups: list[TransferGroup] = [
                PageTransferGroup(
                    0, f"tp{rank}_g0_blnhc_v1", ["a"], 16, 4, 1, [memory.clone()]
                ),
                StateTransferGroup(
                    1, f"tp{rank}_g1_blnhc_v1", ["m"], 16, 4, 1, [memory.clone()], 4
                ),
            ]
            worker._kvcache_info = KVCacheInfo(
                rank, 2, groups, torch.device("cpu"), torch.uint8
            )
            dtm._pools = {
                group.spec_name: _StagingPool(torch.device("cpu"), 4, 1)
                for group in groups
            }
            ready, copied = MagicMock(), MagicMock()
            worker._device_mod.Event.side_effect = [
                ready,
                copied,
                copied,
                MagicMock(),
                copied,
                copied,
            ]
            real_copy = dtm._copy_pages

            def copy(
                group,
                buffer,
                block_ids,
                valid,
                *,
                load,
                event=ready,
                stream=dtm._save_stream,
            ):
                event.wait.assert_called_with(stream)
                real_copy(group, buffer, block_ids, valid, load=load)

            def sdk_write(
                _uris, _buffers, *, this_rank=rank, done=copied, pools=dtm._pools
            ):
                done.synchronize.assert_called()
                if not write_release.wait(5):
                    raise AssertionError("engine step blocked on remote persistence")
                staged_at_write.append(
                    [pool.cpu_view(0, 1).tolist() for pool in pools.values()]
                )
                code = kvcm_py_client.ClientErrorCode.ER_OK
                return (code if this_rank == 0 else object(), [])

            dtm._copy_pages = MagicMock(side_effect=copy)
            dtm._transfer_client.SaveKvCaches.side_effect = sdk_write
            worker.wait_for_save(meta)
            ready.record.assert_called_once_with(worker._device_mod.current_stream())
            ready.wait.assert_called_with(dtm._save_stream)
            for group in groups:
                assert isinstance(group, PageTransferGroup)
                group.block_view_tensors[0].fill_(255)
            # Every pool slot is still reserved. The second save must fail
            # promptly even though the first save's SDK is blocked.
            worker.wait_for_save(detached_meta)
            observations.append(dtm._copy_pages.call_count)
        self.assertEqual(observations, [2, 2])
        self.assertFalse(
            rank0.get_finished(set(), detached_meta, submit_saves=False)[1]
        )
        # The detached save has no remote I/O of its own and can settle while
        # the final-boundary write is still blocked.
        deadline = time.monotonic() + 3
        rank0_sends: set[str] = set()
        pins: set[int] = set()
        while time.monotonic() < deadline and not pins:
            sends, _ = rank0.get_finished(
                set(), TairKvCacheConnectorMetadata(20), submit_saves=False
            )
            assert sends is not None
            rank0_sends.update(sends)
            unpins = rank0.build_connector_worker_meta()
            if unpins is not None:
                pins.update(unpins.pin_ids)
            time.sleep(0.01)
        self.assertEqual(pins, {detached_meta.to_save_requests[0].pin_id})
        self.assertEqual(rank0_sends, set())
        write_release.set()
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline and not rank0_sends:
            sends, _ = rank0.get_finished(
                set(), TairKvCacheConnectorMetadata(21), submit_saves=False
            )
            assert sends is not None
            rank0_sends.update(sends)
            time.sleep(0.01)
        self.assertEqual(rank0_sends, {"last"})
        unpins = rank0.build_connector_worker_meta()
        assert unpins is not None
        self.assertEqual(unpins.pin_ids, {meta.to_save_requests[0].pin_id})
        pins.update(unpins.pin_ids)
        scheduler.update_connector_output(
            SimpleNamespace(kv_connector_worker_meta=SavePinCompletions(pins))
        )
        self.assertFalse(scheduler._pinned_saves)
        self.assertEqual(scheduler._manager_client.finish_write_cache.call_count, 2)
        for call in scheduler._manager_client.finish_write_cache.call_args_list:
            self.assertEqual(
                call.args[0]["success_blocks"], {"bool_masks": {"values": [False]}}
            )
        self.assertEqual(len(staged_at_write), 4)
        self.assertTrue(
            all(view == [[4, 5, 6, 7], [4, 5, 6, 7]] for view in staged_at_write)
        )


# --------------------------------------------------------------------------- #
# build_connector_meta
# --------------------------------------------------------------------------- #
class TestBuildConnectorMeta(unittest.TestCase):
    MBS = 16

    def _new_request(self, conn, req_id, num_tokens, num_blocks, num_locations=0):
        """Simulate the scheduler flow for a fresh request: query, alloc, then
        one build_connector_meta step."""
        conn._location_query_manager.locations = make_locations(num_locations)
        conn._location_query_manager.in_flight = False
        req = FakeRequest(req_id, list(range(num_tokens)))
        matched, _ = conn.get_num_new_matched_tokens(req, 0)
        block_ids = [list(range(100, 100 + num_blocks))]
        conn.update_state_after_alloc(
            req, SimpleNamespace(get_block_ids=lambda: block_ids), matched
        )
        out = fake_scheduler_output(
            new_reqs=[SimpleNamespace(req_id=req_id, block_ids=block_ids)]
        )
        return req, conn.build_connector_meta(out)

    def test_new_request_full_state(self):
        conn = make_scheduler_connector(mbs=self.MBS)
        req, meta = self._new_request(conn, "r0", 40, 3)
        # The ledger absorbed the first allocation's block table.
        self.assertEqual(conn._tracked["r0"].block_ids_per_group, [[100, 101, 102]])
        # 40 tokens / 3 blocks -> min(40, 48)//16 = 2 blocks to save.
        conn._http_executor.submit.assert_called_once()
        args = conn._http_executor.submit.call_args[0]
        # The per-block state-completeness mask *and* the block tables it was
        # computed against are read here, in the scheduler loop, and handed to
        # the http thread together: a later step's tables would name pages the
        # mask was not computed against. Attention-only models keep their
        # allocation log as the table.
        self.assertEqual(
            args[1:], ("r0", list(range(32)), 2, [True, True], None, None, 1)
        )
        self.assertEqual(conn._tracked["r0"].has_saved_block_num, 2)

    def test_save_tables_name_the_hand_off_pages(self):
        # Hybrid request: a state group's entry for a manager block is the page
        # the engine handed off for that block's boundary, not the page the
        # allocation log happens to hold there (the engine rewrites a boundary
        # in a copy-on-write page and frees the old one), and the null block
        # where no hand-off exists -- exactly the blocks the mask leaves out.
        # Mask and tables are snapshotted in the same step so they agree.
        conn = make_scheduler_connector(mbs=self.MBS, num_state_groups=1)
        cache_manager = MagicMock()
        conn.bind_kv_cache_manager(cache_manager)
        conn._location_query_manager.locations = []
        conn._location_query_manager.in_flight = False
        req = FakeRequest("r0", list(range(40)))
        matched, _ = conn.get_num_new_matched_tokens(req, 0)
        tables = [[100, 101, 102], [50, 51, 52]]
        conn.update_state_after_alloc(
            req,
            SimpleNamespace(get_block_ids=lambda: [list(t) for t in tables]),
            matched,
        )
        conn.build_connector_meta(
            fake_scheduler_output(
                new_reqs=[SimpleNamespace(req_id="r0", block_ids=tables)],
                # Boundary 32 lives in page 77; boundary 16 has no hand-off.
                block_state=block_state(
                    {"r0": [(1, 77, 32)]}, {"r0": [[100, 101, 102], [50, 51, 52]]}
                ),
            )
        )
        args = conn._http_executor.submit.call_args[0]
        self.assertEqual(args[3], 2)  # target_save_num
        self.assertEqual(args[4], [False, True])  # state completeness per block
        self.assertEqual(args[5], [[100, 101, 102], [0, 77]])  # worker tables
        self.assertEqual(
            [call.args[0] for call in cache_manager.touch_block_ids.call_args_list],
            [[77], [100, 101, 77]],
        )
        cache_manager.free_block_ids.assert_called_once_with([77])
        pin_id = args[6]
        conn.update_connector_output(
            SimpleNamespace(kv_connector_worker_meta=SavePinCompletions({pin_id}))
        )
        self.assertEqual(
            list(cache_manager.free_block_ids.call_args.args[0]), [77, 101, 100]
        )
        self.assertEqual(conn._pinned_saves, {})

    def test_save_waits_for_handoff_and_releases_pins_on_write_refusal(self):
        conn = make_scheduler_connector(mbs=self.MBS, num_state_groups=1)
        cache_manager = MagicMock()
        conn.bind_kv_cache_manager(cache_manager)
        req = FakeRequest("r0", list(range(32)))
        tables = [[100, 101], [50, 51]]
        alloc(conn, req, 0, tables)
        conn.build_connector_meta(
            fake_scheduler_output(
                num_scheduled={"r0": 1},
                block_state=block_state({}, {"r0": tables}),
            )
        )
        conn._http_executor.submit.assert_not_called()
        conn.build_connector_meta(
            fake_scheduler_output(
                num_scheduled={"r0": 1},
                block_state=block_state({"r0": [(1, 51, 32)]}, {"r0": tables}),
            )
        )
        args = conn._http_executor.submit.call_args.args
        conn._manager_client.start_write_cache.side_effect = RuntimeError("refused")
        args[0](*args[1:])
        conn.handle_canceled_save_req()
        self.assertEqual(
            list(cache_manager.free_block_ids.call_args.args[0]), [51, 101, 100]
        )
        self.assertEqual(conn._pinned_saves, {})

    def test_decode_without_save_candidate_never_resolves_live_table(self):
        conn = make_scheduler_connector(mbs=self.MBS, num_state_groups=1)
        conn.bind_kv_cache_manager(MagicMock())
        alloc(conn, FakeRequest("r0", list(range(31))), 0, [[100, 101], [50, 51]])
        resolver = MagicMock(return_value=[[100, 101], [50, 51]])
        out = fake_scheduler_output(
            num_scheduled={"r0": 1},
            block_state=SimpleNamespace(
                boundary_state_offloads={}, get_block_ids=resolver
            ),
        )
        conn.build_connector_meta(out)
        resolver.assert_not_called()

    def test_failed_write_handoff_releases_pin_and_settles_request(self):
        for malformed in (True, False):
            with self.subTest(malformed=malformed):
                conn = make_scheduler_connector(mbs=self.MBS, num_state_groups=1)
                cache_manager = MagicMock()
                conn.bind_kv_cache_manager(cache_manager)
                req = FakeRequest("r0", list(range(32)))
                tables = [[100, 101], [50, 51]]
                alloc(conn, req, 0, tables)
                conn.build_connector_meta(
                    fake_scheduler_output(
                        num_scheduled={"r0": 1},
                        block_state=block_state({"r0": [(1, 77, 32)]}, {"r0": tables}),
                    )
                )
                args = conn._http_executor.submit.call_args.args
                response = {"write_session_id": "s1"}
                if not malformed:
                    response.update(locations=[{}], block_mask={"offset": 1})
                    conn._coordinator_client.register_saves.side_effect = EventRejected(
                        "rejected"
                    )
                conn._manager_client.start_write_cache.return_value = response
                args[0](*args[1:])
                conn.request_finished(req, [])
                output = conn.build_connector_meta(fake_scheduler_output())
                self.assertEqual([f.req_id for f in output.to_finish_requests], ["r0"])
                self.assertFalse(output.to_save_requests)
                self.assertFalse(conn._pinned_saves)
                self.assertEqual(
                    list(cache_manager.free_block_ids.call_args.args[0]), [77, 101, 100]
                )
                conn._manager_client.finish_write_cache.assert_called_once()

    def test_slow_sibling_admission_expires_only_the_earlier_lease(self):
        conn = make_scheduler_connector(mbs=self.MBS, num_state_groups=1)
        conn._whole_page_mode = True
        conn._group_metas[0] = PageGroupMeta(0, ["a"], self.MBS, 4, (4,))
        cache_manager = MagicMock()
        conn.bind_kv_cache_manager(cache_manager)
        clock = [100.0]

        def start_write(request):
            req_id = request["trace_id"].split("_")[0]
            if req_id == "later":
                clock[0] = 115.0
            return {
                "write_session_id": req_id,
                "locations": [{}],
                "block_mask": {"offset": 0},
            }

        write_calls = []

        def submit(fn, *args):
            if fn == conn.start_save_kvcache_async:
                write_calls.append(args[0])
                if args[0] == "later":
                    clock[0] = 110.0
            future = Future()
            future.set_result(fn(*args))
            return future

        conn._http_executor.submit.side_effect = submit
        conn._manager_client.start_write_cache.side_effect = start_write
        tables = {"early": [[1], [2]], "later": [[3], [4]]}
        for req_id, table in tables.items():
            alloc(conn, FakeRequest(req_id, list(range(self.MBS))), 0, table)
        with patch.object(time, "monotonic", side_effect=lambda: clock[0]):
            meta = conn.build_connector_meta(
                fake_scheduler_output(
                    num_scheduled={req_id: self.MBS for req_id in tables},
                    block_state=block_state(
                        {
                            req_id: [(1, table[1][0], self.MBS)]
                            for req_id, table in tables.items()
                        },
                        tables,
                    ),
                )
            )

        self.assertEqual(write_calls, ["early", "later"])
        self.assertEqual([save.req_id for save in meta.to_save_requests], ["later"])
        self.assertEqual(meta.to_save_requests[0].deadline, 140.0)
        register = conn._coordinator_client.register_saves
        register.assert_called_once()
        self.assertEqual(
            [event.write_session_id for event in register.call_args.args[0]], ["later"]
        )
        cancel = conn._manager_client.finish_write_cache.call_args.args[0]
        self.assertEqual(cancel["write_session_id"], "early")
        self.assertEqual(set(conn._pinned_saves), {meta.to_save_requests[0].pin_id})
        self.assertEqual(conn._tracked["early"].sent_saving_count, 1)

    def test_cancel_queue_saturation_and_expiry_bound_http_work(self):
        conn = make_scheduler_connector(mbs=self.MBS)
        conn._cancel_slots = threading.BoundedSemaphore(1)
        self.assertTrue(conn._cancel_slots.acquire(blocking=False))
        conn._queue_cancellation("overflow")
        conn._cancel_slots.release()
        conn._cancel_deadline = 0.0
        conn._queue_cancellation("expired")
        conn._manager_client.finish_write_cache.assert_not_called()
        self.assertEqual(conn._skipped_cancellations, 2)
        self.assertTrue(conn._cancel_slots.acquire(blocking=False))

    def test_slow_cancellations_cannot_starve_the_next_step(self):
        conn = make_scheduler_connector(mbs=self.MBS)
        conn._whole_page_mode = True
        conn._group_metas[0] = PageGroupMeta(0, ["a"], self.MBS, 4, (4,))
        conn.bind_kv_cache_manager(MagicMock())
        entered, release = threading.Barrier(5), threading.Event()

        def cancel(request, *, cleanup_deadline):
            entered.wait(timeout=3)
            release.wait(timeout=4)

        conn._manager_client.finish_write_cache.side_effect = cancel
        conn._manager_client.start_write_cache.return_value = {
            "write_session_id": "new",
            "locations": [{}],
            "block_mask": {"offset": 0},
        }
        alloc(
            conn,
            FakeRequest("new", list(range(self.MBS)), num_computed_tokens=self.MBS),
            0,
            [[1]],
        )
        out = fake_scheduler_output(block_state=block_state({}, {"new": [[1]]}))
        alloc(conn, FakeRequest("load", list(range(self.MBS))), 0, [[2]])
        conn._waiting_to_load_requests.append(LoadRequest("load", [0], [{}], [[2]]))
        with (
            ThreadPoolExecutor(max_workers=4) as http,
            ThreadPoolExecutor(max_workers=4) as cleanup,
            ThreadPoolExecutor(max_workers=1) as engine,
        ):
            conn._http_executor = http
            conn._cancel_executor = cleanup
            try:
                for i in range(4):
                    conn._discard_unsubmitted_save(
                        SaveRequest(str(i), [{}], [0], str(i))
                    )
                entered.wait(timeout=2)
                meta = engine.submit(conn.build_connector_meta, out).result(timeout=1)
                self.assertEqual([r.req_id for r in meta.to_load_requests], ["load"])
                self.assertEqual([r.req_id for r in meta.to_save_requests], ["new"])
            finally:
                release.set()
        self.assertEqual(conn._manager_client.finish_write_cache.call_count, 4)

    def test_expired_admission_cleanup_does_not_block_sibling_handoff(self):
        conn = make_scheduler_connector(mbs=self.MBS)
        conn._whole_page_mode = True
        conn._group_metas[0] = PageGroupMeta(0, ["a"], self.MBS, 4, (4,))
        conn.bind_kv_cache_manager(MagicMock())
        clock = [100.0]
        cleanup_started = threading.Event()
        release_cleanup = threading.Event()

        def start_write(request):
            req_id = request["trace_id"].split("_")[0]
            if req_id == "early":
                clock[0] = 115.0
            return {
                "write_session_id": req_id,
                "locations": [{}],
                "block_mask": {"offset": 0},
            }

        def finish_write(_request, *, cleanup_deadline):
            cleanup_started.set()
            if not release_cleanup.wait(timeout=5):
                raise RuntimeError("test did not release cleanup")

        conn._manager_client.start_write_cache.side_effect = start_write
        conn._manager_client.finish_write_cache.side_effect = finish_write
        tables = {"early": [[1]], "later": [[2]]}
        for req_id, table in tables.items():
            req = FakeRequest(
                req_id, list(range(self.MBS)), num_computed_tokens=self.MBS
            )
            alloc(conn, req, 0, table)
        out = fake_scheduler_output(block_state=block_state({}, tables))
        with (
            patch.object(time, "monotonic", side_effect=lambda: clock[0]),
            ThreadPoolExecutor(max_workers=1) as http,
            ThreadPoolExecutor(max_workers=1) as cleanup,
            ThreadPoolExecutor(max_workers=1) as engine,
        ):
            conn._http_executor = http
            conn._cancel_executor = cleanup
            try:
                meta = engine.submit(conn.build_connector_meta, out).result(timeout=3)
                self.assertTrue(cleanup_started.wait(timeout=3))
                self.assertEqual(
                    [req.req_id for req in meta.to_save_requests], ["later"]
                )
                self.assertEqual(conn._tracked["early"].sent_saving_count, 1)
                self.assertEqual(
                    set(conn._pinned_saves), {meta.to_save_requests[0].pin_id}
                )
            finally:
                release_cleanup.set()

    def test_fresh_read_without_budget_matches_locally(self):
        conn = make_scheduler_connector(mbs=self.MBS)
        conn._extra_config = make_extra_config(location_reclaim_window_seconds=15.25)
        conn._location_query_manager = LocationQueryManager(
            conn._manager_client,
            conn._http_executor,
            "inst",
            False,
        )
        clock = [100.0]

        def get_locations(_request):
            clock[0] = 100.5
            return {"locations": make_locations(1)}

        conn._manager_client.get_cache_location.side_effect = get_locations
        req = FakeRequest("load", list(range(2 * self.MBS)))
        with patch.object(time, "monotonic", side_effect=lambda: clock[0]):
            self.assertEqual(conn.get_num_new_matched_tokens(req, 0), (0, False))
        conn._manager_client.get_cache_location.assert_called_once()
        self.assertEqual(conn._location_query_manager.stale_miss_count, 0)

    def test_read_deadline_uses_rpc_start_and_is_optional(self):
        for window in (None, 20.0):
            with self.subTest(window=window):
                conn = make_scheduler_connector(
                    mbs=self.MBS, locations=make_locations(1)
                )
                conn._extra_config = make_extra_config(
                    location_reclaim_window_seconds=window
                )
                conn._location_query_manager.rpc_start = 100.0
                req = FakeRequest("load", list(range(2 * self.MBS)))
                with patch.object(time, "monotonic", return_value=100.5):
                    matched, _ = conn.get_num_new_matched_tokens(req, 0)
                alloc(conn, req, matched, [[1, 2]])
                meta = conn.build_connector_meta(fake_scheduler_output())
                self.assertEqual(
                    meta.to_load_requests[0].deadline, None if window is None else 120.0
                )

    def test_load_request_emitted_after_alloc(self):
        conn = make_scheduler_connector(mbs=self.MBS)
        req, meta = self._new_request(conn, "r0", 40, 3, num_locations=2)
        self.assertEqual(len(meta.to_load_requests), 1)
        lr = meta.to_load_requests[0]
        self.assertEqual(lr.manager_block_idxes, [0, 1])
        self.assertEqual(lr.all_block_ids, [[100, 101, 102]])
        # Externally hit blocks are not re-saved.
        conn._http_executor.submit.assert_not_called()

    def test_cached_delta_with_and_without_new_blocks(self):
        conn = make_scheduler_connector(mbs=self.MBS)
        req, _ = self._new_request(conn, "r0", 40, 3)
        # Step 2: 8 decode tokens, no new blocks (PR #23262: may be None).
        req.output_token_ids = list(range(1000, 1008))
        out = fake_scheduler_output(
            cached_req_ids=["r0"], num_scheduled={"r0": 8}, new_block_ids=[None]
        )
        conn.build_connector_meta(out)
        # Step 3: 2 more tokens with a new block -> table grows.
        req.output_token_ids = list(range(1000, 1010))
        out = fake_scheduler_output(
            cached_req_ids=["r0"], num_scheduled={"r0": 2}, new_block_ids=[[[103]]]
        )
        conn.build_connector_meta(out)
        self.assertEqual(
            conn._tracked["r0"].block_ids_per_group, [[100, 101, 102, 103]]
        )

    def _preempted_step(self, conn, req, use_legacy):
        kwargs: Dict[str, Any] = dict(
            cached_req_ids=["r0"], num_scheduled={"r0": 0}, new_block_ids=[[[200, 201]]]
        )
        if use_legacy:
            kwargs["legacy_resumed"] = [True]
        else:
            kwargs["resumed_req_ids"] = {"r0"}
        return conn.build_connector_meta(fake_scheduler_output(**kwargs))

    def test_resumed_from_preemption_both_interfaces(self):
        for use_legacy in (False, True):
            with self.subTest(legacy=use_legacy):
                conn = make_scheduler_connector(mbs=self.MBS)
                req, _ = self._new_request(conn, "r0", 40, 3)
                self._preempted_step(conn, req, use_legacy)
                # Resume replaces (not extends) the block table.
                self.assertEqual(conn._tracked["r0"].block_ids_per_group, [[200, 201]])

    def test_resumed_with_none_new_blocks_keeps_the_recorded_table(self):
        # A resumed request whose new_block_ids is None (upstream
        # get_block_ids with allow_none=True: no group got fresh blocks)
        # must not crash the table replace -- and must not touch the
        # recorded table either.
        for use_legacy in (False, True):
            with self.subTest(legacy=use_legacy):
                conn = make_scheduler_connector(mbs=self.MBS)
                req, _ = self._new_request(conn, "r0", 40, 3)
                before = [list(t) for t in conn._tracked["r0"].block_ids_per_group]
                kwargs: Dict[str, Any] = dict(
                    cached_req_ids=["r0"], num_scheduled={"r0": 0}, new_block_ids=[None]
                )
                if use_legacy:
                    kwargs["legacy_resumed"] = [True]
                else:
                    kwargs["resumed_req_ids"] = {"r0"}
                conn.build_connector_meta(fake_scheduler_output(**kwargs))
                self.assertEqual(conn._tracked["r0"].block_ids_per_group, before)

    def test_save_threshold_grows_incrementally(self):
        conn = make_scheduler_connector(mbs=self.MBS)
        req, _ = self._new_request(conn, "r0", 40, 3)  # saved 2 blocks
        conn._http_executor.submit.reset_mock()
        # 8 more tokens -> 48 total, table full at 3 blocks -> third block saves.
        req.output_token_ids = list(range(1000, 1008))
        out = fake_scheduler_output(
            cached_req_ids=["r0"], num_scheduled={"r0": 8}, new_block_ids=[[[103]]]
        )
        conn.build_connector_meta(out)
        args = conn._http_executor.submit.call_args[0]
        self.assertEqual(args[3], 3)  # target_save_num
        self.assertEqual(conn._tracked["r0"].has_saved_block_num, 3)

    def test_save_threshold_counts_key_material_not_scheduled(self):
        # During real decode all_token_ids lags the scheduled count by one:
        # the token scheduled in this step is appended to it only once
        # sampled. A block whose last token -- and thus cache key -- is not
        # known yet must not be announced (the manager would return one
        # location fewer than announced and the worker would drop the whole
        # session). Regression test: the scheduled-count-derived block
        # count (a since-removed ledger field) did exactly that.
        conn = make_scheduler_connector(mbs=self.MBS)
        req, _ = self._new_request(conn, "r0", 40, 3)  # saved 2 blocks
        conn._http_executor.submit.reset_mock()
        # 8 more tokens scheduled (48 total) but only 7 appended to the
        # request: block 2's last token id is still unknown.
        req.output_token_ids = list(range(1000, 1007))
        out = fake_scheduler_output(
            cached_req_ids=["r0"], num_scheduled={"r0": 8}, new_block_ids=[[[103]]]
        )
        conn.build_connector_meta(out)
        conn._http_executor.submit.assert_not_called()
        self.assertEqual(conn._tracked["r0"].has_saved_block_num, 2)

        # The lagging token lands one step later: now the third block saves,
        # with a token list that really holds 48 ids.
        req.output_token_ids = list(range(1000, 1008))
        out = fake_scheduler_output(
            cached_req_ids=["r0"], num_scheduled={"r0": 1}, new_block_ids=[[[]]]
        )
        conn.build_connector_meta(out)
        args = conn._http_executor.submit.call_args[0]
        self.assertEqual(args[3], 3)  # target_save_num
        self.assertEqual(len(args[2]), 3 * self.MBS)  # token_ids sent
        self.assertEqual(conn._tracked["r0"].has_saved_block_num, 3)

    def test_save_request_drain_and_finish_paths(self):
        conn = make_scheduler_connector(mbs=self.MBS)
        req, _ = self._new_request(conn, "r0", 40, 3)
        state = conn._tracked["r0"]
        self.assertEqual(state.scheduled_saving_count, 1)

        # Finish while the save is still in flight: request must stay alive.
        keep, extra = conn.request_finished(req, [])
        self.assertTrue(keep)
        self.assertTrue(state.need_report_after_saving_finished)
        self.assertIn("r0", conn._tracked)

        # The async save lands: drained into to_save_requests and, because the
        # request already finished, a FinishRequest is emitted and state dropped.
        with conn._waiting_to_save_requests_lock:
            conn._waiting_to_save_requests.append(
                SaveRequest("r0", make_locations(2), [0, 1], "sess")
            )
        meta = conn.build_connector_meta(fake_scheduler_output())
        self.assertEqual(len(meta.to_save_requests), 1)
        self.assertEqual([f.req_id for f in meta.to_finish_requests], ["r0"])
        self.assertNotIn("r0", conn._tracked)

    def test_request_finished_when_saves_landed(self):
        conn = make_scheduler_connector(mbs=self.MBS)
        req, _ = self._new_request(conn, "r0", 40, 3)
        with conn._waiting_to_save_requests_lock:
            conn._waiting_to_save_requests.append(
                SaveRequest("r0", make_locations(2), [0, 1], "sess")
            )
        conn.build_connector_meta(fake_scheduler_output())
        keep, extra = conn.request_finished(req, [])
        self.assertTrue(keep)
        self.assertNotIn("r0", conn._tracked)
        meta = conn.build_connector_meta(fake_scheduler_output())
        self.assertEqual([f.req_id for f in meta.to_finish_requests], ["r0"])

    # ------------------------------------------------------------------ #
    # Hit accounting contract (kv_transfer_params)
    # ------------------------------------------------------------------ #
    # These counts travel to clients through vLLM's kv_transfer_params
    # (EngineCoreOutput -> RequestOutput -> the OpenAI response) and were
    # silently dropped in an earlier refactor (found only by human review);
    # the contract is pinned here so a future refactor cannot remove it
    # without a test failing.
    def test_finish_reports_hit_accounting(self):
        conn = make_scheduler_connector(mbs=self.MBS)
        req, _ = self._new_request(conn, "r0", 4 * self.MBS + 5, 4, num_locations=3)
        # No saves in flight: finish reports the accounting immediately.
        conn._tracked["r0"].scheduled_saving_count = 0
        conn._tracked["r0"].sent_saving_count = 0
        keep, extra = conn.request_finished(req, [])
        self.assertTrue(keep)
        self.assertEqual(
            extra,
            {
                "local_matched_token_num": 0,
                "remote_matched_token_num": 3 * self.MBS,
            },
        )
        self.assertIsInstance(extra["local_matched_token_num"], int)
        self.assertIsInstance(extra["remote_matched_token_num"], int)

    def test_finish_reports_hit_accounting_with_saves_in_flight(self):
        # The delayed-finish branch must report the same accounting: vLLM
        # consumes kv_transfer_params from whichever output finishes the
        # request.
        conn = make_scheduler_connector(mbs=self.MBS)
        req, _ = self._new_request(conn, "r0", 4 * self.MBS + 5, 4, num_locations=3)
        keep, extra = conn.request_finished(req, [])
        self.assertTrue(keep)
        self.assertEqual(
            extra,
            {
                "local_matched_token_num": 0,
                "remote_matched_token_num": 3 * self.MBS,
            },
        )

    def test_hit_accounting_follows_the_last_match_answer(self):
        # A re-ask with a grown local hit overwrites the accounting (the
        # last answer is what the request runs with), and the burned path
        # zeroes the remote half while keeping the local hit.
        conn = make_scheduler_connector(mbs=self.MBS)
        req = FakeRequest("r0", list(range(4 * self.MBS + 5)))
        conn._location_query_manager.locations = make_locations(3)
        conn._location_query_manager.in_flight = False
        conn.get_num_new_matched_tokens(req, 0)  # answer: 3 blocks
        self.assertEqual(conn._tracked["r0"].remote_matched_token_num, 3 * self.MBS)
        # Re-ask at a grown offset: local hit counted, remote re-answered.
        conn._location_query_manager.locations = make_locations(2)
        conn._location_query_manager.in_flight = False
        conn.get_num_new_matched_tokens(req, self.MBS)
        self.assertEqual(conn._tracked["r0"].local_matched_token_num, self.MBS)
        self.assertEqual(conn._tracked["r0"].remote_matched_token_num, 2 * self.MBS)

    def test_hit_accounting_burned_match_zeroes_remote(self):
        conn = make_scheduler_connector(
            mbs=self.MBS,
            num_groups=1,
            num_state_groups=1,
            locations=hybrid_locations([True, True]),
        )
        req = FakeRequest("r0", list(range(4 * self.MBS + 5)))
        conn.get_num_new_matched_tokens(req, 0)
        alloc(conn, req, 2 * self.MBS, [[100, 101], [50, 51]])
        # The re-ask after the burned match reports zero remote, and the
        # local hit (the offset vLLM re-asked at) stands.
        matched, _ = conn.get_num_new_matched_tokens(req, self.MBS)
        self.assertEqual(matched, 0)
        self.assertEqual(conn._tracked["r0"].local_matched_token_num, self.MBS)
        self.assertEqual(conn._tracked["r0"].remote_matched_token_num, 0)

    def test_canceled_save_unknown_request_no_crash(self):
        # Cancellations arrive from http_executor threads and may race request
        # teardown; an unknown req_id must be skipped, not KeyError.
        conn = make_scheduler_connector(mbs=self.MBS)
        with conn._canceled_save_request_ids_lock:
            conn._canceled_save_request_ids.append(("ghost", None))
        conn.build_connector_meta(fake_scheduler_output())  # must not raise

    def test_canceled_save_finishes_request(self):
        conn = make_scheduler_connector(mbs=self.MBS)
        req, _ = self._new_request(conn, "r0", 40, 3)
        conn.request_finished(req, [])  # save in flight -> delayed finish
        with conn._canceled_save_request_ids_lock:
            conn._canceled_save_request_ids.append(("r0", None))
        meta = conn.build_connector_meta(fake_scheduler_output())
        self.assertEqual([f.req_id for f in meta.to_finish_requests], ["r0"])
        self.assertNotIn("r0", conn._tracked)


class TestSchedulerWriteOwnership(unittest.TestCase):
    def setUp(self):
        self.scheduler = make_scheduler_connector()
        cache_manager = MagicMock()
        self.released = []
        cache_manager.free_block_ids.side_effect = lambda blocks: self.released.extend(
            blocks
        )
        self.scheduler.bind_kv_cache_manager(cache_manager)
        self.scheduler._pinned_saves.update({0: [100], 1: [101], 2: [102]})

    def test_ownerless_allocation_is_cancelled_and_freed_once(self):
        conn = self.scheduler
        conn._http_executor.submit.side_effect = lambda fn, *args: fn(*args)
        conn._waiting_to_save_requests.append(
            SaveRequest("removed", [{}], [0], "s1", pin_id=0)
        )
        meta = TairKvCacheConnectorMetadata(epoch=0)
        conn._collect_save_instructions(meta)
        conn._collect_save_instructions(meta)
        conn._coordinator_client.register_saves.assert_not_called()
        conn._manager_client.finish_write_cache.assert_called_once()
        payload = conn._manager_client.finish_write_cache.call_args.args[0]
        self.assertEqual(payload["success_blocks"], {"bool_masks": {"offset": 0}})
        self.assertEqual(self.released, [100])
        self.assertEqual(meta.to_save_requests, [])

    def test_uncertain_handoff_does_not_allow_second_finish_writer(self):
        conn = self.scheduler
        for idx in range(3):
            req = FakeRequest(f"r{idx}", list(range(16)))
            alloc(conn, req, 0, [[idx + 1]])
            conn._waiting_to_save_requests.append(
                SaveRequest(req.request_id, [{}], [0], f"s{idx}", pin_id=idx)
            )
        conn._coordinator_client.register_saves.side_effect = EventDeliveryError(True)
        meta = TairKvCacheConnectorMetadata(epoch=0)
        with self.assertRaises(EventDeliveryError):
            conn._collect_save_instructions(meta)
        conn._manager_client.finish_write_cache.assert_not_called()
        conn._http_executor.submit.assert_not_called()
        self.assertCountEqual(self.released, [100, 101, 102])
        self.assertEqual(conn._waiting_to_save_requests, [])
        self.assertFalse(meta.to_save_requests)
        conn._coordinator_client.register_saves.assert_called_once()

    def test_shutdown_cancels_queued_and_late_allocations_once(self):
        conn = self.scheduler
        conn._http_executor = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(conn._http_executor.shutdown)
        conn._waiting_to_save_requests.append(
            SaveRequest("ready", [{}], [0], "queued", pin_id=0)
        )
        entered = threading.Event()
        release = threading.Event()
        closed = threading.Event()

        def start(_):
            entered.set()
            release.wait(timeout=2)
            return {
                "write_session_id": "late",
                "locations": [{}],
                "block_mask": {"offset": 0},
            }

        conn._manager_client.start_write_cache.side_effect = start
        conn._location_query_manager.shutdown = closed.set
        job = conn._http_executor.submit(
            conn.start_save_kvcache_async, "pending", list(range(16)), 1, [], None, 1
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                self.assertTrue(entered.wait(timeout=1))
                closing = executor.submit(conn.shutdown)
                self.assertTrue(closed.wait(timeout=1))
            finally:
                release.set()
            closing.result(timeout=2)
        job.result(timeout=1)
        conn.shutdown()
        conn._coordinator_client.register_saves.assert_not_called()
        conn._coordinator_client.close.assert_called_once()
        requests = [
            call.args[0]
            for call in conn._manager_client.finish_write_cache.call_args_list
        ]
        self.assertCountEqual(
            [req["write_session_id"] for req in requests], ["queued", "late"]
        )
        self.assertEqual(self.released, [100, 101])
        self.assertEqual(conn._pinned_saves, {2: [102]})

    def _queue_tracked_saves(self):
        for idx in range(3):
            req = FakeRequest(f"r{idx}", list(range(16)))
            alloc(self.scheduler, req, 0, [[idx + 1]])
            self.scheduler._waiting_to_save_requests.append(
                SaveRequest(req.request_id, [{}], [0], f"s{idx}", pin_id=idx)
            )

    def test_one_registration_batch_can_accept_and_reject_different_saves(self):
        conn = self.scheduler
        self._queue_tracked_saves()
        conn._coordinator_client.register_saves.side_effect = None
        conn._coordinator_client.register_saves.return_value = [True, False, True]
        conn._http_executor.submit.side_effect = lambda fn, *args: fn(*args)
        meta = conn.build_connector_meta(fake_scheduler_output())
        conn._coordinator_client.register_saves.assert_called_once()
        self.assertEqual(
            [item.write_session_id for item in meta.to_save_requests], ["s0", "s2"]
        )
        conn._manager_client.finish_write_cache.assert_called_once()
        self.assertEqual(
            conn._manager_client.finish_write_cache.call_args.args[0][
                "write_session_id"
            ],
            "s1",
        )
        self.assertEqual(self.released, [101])

    def test_encoding_failure_cancels_every_unsent_lease(self):
        conn = self.scheduler
        self._queue_tracked_saves()
        conn._http_executor.submit.side_effect = lambda fn, *args: fn(*args)
        with patch.object(
            conn._coordinator_client,
            "register_saves",
            side_effect=TypeError("cannot encode"),
        ):
            meta = conn.build_connector_meta(fake_scheduler_output())
        self.assertEqual(meta.to_save_requests, [])
        self.assertEqual(self.released, [100, 101, 102])
        self.assertEqual(
            [
                call.args[0]["write_session_id"]
                for call in conn._manager_client.finish_write_cache.call_args_list
            ],
            ["s0", "s1", "s2"],
        )

    def test_shutdown_waits_for_batch_ownership_before_closing_http_executor(self):
        conn = self.scheduler
        self._queue_tracked_saves()
        conn._http_executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(conn._http_executor.shutdown)
        batch_entered = threading.Event()
        shutdown_entered = threading.Event()
        release_batch = threading.Event()

        def register(events):
            batch_entered.set()
            if not release_batch.wait(timeout=2):
                raise AssertionError("test failed to release registration")
            return [False] * len(events)

        def shutdown():
            shutdown_entered.set()
            conn.shutdown()

        conn._coordinator_client.register_saves.side_effect = register
        with ThreadPoolExecutor(max_workers=2) as executor:
            build = executor.submit(conn.build_connector_meta, fake_scheduler_output())
            try:
                self.assertTrue(batch_entered.wait(timeout=1))
                closing = executor.submit(shutdown)
                self.assertTrue(shutdown_entered.wait(timeout=1))
                self.assertFalse(closing.done())
            finally:
                release_batch.set()
            self.assertEqual(build.result(timeout=1).to_save_requests, [])
            closing.result(timeout=1)
        self.assertEqual(self.released, [100, 101, 102])
        self.assertEqual(conn._manager_client.finish_write_cache.call_count, 3)

    def test_worker_drain_proof_returns_handed_off_pins_without_another_step(self):
        conn = self.scheduler
        self._queue_tracked_saves()
        conn._ensure_drain_watcher = type(conn)._ensure_drain_watcher.__get__(conn)
        conn._coordinator_client.ranks_drained.return_value = True
        self.addCleanup(conn.shutdown)
        meta = conn.build_connector_meta(fake_scheduler_output())
        self.assertEqual([save.pin_id for save in meta.to_save_requests], [0, 1, 2])
        self.assertTrue(conn._workers_drained.wait(timeout=1))
        conn.shutdown()
        conn.update_connector_output(
            SimpleNamespace(kv_connector_worker_meta=SavePinCompletions({0, 1, 2}))
        )
        self.assertEqual(self.released, [100, 101, 102])
        self.assertFalse(conn._pinned_saves)
        conn._manager_client.finish_write_cache.assert_not_called()


if __name__ == "__main__":
    unittest.main()
