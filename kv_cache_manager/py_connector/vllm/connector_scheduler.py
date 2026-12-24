"""Scheduler side of the connector: matching, saving orchestration, finishing.

The scheduler role owns the request ledger (``_tracked``): per-request state
that compensates for information vLLM only provides inside hooks -- the
accumulated block tables (only increments arrive after the first
allocation), the save water-mark and the save-session ledger that decides
when a finished request's blocks may be freed. Entries are created on the
request's first allocation and dropped at retirement; requests that were
never allocated are never tracked.

Two small side tables carry the external-match discipline: ``_load_failed``
(requests whose load came back invalid) and ``_load_attempted`` (requests
that spent an external allocation -- relevant for hybrid models whose load
failures cannot be reported). The worker side lives in connector_worker; both
speak the vllm_common vocabulary.
"""

import os
import threading
import time
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

from kv_cache_manager.py_connector.common.logger import logger
from kv_cache_manager.py_connector.common.manager_client import KvCacheManagerClient
from kv_cache_manager.py_connector.common.tp_coordinator import (
    CoordinateMsgSerializer,
    CoordinateMessage,
    SendBlockStartEvent,
    TpCoordinatorClient,
)
from kv_cache_manager.py_connector.vllm.config import TairKvCacheConnectorExtraConfig
from kv_cache_manager.py_connector.vllm.location_query_manager import (
    manager_block_keys,
    LocationQueryManager,
)
from kv_cache_manager.py_connector.vllm.metadata import (
    FinishRequest,
    LoadRequest,
    SaveRequest,
    TairKvCacheConnectorMetadata,
)
from kv_cache_manager.py_connector.vllm.save_session import finish_abandoned
from kv_cache_manager.py_connector.vllm.vllm_common import (
    ATTN_ONLY_SPEC_GROUP,
    ALL_SPEC_GROUP,
    GroupMeta,
    PageGroupMeta,
    StateGroupMeta,
    build_spec_groups,
    spec_name,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks


#: Write-location acquisition can fail transiently. Retry a bounded number of
#: times on the connector executor, never on the scheduler thread. Reuse the
#: original trace id so every attempt belongs to the same logical write session.
_START_WRITE_ATTEMPTS = int(os.environ.get("KVCM_START_WRITE_ATTEMPTS", "8"))

#: Pause between those attempts, seconds.
_START_WRITE_RETRY_S = float(os.environ.get("KVCM_START_WRITE_RETRY_S", "1.0"))


@dataclass
class RequestLedger:
    """Per-request scheduler state, created on the request's first allocation.

    ``vllm_request`` is the live vLLM Request object; the token stream is
    read from it on demand (all_token_ids) and only its length is tracked
    here. ``has_saved_block_num`` anchors the incremental saves: blocks are
    saved once as the computed prefix crosses manager-block boundaries."""

    vllm_request: "Request"
    # Per kv_cache_group block table, in each group's own block_size units.
    block_ids_per_group: List[List[int]]
    # Manager blocks already saved (or covered by an external hit).
    has_saved_block_num: int
    # Hit accounting reported to vLLM at finish (kv_transfer_params -> the
    # OpenAI response): local = vLLM's own prefix-cache hit when the match
    # hook last answered, remote = the external hit it returned (clamped).
    # Written on the match hook's answer paths (initial / re-ask / burned),
    # read exactly once by _finish_request. Group-agnostic by design: both
    # are token-granular totals.
    local_matched_token_num: int = 0
    remote_matched_token_num: int = 0
    # Save-session ledger: sessions started vs sessions handed to the worker.
    scheduled_saving_count: int = 0
    sent_saving_count: int = 0
    # Set when the request finished while sessions were still in flight.
    need_report_after_saving_finished: bool = False
    receiving: bool = False


class ConnectorScheduler:
    """State and hooks for the scheduler-role connector instance."""

    _whole_page_mode = False

    def __init__(
        self,
        extra_config: TairKvCacheConnectorExtraConfig,
        group_metas: List[GroupMeta],
        manager_block_size: int,
        vllm_block_size: int,
        tp_size: int,
        manager_client: KvCacheManagerClient,
        coordinator_client: TpCoordinatorClient,
    ) -> None:
        self._extra_config = extra_config
        self._group_metas = group_metas
        self._whole_page_mode = any(
            isinstance(meta, PageGroupMeta) for meta in group_metas
        )
        self._num_groups = len(group_metas)
        self._state_group_idxs = [
            m.group_idx for m in group_metas if isinstance(m, StateGroupMeta)
        ]
        self._manager_block_size = manager_block_size
        self._vllm_block_size = vllm_block_size
        self._tp_size = tp_size
        self._manager_client = manager_client
        self._coordinator_client = coordinator_client

        self._epoch = 0
        # Location queries are latency-critical, while write-location calls may block.
        # Size the shared executor for both classes of work so save traffic cannot
        # starve location queries.
        self._http_executor = ThreadPoolExecutor(
            max_workers=32, thread_name_prefix="kvcm_http_"
        )
        self._location_query_manager = LocationQueryManager(
            manager_client,
            self._http_executor,
            extra_config.instance_id,
            extra_config.async_get_cache_location,
            extra_config.location_query_max_age_seconds,
            manager_block_size,
            use_block_keys=bool(self._state_group_idxs),
        )

        self._tracked: Dict[str, RequestLedger] = {}
        self._waiting_to_load_requests: List[LoadRequest] = []
        self._waiting_to_save_requests_lock = threading.Lock()
        self._waiting_to_save_requests: List[SaveRequest] = []
        self._waiting_to_finish_requests: List[FinishRequest] = []
        self._canceled_save_request_ids_lock = threading.Lock()
        self._canceled_save_request_ids: List[str] = []
        # A late StartWriteCache response self-drains once teardown has begun.
        self._stopping = False
        # External-match discipline; cleaned at retirement.
        self._load_failed: set = set()
        self._load_attempted: set = set()
        # boundary_state_offloads is authoritative for the boundary-to-page mapping.
        # Snapshot it with the same step's block table and prune freed pages; never
        # infer state completeness from append-only allocation history.
        self._state_pages: Dict[str, Dict[int, Dict[int, int]]] = {}

    def shutdown(self) -> None:
        """Close queued write leases before releasing their producer.

        ``ThreadPoolExecutor.shutdown(wait=False)`` lets an already-running
        StartWriteCache finish later. Its success path checks ``_stopping`` and
        calls the same idempotent drain after enqueueing, so neither an early
        nor a late response is left for the manager to expire silently.
        """
        self._stopping = True
        self._finish_queued_sessions()
        self._location_query_manager.shutdown()
        self._http_executor.shutdown(wait=False)
        self._finish_queued_sessions()

    def _finish_queued_sessions(self) -> None:
        """Finish save requests no worker will consume, exactly once."""
        with self._waiting_to_save_requests_lock:
            queued = self._waiting_to_save_requests
            self._waiting_to_save_requests = []
        for save_req in queued:
            finish_abandoned(
                manager_client=self._manager_client,
                instance_id=self._extra_config.instance_id,
                write_session_id=save_req.write_session_id,
                num_blocks=len(save_req.manager_block_idxes),
                reason="the scheduler stopped before handing the session to a worker",
            )

    # ------------------------------------------------------------------ #
    # Optional engine lifecycle hooks (no-ops for the built-in data plane)
    # ------------------------------------------------------------------ #
    def bind_block_pool(self, block_pool: object) -> None:
        """Receive the engine block pool when a subclass holds page references."""

    def on_load_allocated(self, request: "Request", blocks: "KVCacheBlocks") -> None:
        """Runs after an external LoadRequest has been fully addressed."""

    def on_finished_sending(self, req_id: str) -> None:
        """Runs when the engine confirms a request's saves have finished."""

    def on_finished_recving(self, req_id: str) -> None:
        """Runs when the engine confirms a request's load has drained."""

    def on_request_retired(self, req_id: str) -> None:
        """Runs after the scheduler drops its own per-request state."""

    def _vetoed_save_requests(self) -> frozenset[str]:
        """Additional requests whose in-flight saves must never publish."""
        return frozenset()

    # ------------------------------------------------------------------ #
    # Hybrid state coverage
    # ------------------------------------------------------------------ #
    def _spec_groups(self) -> List[dict]:
        """LocationSpecGroups for registration; see vllm_common.build_spec_groups."""
        return build_spec_groups(self._group_metas, self._tp_size)

    def _group_block_size(self, group_idx: int) -> int:
        for meta in self._group_metas:
            if meta.group_idx == group_idx:
                return meta.block_size
        raise KeyError(f"no such transferred group: {group_idx}")

    def _record_state_offers(
        self,
        scheduler_output: "SchedulerOutput",
        snapshots: Optional[Dict[str, Tuple[List[int], ...]]] = None,
    ) -> Dict[str, List[Tuple[int, int]]]:
        """Read exact boundary-page offers and retain only owned source pages.

        Detached checkpoints are populated by this step's forward. Their
        backing pages may be reused after the step, so the returned entries
        must be removed once this step's save plans have copied their IDs.
        """
        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        detached: Dict[str, List[Tuple[int, int]]] = {}
        if not self._state_group_idxs or block_state is None:
            return detached
        offers = getattr(block_state, "boundary_state_offloads", None) or {}
        checkpoints = getattr(scheduler_output, "mamba_prefill_checkpoints", None) or {}
        if snapshots is None:
            snapshots = getattr(block_state, "block_ids", None) or {}
        for req_id, entries in offers.items():
            if self._whole_page_mode and req_id not in snapshots:
                continue
            mine = self._state_pages.setdefault(req_id, {})
            for gid, page, boundary in entries:
                if gid not in self._state_group_idxs or page <= 0 or boundary <= 0:
                    continue
                if boundary % self._group_block_size(gid):
                    continue
                mine.setdefault(gid, {})[boundary] = page
        for req_id, snapshot in snapshots.items():
            mine = self._state_pages.get(req_id, {})
            for gid, pages in list(mine.items()):
                table = snapshot[gid]
                if not self._whole_page_mode:
                    live = set(table)
                    mine[gid] = {b: p for b, p in pages.items() if p in live}
                    continue
                kept = {}
                checkpoint = checkpoints.get(gid, {}).get(req_id)
                for boundary, page in pages.items():
                    logical = boundary // self._manager_block_size - 1
                    if not 0 <= logical < len(table):
                        continue
                    if table[logical] == page:
                        kept[boundary] = page
                    elif (
                        checkpoint is not None
                        and checkpoint[1] == page
                        and 0
                        < checkpoint[0]
                        <= scheduler_output.num_scheduled_tokens.get(req_id, 0)
                        and (gid, page, boundary) in offers.get(req_id, ())
                    ):
                        kept[boundary] = page
                        detached.setdefault(req_id, []).append((gid, boundary))
                mine[gid] = kept
        return detached

    def _state_pages_for(self, req_id: str, gid: int) -> Dict[int, int]:
        return self._state_pages.get(req_id, {}).get(gid, {})

    def _tables_with_state_pages(
        self, ledger: RequestLedger, num_blocks: int
    ) -> List[List[int]]:
        """The block tables the worker will translate through.

        Attention groups keep the allocation log (their pages are the request's
        own KV rows); a state group's entry for manager block mb is replaced by
        the page the engine handed off for boundary (mb+1)*mbs, or 0 when no
        hand-off exists -- which is exactly the block the mask marks incomplete.
        """
        tables = [list(group) for group in ledger.block_ids_per_group]
        if not self._state_group_idxs:
            return tables
        mbs = self._manager_block_size
        for gid in self._state_group_idxs:
            pages = self._state_pages_for(ledger.vllm_request.request_id, gid)
            table = tables[gid]
            for mb in range(num_blocks):
                page = pages.get((mb + 1) * mbs, 0)
                if mb < len(table):
                    table[mb] = page
        return tables

    def _state_complete_mask(
        self, ledger: RequestLedger, manager_block_idxes: Sequence[int]
    ) -> List[bool]:
        """Per manager block: does *every* state group hold a real state?

        A manager block's key promises the prefix that ends at its last token,
        so the state it needs is the one at ``boundary = (mb+1) * mbs`` -- the
        engine's hand-off names exactly those boundaries. A boundary without an
        offer (or whose page the engine has since freed) is *not* servable: an
        attention-only block may still be published, but a reader is truncated
        to the last block that carries every state group's page.

        Two off-by-ones are possible here and both were shipped once: `mb`
        publishes a state one block behind the key, and
        `((mb+1)*mbs)//gbs` one block ahead; a reader then resumes from a state
        that does not match its prefix.
        """
        if not self._state_group_idxs:
            return [True] * len(manager_block_idxes)
        mbs = self._manager_block_size
        req_id = ledger.vllm_request.request_id
        pages = {
            gid: self._state_pages_for(req_id, gid) for gid in self._state_group_idxs
        }
        return [
            all(pages[gid].get((mb + 1) * mbs, 0) for gid in self._state_group_idxs)
            for mb in manager_block_idxes
        ]

    def _num_allocated_blocks(self, ledger: RequestLedger) -> int:
        """Min allocated block-table length across the *transferred* groups.

        ``block_ids_per_group`` is indexed by the vLLM group index and includes
        groups skipped by ``parse_groups`` (EAGLE/MTP drafters). A drafter's
        block table can lag behind the target model's, so including it in the
        min would permanently understate how many blocks are saveable."""
        if not ledger.block_ids_per_group:
            return 0
        return min(
            len(ledger.block_ids_per_group[meta.group_idx])
            for meta in self._group_metas
        )

    # ------------------------------------------------------------------ #
    # External matching
    # ------------------------------------------------------------------ #
    def _location_covers_states(self, location: dict) -> bool:
        """Does this published block carry every state group's spec for a rank?

        A hybrid block saved without a materialized recurrent state is published
        under the attention-only spec group, so its location simply has no spec
        for the state groups. ``getCacheLocation`` reports the real coverage,
        which is what makes the sparsity visible here.
        """
        names = {
            spec.get("name")
            for spec in location.get("location_specs", [])
            if not self._whole_page_mode or spec.get("uri")
        }
        return all(
            spec_name(rank, group_idx, whole_page=self._whole_page_mode) in names
            for rank in range(self._tp_size)
            for group_idx in self._state_group_idxs
        )

    def _external_match_burned(self, req_id: str) -> bool:
        """Has this request lost its option of an external match?

        * single-group block table: load failures are reported to vLLM
          (report_failures=True in the worker's start_load_kv) and come back
          as invalid block ids in update_connector_output -- the explicit
          signal. A mere preemption re-query keeps its match: the loaded KV
          is healthy, only the scheduling position was lost.
        * multi-group block table (hybrid, or a skipped EAGLE/MTP drafter
          group alongside the transferred attention group): vLLM's
          invalid-block recovery unpacks a single group (upstream TODO), so
          failures cannot be reported and no signal ever comes back. The
          request instead gets one conservative shot: any allocation for an
          external hit burns the match, because a failed block cannot be
          told apart from a healthy one afterwards.

        The shape is read from the block-table snapshot recorded at
        allocation time (``ledger.block_ids_per_group``): it mirrors
        kv_cache_manager.get_block_ids, the tuple the recovery path unpacks,
        and its length -- the group count -- is model-static.
        """
        if req_id in self._load_failed:
            return True
        if req_id not in self._load_attempted:
            return False
        ledger = self._tracked.get(req_id)
        if ledger is None or not ledger.block_ids_per_group:
            # Defensive: every load attempt is recorded through
            # update_state_after_alloc, which snapshots the block table.
            # Without a snapshot the recovery shape is unknown; keep the
            # match rather than burn it blindly.
            return False
        return len(ledger.block_ids_per_group) > 1

    @staticmethod
    def _has_token_only_cache_key(request: "Request") -> bool:
        # Manager keys contain only token IDs; these inputs add model context
        # that is not represented by those IDs.
        return not (
            request.mm_features
            or request.lora_request
            or request.cache_salt
            or request.prompt_embeds is not None
        )

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> Tuple[Optional[int], bool]:
        """Answer vLLM's per-request question: beyond the ``num_computed_tokens``
        it already has, how many more tokens can the external KV supply?

        A pure query: it never blocks (an in-flight manager query returns
        None and vLLM re-asks next step) and never mutates request state.
        The answer is cached per request; ``update_state_after_alloc``
        consumes it and turns it into the LoadRequest once vLLM allocates
        blocks for the hit.

        Returns ``(external_tokens, load_kv_async)``: ``None`` while the
        query is in flight; ``0`` when there is no hit, or the request's
        match is burned (see ``_external_match_burned``); ``>0`` for a
        block-aligned count clamped to a prefix vLLM can safely resume from
        (``_safe_external_prefix``).
        """
        req_id = request.request_id
        if self._external_match_burned(req_id):
            # vLLM re-asks whenever a request falls back to the waiting queue:
            # preemption, or a failed load under kv_load_failure_policy=
            # recompute. For this request the external match is burned --
            # see _external_match_burned for which signal burned it. Whatever
            # is left, vLLM recomputes locally.
            logger.warning(
                "req:%s re-queried after an external load attempt, skip external match",
                req_id,
            )
            # Hit accounting: this re-ask answers "no external match";
            # the local hit stands, the remote hit is spent.
            ledger = self._tracked.get(req_id)
            if ledger is not None:
                ledger.local_matched_token_num = num_computed_tokens
                ledger.remote_matched_token_num = 0
            return 0, False

        if self._whole_page_mode and (
            num_computed_tokens % self._manager_block_size
            or not self._has_token_only_cache_key(request)
        ):
            return 0, False
        computed_blocks = num_computed_tokens // self._manager_block_size
        need_load_locations = self._location_query_manager.get_locations_for_query(
            request, computed_blocks
        )
        if need_load_locations is None:
            return None, False

        need_load_locations = self._safe_external_prefix(
            req_id, need_load_locations, num_computed_tokens, request.num_tokens
        )
        # Cache the clamped answer: the allocation consumes exactly this.
        self._location_query_manager.store_result(req_id, need_load_locations)
        new_matched_count = len(need_load_locations) * self._manager_block_size
        # Hit accounting: record the answer the request will finish with
        # (local = vLLM's hit when asked, remote = this clamped answer).
        ledger = self._tracked.get(req_id)
        if ledger is None:
            ledger = RequestLedger(
                vllm_request=request,
                block_ids_per_group=[],
                has_saved_block_num=0,
            )
            self._tracked[req_id] = ledger
        ledger.local_matched_token_num = num_computed_tokens
        ledger.remote_matched_token_num = new_matched_count
        logger.info("req:%s matched %d external tokens", req_id, new_matched_count)
        return new_matched_count, new_matched_count > 0

    def _safe_external_prefix(
        self,
        req_id: str,
        locations: List[dict],
        num_computed_tokens: int,
        num_tokens: int,
    ) -> List[dict]:
        """Clamp an external match to the longest prefix vLLM can resume from.

        Two constraints, both only ever trimming the tail, so the answer is
        the longest prefix satisfying both at once:

        * the match must end on a state-complete block -- a hybrid request
          resumes from the recurrent state ending the reused prefix, so an
          ending block without one is unloadable however much attention KV
          precedes it;
        * at least one token must stay uncomputed -- logits are not part of
          the KV cache, so the model still needs one token to sample from,
          and vLLM's synchronous-load path asserts num_new_tokens > 0
          (vLLM's own connectors apply the same cap).

        Full-attention models have no state groups and only feel the cap.
        """
        # Cap: how many leading blocks may be matched at all.
        limit = len(locations)
        while (
            limit
            and num_computed_tokens + limit * self._manager_block_size >= num_tokens
        ):
            limit -= 1
        if limit < len(locations):
            logger.info(
                "req:%s capped external match from %d to %d blocks "
                "(a full hit leaves no token to sample from)",
                req_id,
                len(locations),
                limit,
            )
        if self._whole_page_mode:
            required = {
                spec_name(rank, meta.group_idx, whole_page=True)
                for rank in range(self._tp_size)
                for meta in self._group_metas
                if isinstance(meta, PageGroupMeta)
            }
            for idx, location in enumerate(locations[:limit]):
                available = {
                    spec.get("name")
                    for spec in location.get("location_specs", ())
                    if spec.get("uri")
                }
                if not required.issubset(available):
                    logger.info(
                        "req:%s missing full-prefix specs at block %d", req_id, idx
                    )
                    limit = idx
                    break
        # Within that allowance the match may only end on a block carrying
        # the recurrent state: scan for the last one.
        keep = 0
        for i, location in enumerate(locations[:limit]):
            if self._location_covers_states(location):
                keep = i + 1
        if keep < limit:
            logger.info(
                "req:%s truncated external match from %d to %d blocks "
                "(no recurrent state at the end)",
                req_id,
                limit,
                keep,
            )
        return locations[:keep]

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        """First (or re-) allocation: record the ledger and ship the load.

        The block tables arrive here whole, once per allocation; increments
        come later through the scheduling output. When vLLM allocated for an
        external hit, the query the match hook cached is consumed and turned
        into the LoadRequest -- at this point, and only here, both halves of
        its address are known (manager locations + physical slots)."""
        req_id = request.request_id
        ledger = self._tracked.get(req_id)
        if ledger is None:
            ledger = RequestLedger(
                vllm_request=request,
                block_ids_per_group=[],
                has_saved_block_num=0,
            )
            self._tracked[req_id] = ledger
        ledger.block_ids_per_group = [list(b) for b in blocks.get_block_ids()]

        if num_external_tokens <= 0:
            return
        consumed = self._location_query_manager.consume_locations(req_id)
        if consumed is None:
            # Invariant violation: vLLM allocated blocks for an external hit
            # (num_external_tokens > 0) only after the match hook answered
            # positively, and that answer was stored for exactly this
            # consumption. No cached answer here means the match/alloc
            # contract is broken -- vLLM would run the request on KV that
            # was never loaded. Fail closed: a traceback beats silently
            # corrupting the request's output.
            raise RuntimeError(
                f"req {req_id}: allocated for {num_external_tokens} external "
                f"tokens but no cached location query exists; the match hook "
                f"did not answer, or its answer was consumed/invalidated "
                f"before this allocation"
            )
        locations, computed_blocks = consumed
        if (
            self._whole_page_mode
            and num_external_tokens != len(locations) * self._manager_block_size
        ):
            raise RuntimeError(
                f"req {req_id}: allocation disagrees with whole-page load plan"
            )
        # Blocks were allocated for an external hit: the request is now
        # spending its external load (burns hybrid re-queries).
        self._load_attempted.add(req_id)
        if not locations:
            return
        ledger.receiving = True
        total_remote_blocks = computed_blocks + len(locations)
        ledger.has_saved_block_num = total_remote_blocks
        self._waiting_to_load_requests.append(
            LoadRequest(
                req_id=req_id,
                manager_block_idxes=list(range(computed_blocks, total_remote_blocks)),
                need_load_locations=locations,
                all_block_ids=[list(b) for b in ledger.block_ids_per_group],
            )
        )
        self.on_load_allocated(request, blocks)

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        """Consume the worker's step output: mark requests whose external
        load failed, at request granularity.

        vLLM reports invalid blocks, not requests; a block id is matched
        against the block tables recorded in update_state_after_alloc. One
        failed block is enough -- the request recomputes as a whole, which
        blocks to recompute exactly is vLLM's decision.
        """
        failed_requests = getattr(connector_output, "failed_recving", None) or ()
        self._load_failed.update(self._tracked.keys() & failed_requests)
        invalid = getattr(connector_output, "invalid_block_ids", None)
        if invalid:
            for req_id, ledger in self._tracked.items():
                if any(
                    b in invalid
                    for group_ids in ledger.block_ids_per_group
                    for b in group_ids
                ):
                    self._load_failed.add(req_id)
                    logger.warning(
                        "req:%s external load failed (invalid blocks "
                        "reached its block table)",
                        req_id,
                    )
        for req_id in getattr(connector_output, "finished_sending", None) or ():
            self.on_finished_sending(req_id)
        for req_id in getattr(connector_output, "finished_recving", None) or ():
            if ledger := self._tracked.get(req_id):
                ledger.receiving = False
            self.on_finished_recving(req_id)

    # ------------------------------------------------------------------ #
    # Per-step metadata assembly and saving orchestration
    # ------------------------------------------------------------------ #
    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> TairKvCacheConnectorMetadata:
        """Assemble one engine step's envelope (see TairKvCacheConnectorMetadata).

        Two sources feed the envelope: vLLM's scheduling output for this step
        (block-table increments for continuing requests) and the residue of
        earlier steps' async work (admitted loads, resolved save sessions,
        retirements). Only the last stage depends on the others: save
        settlement may retire a request within this step, so finishes flush
        last.
        """
        meta = TairKvCacheConnectorMetadata(self._epoch)
        self._epoch += 1
        meta.preempted_req_ids = frozenset(
            getattr(scheduler_output, "preempted_req_ids", ()) or ()
        )

        if self._whole_page_mode:
            for req_id in meta.preempted_req_ids:
                self._state_pages.pop(req_id, None)
            block_state = scheduler_output.kv_connector_block_state
            snapshots = {}
            if block_state is not None:
                active = block_state.req_ids & self._tracked.keys()
                for req_id in active - meta.preempted_req_ids:
                    if snapshot := block_state.get_block_ids(req_id):
                        snapshots[req_id] = snapshot
            detached = self._record_state_offers(scheduler_output, snapshots)
            scheduled_checkpoints = {
                req_id: scheduler_output.num_scheduled_tokens[req_id]
                for req_id in detached
            }
            try:
                self._dispatch_incremental_saves(snapshots, scheduled_checkpoints)
            finally:
                for req_id, entries in detached.items():
                    for gid, boundary in entries:
                        self._state_pages[req_id][gid].pop(boundary)
        else:
            self._ingest_scheduled_reqs(scheduler_output)
            self._record_state_offers(scheduler_output)
            self._dispatch_incremental_saves()
        self._collect_load_instructions(meta)
        self._collect_save_instructions(meta)
        self._collect_finish_instructions(meta)
        meta.vetoed_save_req_ids = frozenset(self._vetoed_save_requests())
        return meta

    def _ingest_scheduled_reqs(self, scheduler_output: "SchedulerOutput") -> None:
        """Absorb vLLM's scheduling list into the request ledger.

        The block tables are the scheduler's ledger: vLLM hands them over
        once per first allocation (update_state_after_alloc /
        scheduled_new_reqs), then only as increments (cached_reqs.
        new_block_ids). Accumulating them here is what lets later stages
        translate manager blocks into physical slots for the worker's
        instructions. A preemption resume replaces the whole table
        (re-allocation maps the same logical blocks to fresh slots)."""
        for vllm_req in scheduler_output.scheduled_new_reqs:
            ledger = self._tracked.get(vllm_req.req_id)
            if ledger is None:
                # update_state_after_alloc creates the ledger before vLLM
                # can schedule the request, so this only fires on a broken
                # hook-order contract: log it loudly instead of silently
                # dropping the block table.
                logger.warning(
                    "scheduled new req %s has no ledger (hook-order "
                    "contract broken?); its block table is not recorded",
                    vllm_req.req_id,
                )
                continue
            ledger.block_ids_per_group = [list(b) for b in vllm_req.block_ids]

        cached_reqs = scheduler_output.scheduled_cached_reqs
        for idx, req_id in enumerate(cached_reqs.req_ids):
            ledger = self._tracked.get(req_id)
            if ledger is None:
                if hasattr(cached_reqs, "resumed_req_ids"):
                    resumed = req_id in cached_reqs.resumed_req_ids
                else:
                    resumed = cached_reqs.resumed_from_preemption[idx]
                logger.warning(
                    "scheduled cached req %s has no ledger (resumed=%s, "
                    "scheduled_tokens=%d); its block increments are not "
                    "recorded",
                    req_id,
                    resumed,
                    scheduler_output.num_scheduled_tokens[req_id],
                )
                continue

            if hasattr(cached_reqs, "resumed_req_ids"):
                resumed = req_id in cached_reqs.resumed_req_ids
            else:
                resumed = cached_reqs.resumed_from_preemption[idx]

            new_block_ids = cached_reqs.new_block_ids[idx]
            if new_block_ids is None:
                # https://github.com/vllm-project/vllm/pull/23262: None when
                # no group got new blocks this step (get_block_ids with
                # allow_none=True). Keep the recorded table as-is: a resumed
                # request with nothing allocated has no fresh slots to record.
                continue
            if resumed:
                ledger.block_ids_per_group = [list(b) for b in new_block_ids]
            else:
                for group_ids, new_ids in zip(
                    ledger.block_ids_per_group, new_block_ids
                ):
                    group_ids.extend(new_ids)

    def _clamp_save_window(self, ledger: RequestLedger, target_save_num: int) -> int:
        """The upper bound, in manager blocks, of this step's save window.

        Identity here: the stock scheduler saves every block the token stream
        has reached. A cache child that publishes per-block recurrent state
        overrides this to hold the window back while the window's last block
        has no state to publish yet (a recurrent-state connector: the engine hands a
        boundary over in the step *after* the one that filled its block, so an
        unclamped window announces the last block of every prefill
        attention-only and no reader can ever resume from it).
        """
        return target_save_num

    def _dispatch_incremental_saves(
        self,
        snapshots: Optional[Dict[str, Tuple[List[int], ...]]] = None,
        scheduled_checkpoints: Optional[Dict[str, int]] = None,
    ) -> None:
        """Acquire write locations for newly saveable cache blocks.

        Whole-page snapshots are handed to this step's worker. Legacy
        leases are resolved asynchronously and can arrive in a later step.
        """
        whole_pages = self._whole_page_mode
        ledgers = (
            (self._tracked[req_id] for req_id in snapshots)
            if snapshots is not None
            else self._tracked.values()
        )
        for ledger in ledgers:
            if whole_pages:
                request = ledger.vllm_request
                if snapshots is None or not self._has_token_only_cache_key(request):
                    continue
                ledger.block_ids_per_group = [
                    list(group) for group in snapshots[request.request_id]
                ]
            # Count blocks by the key material (all_token_ids), never by the
            # scheduled token count: during decode all_token_ids lags one
            # token behind (the token scheduled in this step is appended only
            # once sampled), so a scheduled-count-derived block count
            # announces blocks whose last token -- and thus cache key -- is
            # not known yet. The manager then returns one location fewer
            # than announced and the worker's strict alignment check drops
            # the whole session. The allocated cap still bounds the other
            # way: under chunked prefill all_token_ids runs ahead of the
            # computed KV.
            target_save_num = (
                min(
                    len(ledger.vllm_request.all_token_ids),
                    self._num_allocated_blocks(ledger) * self._vllm_block_size,
                )
                // self._manager_block_size
            )
            target_save_num = self._clamp_save_window(ledger, target_save_num)
            if whole_pages:
                # Allocation can run ahead of the worker. Store only processed
                # pages and wait for a materialized recurrent tip before writing.
                safe_tokens = request.num_computed_tokens - request.num_in_flight_tokens
                if scheduled_checkpoints is not None:
                    # Detached checkpoint pages and their attention rows will
                    # be populated before this step's worker stages the save.
                    safe_tokens += scheduled_checkpoints.get(request.request_id, 0)
                target_save_num = min(
                    target_save_num, safe_tokens // self._manager_block_size
                )
                while target_save_num > ledger.has_saved_block_num:
                    if self._state_complete_mask(ledger, [target_save_num - 1])[0]:
                        break
                    target_save_num -= 1
            if target_save_num > ledger.has_saved_block_num:
                logger.info(
                    "req:%s incremental save: %d -> %d blocks "
                    "(tokens=%d, allocated=%d)",
                    ledger.vllm_request.request_id,
                    ledger.has_saved_block_num,
                    target_save_num,
                    len(ledger.vllm_request.all_token_ids),
                    self._num_allocated_blocks(ledger),
                )
                ledger.scheduled_saving_count += 1
                # Per-block state completeness and the state pages themselves
                # must be read here, in the scheduler loop, from this step's
                # hand-off: the http_executor thread would race against later
                # steps, and the block table alone cannot name a boundary's
                # current page (see _record_state_offers).
                mask = self._state_complete_mask(ledger, range(target_save_num))
                tables = self._tables_with_state_pages(ledger, target_save_num)
                args = (
                    ledger.vllm_request.request_id,
                    ledger.vllm_request.all_token_ids[
                        : target_save_num * self._manager_block_size
                    ],
                    target_save_num,
                    mask,
                    tables,
                )
                if whole_pages:
                    # The same step must hand the snapshot to the worker,
                    # before vLLM can reuse a state page from this offer.
                    lease_start = time.monotonic()
                    self.start_save_kvcache_async(*args)
                    logger.debug(
                        "req:%s acquired write lease in %.3fs",
                        ledger.vllm_request.request_id,
                        time.monotonic() - lease_start,
                    )
                else:
                    self._http_executor.submit(self.start_save_kvcache_async, *args)
            if not whole_pages or target_save_num > ledger.has_saved_block_num:
                ledger.has_saved_block_num = target_save_num

    def _collect_load_instructions(self, meta: TairKvCacheConnectorMetadata) -> None:
        """Hand the worker the loads whose blocks were allocated.

        LoadRequests are built by update_state_after_alloc, at the moment
        both halves of their address (manager locations + physical slots)
        became known; this stage only moves them into the envelope."""
        for load_req in self._waiting_to_load_requests:
            meta.add_load_request(load_req)
        self._waiting_to_load_requests = []

    def _collect_save_instructions(self, meta: TairKvCacheConnectorMetadata) -> None:
        """Hand the worker the save sessions whose write locations have
        arrived, and settle finished requests whose saving is now complete.

        Canceled sessions (start_write_cache failed on the http thread)
        settle here too: they count as sent, so a request waiting only on
        them can be retired.
        """
        with self._waiting_to_save_requests_lock:
            new_save_reqs = self._waiting_to_save_requests
            self._waiting_to_save_requests = []
        for save_req in new_save_reqs:
            ledger = self._tracked.get(save_req.req_id)
            if ledger is None:
                logger.warning(
                    "request %s retired before its save was handed over; "
                    "finishing the session as unwritten",
                    save_req.req_id,
                )
                finish_abandoned(
                    manager_client=self._manager_client,
                    instance_id=self._extra_config.instance_id,
                    write_session_id=save_req.write_session_id,
                    num_blocks=len(save_req.manager_block_idxes),
                    reason="the request retired before the save was handed over",
                )
                continue
            # Snapshot the ledger for the worker unless the dispatch already
            # snapshotted it together with the state mask (see
            # _tables_with_state_pages): a later step's table would name pages
            # the mask was not computed against.
            if not save_req.all_block_ids:
                save_req.all_block_ids = [list(b) for b in ledger.block_ids_per_group]
            meta.add_save_request(save_req)
            ledger.sent_saving_count += 1
            if (
                ledger.need_report_after_saving_finished
                and ledger.scheduled_saving_count == ledger.sent_saving_count
            ):
                self._retire_request(save_req.req_id)

        self.handle_canceled_save_req()

    def _collect_finish_instructions(self, meta: TairKvCacheConnectorMetadata) -> None:
        """Flush retirements queued since the last step. Runs last on purpose:
        save settlement above may retire a request within this very step."""
        for finish_req in self._waiting_to_finish_requests:
            meta.add_finish_request(finish_req)
        self._waiting_to_finish_requests = []

    def _retire_request(self, req_id: str, *, notify_worker: bool = True) -> None:
        """The request's save obligations are settled: tell the worker to drop
        its bookkeeping and stop tracking the request ourselves."""
        if notify_worker:
            self._waiting_to_finish_requests.append(FinishRequest(req_id))
        self._tracked.pop(req_id, None)
        self._state_pages.pop(req_id, None)
        self._load_failed.discard(req_id)
        self._load_attempted.discard(req_id)
        self._location_query_manager.invalidate(req_id)
        self.on_request_retired(req_id)

    def start_save_kvcache_async(
        self,
        req_id: str,
        token_ids: Sequence[int],
        target_save_num: int,
        state_complete_mask: List[bool],
        block_tables: Optional[List[List[int]]] = None,
    ) -> None:
        """Ask the manager for write locations for a request's first
        ``target_save_num`` manager blocks.

        ``state_complete_mask[i]`` says whether manager block i has a
        materialized recurrent state. Blocks without one are announced under
        the attention-only spec group, so the manager allocates (and later
        advertises) only the specs that will really hold data -- absence is
        never encoded as a successful write.
        """
        # Each key includes the complete preceding prefix, even when the
        # manager's write mask selects only a suffix of the blocks.
        keys = manager_block_keys(token_ids, self._manager_block_size)
        request = {
            "trace_id": "%s_%d" % (req_id, self._epoch),
            "instance_id": self._extra_config.instance_id,
            "write_timeout_seconds": self._extra_config.write_timeout_seconds,
        }
        if self._state_group_idxs:
            assert len(state_complete_mask) == target_save_num, (
                f"state mask {len(state_complete_mask)} != {target_save_num} blocks"
            )
            assert keys and len(keys) == target_save_num, (
                f"block keys {len(keys)} != {target_save_num} blocks or empty write"
            )
            # Managers that validate group names before deriving keys need an
            # explicit key for every group entry.
            request["block_keys"] = keys
            request["location_spec_group_names"] = [
                ALL_SPEC_GROUP if complete else ATTN_ONLY_SPEC_GROUP
                for complete in state_complete_mask
            ]
            if not all(state_complete_mask):
                logger.info(
                    "req:%s saving %d/%d blocks without a recurrent "
                    "state (attention specs only)",
                    req_id,
                    state_complete_mask.count(False),
                    target_save_num,
                )
        else:
            request["block_keys"] = []
            request["token_ids"] = (
                token_ids if isinstance(token_ids, list) else list(token_ids)
            )
        if len(keys) <= 4:
            logger.info(
                "req:%s save keys: n_tokens=%d block_keys=%s",
                req_id,
                len(token_ids),
                keys,
            )
        response = None
        last_error: Optional[Exception] = None
        for attempt in range(_START_WRITE_ATTEMPTS):
            try:
                response = self._manager_client.start_write_cache(request)
                break
            except Exception as e:  # noqa: BLE001 - retried, then cancelled
                last_error = e
                if attempt + 1 < _START_WRITE_ATTEMPTS:
                    logger.info(
                        "req:%s start_write_cache attempt %d/%d failed, retrying: %s",
                        req_id,
                        attempt + 1,
                        _START_WRITE_ATTEMPTS,
                        e,
                    )
                    time.sleep(_START_WRITE_RETRY_S)
        if response is None:
            logger.warning(
                "start_write_cache error after %d attempt(s), skip saving: %s",
                _START_WRITE_ATTEMPTS,
                last_error,
            )
            with self._canceled_save_request_ids_lock:
                self._canceled_save_request_ids.append(req_id)
            return

        locations = response["locations"]
        write_session_id = response["write_session_id"]
        mask = response.get("block_mask") or {}
        if "bool_masks" in mask:
            values = mask["bool_masks"].get("values", [])
            mask_summary = (
                f"bool_masks offset={mask['bool_masks'].get('offset')} "
                f"total={len(values)} "
                f"existing={sum(1 for v in values if v)}"
            )
        else:
            mask_summary = f"offset={mask.get('offset')}"
        logger.info(
            "req:%s save session %s: block_mask %s locations=%d",
            req_id,
            write_session_id[:8],
            mask_summary,
            len(locations),
        )
        logger.debug(
            "req:%s save session %s: block_mask=%s locations=%d",
            req_id,
            write_session_id[:8],
            response.get("block_mask"),
            len(locations),
        )

        if not locations:
            try:
                self._manager_client.finish_write_cache(
                    {
                        "trace_id": "finish_%s" % write_session_id[:8],
                        "instance_id": self._extra_config.instance_id,
                        "write_session_id": write_session_id,
                        "success_blocks": {"bool_masks": {"offset": 0}},
                    }
                )
            except Exception as e:
                logger.warning(
                    "finish_write_cache failed, session: %s, error: %s",
                    write_session_id,
                    e,
                )
            with self._canceled_save_request_ids_lock:
                self._canceled_save_request_ids.append(req_id)
            return

        need_block_idx = self.parse_block_mask_to_save_indices(
            response, target_save_num
        )
        message = CoordinateMessage(
            time.time(),
            SendBlockStartEvent(
                request_id=req_id,
                write_session_id=write_session_id,
                locations=locations,
            ),
        )
        self._coordinator_client.send(CoordinateMsgSerializer.dumps(message))

        with self._waiting_to_save_requests_lock:
            save_req = SaveRequest(req_id, locations, need_block_idx, write_session_id)
            if block_tables is not None:
                # Snapshot at dispatch time, together with the mask it belongs
                # to: the pages the worker copies must be the pages whose
                # existence the manager was told about.
                save_req.all_block_ids = [list(b) for b in block_tables]
            self._waiting_to_save_requests.append(save_req)
        if getattr(self, "_stopping", False):
            self._finish_queued_sessions()

    def handle_canceled_save_req(self) -> None:
        with self._canceled_save_request_ids_lock:
            canceled = self._canceled_save_request_ids
            self._canceled_save_request_ids = []
        for req_id in canceled:
            # Cancellations come from http_executor threads; the request may
            # already have been finished and removed by the scheduler loop.
            ledger = self._tracked.get(req_id)
            if ledger is None:
                logger.warning("canceled save for unknown request %s, skip", req_id)
                continue
            ledger.sent_saving_count += 1
            if (
                ledger.need_report_after_saving_finished
                and ledger.scheduled_saving_count == ledger.sent_saving_count
            ):
                self._retire_request(req_id)

    def get_finished_count(self) -> int:
        # Only rank0 reports finished requests.
        return 1

    def parse_block_mask_to_save_indices(
        self, response: dict, target_save_num: int
    ) -> List[int]:
        block_mask = response.get("block_mask", {})
        if "offset" in block_mask:
            return list(range(block_mask["offset"], target_save_num))
        values = block_mask.get("bool_masks", {}).get("values", [])
        return [idx for idx, saved in enumerate(values) if not saved]

    # ------------------------------------------------------------------ #
    # Request finish
    # ------------------------------------------------------------------ #
    def request_finished_all_groups(
        self, request: "Request", block_ids: Tuple[List[int], ...]
    ) -> Tuple[bool, Optional[dict]]:
        return self._finish_request(request)

    def request_finished(
        self, request: "Request", block_ids: List[int]
    ) -> Tuple[bool, Optional[dict]]:
        return self._finish_request(request)

    def _finish_request(self, request: "Request") -> Tuple[bool, Optional[dict]]:
        req_id = request.request_id
        ledger = self._tracked.get(req_id)
        if ledger is None:
            logger.info("request_finished for untracked request: %s", req_id)
            self._location_query_manager.invalidate(req_id)
            return False, None

        # Hit accounting travels to the client through vLLM's
        # kv_transfer_params (EngineCoreOutput -> RequestOutput -> the
        # OpenAI response); consumers attribute TTFT and per-request hits
        # to local (vLLM prefix cache) vs remote (KVCM) sources with it.
        extra_info = {
            "local_matched_token_num": ledger.local_matched_token_num,
            "remote_matched_token_num": ledger.remote_matched_token_num,
        }

        if self._whole_page_mode and (
            ledger.receiving or not ledger.scheduled_saving_count
        ):
            # An aborted receiver is released by vLLM on the last TP receive
            # verdict. A send completion would release those same pages again.
            self._retire_request(req_id, notify_worker=False)
            return False, extra_info

        if ledger.scheduled_saving_count == ledger.sent_saving_count:
            self._retire_request(req_id)
            return True, extra_info

        # Saves still in flight; delay freeing the blocks until they land.
        ledger.need_report_after_saving_finished = True
        return True, extra_info
