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
that spent an external allocation, tracked as a fallback for engines that
cannot report multi-group failures). The worker side lives in connector_worker; both
speak the vllm_common vocabulary.
"""

import threading
import time
from dataclasses import dataclass, field
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

from kv_cache_manager.py_connector.common.logger import logger
from kv_cache_manager.py_connector.common.manager_client import (
    KvCacheManagerClient,
    WriteCleanupExpired,
)
from kv_cache_manager.py_connector.common.tp_coordinator import (
    WRITE_CLEANUP_SECONDS,
    EventDeliveryError,
    EventRejected,
    SendBlockStartEvent,
    TpCoordinatorClient,
)
from kv_cache_manager.py_connector.vllm.config import TairKvCacheConnectorExtraConfig
from kv_cache_manager.py_connector.vllm.location_query_manager import (
    LocationQueryManager,
    manager_block_keys,
)
from kv_cache_manager.py_connector.vllm.metadata import (
    FinishRequest,
    LoadRequest,
    SavePinCompletions,
    SaveRequest,
    TairKvCacheConnectorMetadata,
    deadline_reached,
    monotonic_clock_domain,
)
from kv_cache_manager.py_connector.vllm.vllm_common import (
    ATTN_ONLY_SPEC_GROUP,
    ALL_SPEC_GROUP,
    AttentionGroupMeta,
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
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager


@dataclass(frozen=True)
class StatePage:
    block_id: int
    detached: bool
    offered_epoch: int = 0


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
    load_pending: bool = False
    receive_owns_retirement: bool = False
    # Authoritative hand-offs by group and token boundary.
    state_pages: Dict[int, Dict[int, StatePage]] = field(default_factory=dict)


class ConnectorScheduler:
    """State and hooks for the scheduler-role connector instance."""

    _whole_page_mode = False
    _whole_page_specs: frozenset[str] = frozenset()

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
        self._clock_domain = monotonic_clock_domain()
        if (
            extra_config.write_timeout_seconds
            <= extra_config.write_transfer_reserve_seconds
        ):
            logger.warning(
                "write lease of %ss cannot cover the %.3fs transfer and finish reserve; skipping saves",
                extra_config.write_timeout_seconds,
                extra_config.write_transfer_reserve_seconds,
            )
        self._group_metas = group_metas
        self._whole_page_mode = any(
            isinstance(meta, PageGroupMeta) for meta in group_metas
        )
        self._whole_page_specs = frozenset(
            spec_name(rank, meta.group_idx, whole_page=True)
            for rank in range(tp_size)
            for meta in group_metas
            if isinstance(meta, PageGroupMeta)
        )
        self._num_groups = len(group_metas)
        self._state_group_idxs = [
            m.group_idx for m in group_metas if isinstance(m, StateGroupMeta)
        ]
        self._manager_block_size = manager_block_size
        self._hybrid_explicit_block_keys = (
            bool(self._state_group_idxs) and extra_config.hybrid_explicit_block_keys
        )
        self._vllm_block_size = vllm_block_size
        self._tp_size = tp_size
        self._manager_client = manager_client
        self._coordinator_client = coordinator_client

        self._epoch = 0
        self._closing = False
        self._metadata_lock = threading.Lock()
        self._drain_watcher_stop = threading.Event()
        self._workers_drained = threading.Event()
        self._drain_watcher: Optional[threading.Thread] = None
        # Keep the existing four-way concurrency for saves and give location
        # lookups their own executor so a slow write cannot queue ahead of them.
        self._http_executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="kvcm_save_http_"
        )
        # Rejected leases must not starve the next step's StartWriteCache.
        self._cancel_executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="kvcm_cancel_http_"
        )
        self._cancel_slots = threading.BoundedSemaphore(64)
        self._cancel_deadline: Optional[float] = None
        self._skipped_cancellations = 0
        self._location_query_executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="kvcm_location_http_"
        )
        self._location_query_manager = LocationQueryManager(
            manager_client,
            self._location_query_executor,
            extra_config.instance_id,
            extra_config.async_get_cache_location,
            extra_config.location_query_max_age_seconds,
            explicit_key_block_size=manager_block_size
            if self._hybrid_explicit_block_keys
            else 0,
        )

        self._tracked: Dict[str, RequestLedger] = {}
        self._waiting_to_load_requests: List[LoadRequest] = []
        self._waiting_to_save_requests_lock = threading.Lock()
        self._waiting_to_save_requests: List[SaveRequest] = []
        self._waiting_to_finish_requests: List[FinishRequest] = []
        self._canceled_save_request_ids_lock = threading.Lock()
        self._canceled_save_request_ids: List[Tuple[str, Optional[int]]] = []
        self._pending_write_cancellations: List[str] = []
        self._kv_cache_manager: Optional["KVCacheManager"] = None
        self._next_save_pin_id = 0
        self._pinned_saves: Dict[int, List[int]] = {}
        # External-match discipline; cleaned at retirement.
        self._load_failed: set = set()
        self._load_attempted: set = set()

    def shutdown(self) -> None:
        with self._metadata_lock, self._waiting_to_save_requests_lock:
            if self._closing:
                return
            self._closing = True
            self._cancel_deadline = time.monotonic() + WRITE_CLEANUP_SECONDS
            unsubmitted, self._waiting_to_save_requests = (
                self._waiting_to_save_requests,
                [],
            )
        try:
            for save_req in unsubmitted:
                self._discard_unsubmitted_save(save_req)
            self._location_query_manager.shutdown()
            self._location_query_executor.shutdown()
            self._http_executor.shutdown()
            self.handle_canceled_save_req()
            self._cancel_executor.shutdown()
            self._drain_watcher_stop.set()
            if self._drain_watcher is not None:
                self._drain_watcher.join()
            if self._workers_drained.is_set():
                for pin_id in list(self._pinned_saves):
                    self._release_save_pin(pin_id)
            for ledger in self._tracked.values():
                self._release_state_offers(ledger)
        finally:
            self._drain_watcher_stop.set()
            self._coordinator_client.close()

    def _watch_worker_drain(self) -> None:
        try:
            while not self._drain_watcher_stop.is_set():
                if self._coordinator_client.ranks_drained():
                    self._workers_drained.set()
                    return
                self._drain_watcher_stop.wait(timeout=0.25)
        except Exception:
            logger.exception("could not verify TP worker drain")

    def _ensure_drain_watcher(self) -> None:
        if self._drain_watcher is None:
            self._drain_watcher = threading.Thread(
                target=self._watch_worker_drain, daemon=True, name="kvcm_worker_drain"
            )
            self._drain_watcher.start()

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        if hasattr(kv_cache_manager, "touch_block_ids") and hasattr(
            kv_cache_manager, "free_block_ids"
        ):
            self._kv_cache_manager = kv_cache_manager

    def _release_save_pin(self, pin_id: Optional[int]) -> None:
        if pin_id is None:
            return
        blocks = self._pinned_saves.pop(pin_id, None)
        if blocks is not None:
            assert self._kv_cache_manager is not None
            self._kv_cache_manager.free_block_ids(reversed(blocks))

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

    @staticmethod
    def _live_block_ids(
        scheduler_output: "SchedulerOutput", req_id: str
    ) -> Optional[Sequence[Sequence[int]]]:
        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        if block_state is None:
            return None
        getter = getattr(block_state, "get_block_ids", None)
        # Older hand-off producers expose the snapshot as a mapping.
        return (
            getter(req_id) if getter is not None else block_state.block_ids.get(req_id)
        )

    def _release_state_offers(
        self, ledger: RequestLedger, through_boundary: Optional[int] = None
    ) -> None:
        if not ledger.state_pages:
            return
        assert self._kv_cache_manager is not None
        released = []
        for pages in ledger.state_pages.values():
            for boundary in list(pages):
                if through_boundary is None or boundary <= through_boundary:
                    released.append(pages.pop(boundary).block_id)
        if released:
            self._kv_cache_manager.free_block_ids(released)

    def _release_detached_offers(self, ledger: RequestLedger) -> None:
        assert self._kv_cache_manager is not None
        blocks = []
        for pages in ledger.state_pages.values():
            for boundary, page in list(pages.items()):
                if page.detached:
                    blocks.append(pages.pop(boundary).block_id)
        if blocks:
            self._kv_cache_manager.free_block_ids(blocks)

    def _prune_state_offers(
        self, ledger: RequestLedger, snapshot: Sequence[Sequence[int]]
    ) -> None:
        assert self._kv_cache_manager is not None
        released = []
        for gid, pages in ledger.state_pages.items():
            if not pages:
                continue
            live = set(snapshot[gid]) if not self._whole_page_mode else set()
            for boundary, page in list(pages.items()):
                if page.detached:
                    continue
                if self._whole_page_mode:
                    slot = boundary // self._manager_block_size - 1
                    present = (
                        slot < len(snapshot[gid])
                        and snapshot[gid][slot] == page.block_id
                    )
                else:
                    present = page.block_id in live
                if not present:
                    released.append(pages.pop(boundary).block_id)
        if released:
            self._kv_cache_manager.free_block_ids(released)

    def _record_state_offers(
        self, scheduler_output: "SchedulerOutput"
    ) -> Dict[str, Sequence[Sequence[int]]]:
        if not self._state_group_idxs or self._kv_cache_manager is None:
            return {}
        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        if block_state is None:
            return {}
        snapshots = {}
        for req_id, entries in block_state.boundary_state_offloads.items():
            ledger = self._tracked.get(req_id)
            if ledger is None or ledger.need_report_after_saving_finished:
                continue
            snapshot = self._live_block_ids(scheduler_output, req_id)
            if snapshot is None:
                continue
            snapshots[req_id] = snapshot
            self._prune_state_offers(ledger, snapshot)
            acquired = []
            replaced = []
            for gid, page, boundary in entries:
                if (
                    gid not in self._state_group_idxs
                    or page <= 0
                    or boundary <= ledger.has_saved_block_num * self._manager_block_size
                    or boundary % self._manager_block_size
                    or boundary % self._group_block_size(gid)
                ):
                    continue
                pages = ledger.state_pages.setdefault(gid, {})
                previous = pages.get(boundary)
                if previous is not None and previous.block_id == page:
                    continue
                # The engine retains same-step hand-offs, including detached
                # checkpoints. Pin before it can drop that reference.
                table = snapshot[gid]
                detached = page not in table
                if self._whole_page_mode:
                    slot = boundary // self._manager_block_size - 1
                    detached = slot >= len(table) or table[slot] != page
                if self._whole_page_mode and detached:
                    checkpoints = (
                        getattr(scheduler_output, "mamba_prefill_checkpoints", None)
                        or {}
                    )
                    checkpoint = checkpoints.get(gid, {}).get(req_id)
                    if (
                        checkpoint is None
                        or checkpoint[1] != page
                        or not 0
                        < checkpoint[0]
                        <= scheduler_output.num_scheduled_tokens.get(req_id, 0)
                        or boundary
                        != self._processed_tokens(ledger.vllm_request) + checkpoint[0]
                    ):
                        continue
                pages[boundary] = StatePage(page, detached, self._epoch)
                acquired.append(page)
                if previous is not None:
                    replaced.append(previous.block_id)
            if acquired:
                self._kv_cache_manager.touch_block_ids(acquired)
            if replaced:
                self._kv_cache_manager.free_block_ids(replaced)
        return snapshots

    def _state_complete_mask(
        self, ledger: RequestLedger, manager_block_idxes: Sequence[int]
    ) -> List[bool]:
        mbs = self._manager_block_size
        return [
            all(
                (mb + 1) * mbs in ledger.state_pages.get(gid, {})
                for gid in self._state_group_idxs
            )
            for mb in manager_block_idxes
        ]

    def _tables_with_state_pages(
        self, ledger: RequestLedger, snapshot: Sequence[Sequence[int]], mask: List[bool]
    ) -> List[List[int]]:
        tables = [list(group) for group in snapshot]
        mbs = self._manager_block_size
        for gid in self._state_group_idxs:
            gbs = self._group_block_size(gid)
            table = [0] * (len(mask) * mbs // gbs)
            pages = ledger.state_pages.get(gid, {})
            for mb, complete in enumerate(mask):
                if complete:
                    boundary = (mb + 1) * mbs
                    table[boundary // gbs - 1] = pages[boundary].block_id
            tables[gid] = table
        return tables

    def _pin_save_blocks(self, tables: List[List[int]], num_blocks: int) -> int:
        assert self._kv_cache_manager is not None
        tokens = num_blocks * self._manager_block_size
        blocks = list(
            dict.fromkeys(
                block
                for group in self._group_metas
                for block in tables[group.group_idx][
                    : (tokens + group.block_size - 1) // group.block_size
                ]
                if block
            )
        )
        self._kv_cache_manager.touch_block_ids(blocks)
        pin_id = self._next_save_pin_id
        self._next_save_pin_id += 1
        self._pinned_saves[pin_id] = blocks
        return pin_id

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
    @staticmethod
    def _processed_tokens(request: "Request") -> int:
        return request.num_computed_tokens - request.num_in_flight_tokens

    @staticmethod
    def _has_token_cache_key(request: "Request") -> bool:
        # Token IDs omit alternate model context such as adapters and embeds.
        return not (
            getattr(request, "mm_features", None)
            or getattr(request, "lora_request", None)
            or getattr(request, "cache_salt", None)
            or getattr(request, "prompt_embeds", None) is not None
        )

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
        * multi-group block table (hybrid or a skipped drafter group): allow
          one external attempt per request. Recent engines also report
          failures by request because group-local block IDs may alias.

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
            or not self._has_token_cache_key(request)
        ):
            return 0, False

        computed_blocks = num_computed_tokens // self._manager_block_size
        need_load_locations = self._location_query_manager.get_locations_for_query(
            request, computed_blocks
        )
        if need_load_locations is None:
            return None, False

        if (
            need_load_locations
            and self._extra_config.location_reclaim_window_seconds is not None
        ):
            deadline = self._load_deadline(
                self._location_query_manager.exposure_start(req_id)
            )
            if self._clock_domain is None or deadline_reached(
                deadline, self._extra_config.sdk_get_timeout_ms / 1000
            ):
                need_load_locations = []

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
        # Within that allowance the match may only end on a block carrying
        # the recurrent state: scan for the last one.
        keep = 0
        for i, location in enumerate(locations[:limit]):
            if self._whole_page_mode:
                available = {
                    spec.get("name")
                    for spec in location.get("location_specs", ())
                    if spec.get("uri")
                }
                if not self._whole_page_specs <= available:
                    break
            if self._location_covers_states(location):
                keep = i + 1
        if keep < len(locations):
            logger.info(
                "req:%s truncated external match from %d to %d blocks "
                "(full-hit cap / no recurrent state at the end)",
                req_id,
                len(locations),
                keep,
            )
        return locations[:keep]

    def _load_deadline(self, exposure_start: Optional[float]) -> Optional[float]:
        window = self._extra_config.location_reclaim_window_seconds
        if window is None:
            return None
        # A budgeted hit without the query timestamp cannot be used safely.
        return exposure_start + window if exposure_start is not None else float("-inf")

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
        self._release_state_offers(ledger)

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
        locations, computed_blocks, exposure_start = consumed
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
        total_remote_blocks = computed_blocks + len(locations)
        ledger.has_saved_block_num = total_remote_blocks
        self._waiting_to_load_requests.append(
            LoadRequest(
                req_id=req_id,
                manager_block_idxes=list(range(computed_blocks, total_remote_blocks)),
                need_load_locations=locations,
                all_block_ids=[list(b) for b in ledger.block_ids_per_group],
                deadline=self._load_deadline(exposure_start),
            )
        )

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        """Settle save pins and record request-level or block-level load failures."""
        for req_id in getattr(connector_output, "finished_recving", None) or ():
            ledger = self._tracked.get(req_id)
            if ledger is not None:
                ledger.load_pending = False
        worker_meta = getattr(connector_output, "kv_connector_worker_meta", None)
        if isinstance(worker_meta, SavePinCompletions):
            for pin_id in worker_meta.pin_ids:
                self._release_save_pin(pin_id)
        self._load_failed.update(
            set(getattr(connector_output, "failed_recving", None) or ())
            & self._tracked.keys()
        )
        invalid = getattr(connector_output, "invalid_block_ids", None)
        if not invalid:
            return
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
        with self._metadata_lock:
            if self._closing:
                raise RuntimeError("KV cache scheduler is shutting down")
            meta = TairKvCacheConnectorMetadata(self._epoch, self._clock_domain)
            self._epoch += 1

            for req_id in getattr(scheduler_output, "preempted_req_ids", None) or ():
                ledger = self._tracked.get(req_id)
                if ledger is not None:
                    self._release_state_offers(ledger)
            if not self._whole_page_mode:
                self._ingest_scheduled_reqs(scheduler_output)
            self._collect_load_instructions(meta)
            state_snapshots = self._record_state_offers(scheduler_output)
            self._dispatch_incremental_saves(scheduler_output, state_snapshots)
            if self._whole_page_mode:
                for req_id in state_snapshots:
                    self._release_detached_offers(self._tracked[req_id])
            self._collect_save_instructions(meta)
            self._collect_finish_instructions(meta)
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
                self._release_state_offers(ledger)
                ledger.block_ids_per_group = [list(b) for b in new_block_ids]
            else:
                for group_ids, new_ids in zip(
                    ledger.block_ids_per_group, new_block_ids
                ):
                    group_ids.extend(new_ids)

    def _clamp_save_window(self, ledger: RequestLedger, target_save_num: int) -> int:
        """Keep a hybrid save window open until it has a usable end state."""
        if not self._state_group_idxs or self._kv_cache_manager is None:
            return target_save_num
        mbs = self._manager_block_size
        pages = [ledger.state_pages.get(gid, {}) for gid in self._state_group_idxs]
        lower = ledger.has_saved_block_num * mbs
        upper = target_save_num * mbs
        boundary = max(
            (
                boundary
                for boundary in min(pages, key=len)
                if lower < boundary <= upper
                and all(boundary in group for group in pages)
            ),
            default=lower,
        )
        return boundary // mbs

    def _dispatch_incremental_saves(
        self,
        scheduler_output: "SchedulerOutput",
        state_snapshots: Dict[str, Sequence[Sequence[int]]],
    ) -> None:
        """Acquire write locations, with same-step hand-off for whole pages."""
        same_step_writes: List[Future[None]] = []
        for req_id, ledger in self._tracked.items():
            if ledger.load_pending or ledger.need_report_after_saving_finished:
                continue
            snapshot = state_snapshots.get(req_id)
            mbs = self._manager_block_size
            request = ledger.vllm_request
            token_count = len(request.all_token_ids)
            if self._whole_page_mode:
                if self._kv_cache_manager is None or not self._has_token_cache_key(
                    request
                ):
                    continue
                processed = self._processed_tokens(request)
                scheduled_end = processed + scheduler_output.num_scheduled_tokens.get(
                    req_id, 0
                )
                # This step's offers name states that will exist before the
                # worker stages the save, including states in the live table.
                safe_tokens = max(
                    processed,
                    max(
                        (
                            boundary
                            for pages in ledger.state_pages.values()
                            for boundary, page in pages.items()
                            if page.offered_epoch == self._epoch
                            and boundary <= scheduled_end
                        ),
                        default=0,
                    ),
                )
                token_count = min(token_count, safe_tokens)
            if (
                self._state_group_idxs or self._whole_page_mode
            ) and self._kv_cache_manager is not None:
                # The resolver walks the live page tables. Most decode steps
                # have no new saveable boundary, so keep that walk off their path.
                if (
                    self._clamp_save_window(ledger, token_count // mbs)
                    <= ledger.has_saved_block_num
                ):
                    continue
                if snapshot is None:
                    snapshot = self._live_block_ids(scheduler_output, req_id)
                    if snapshot is None:
                        continue
                    self._prune_state_offers(ledger, snapshot)
                allocated_tokens = min(
                    len(snapshot[group.group_idx]) * group.block_size
                    for group in self._group_metas
                    if isinstance(group, AttentionGroupMeta)
                )
            else:
                allocated_tokens = (
                    self._num_allocated_blocks(ledger) * self._vllm_block_size
                )
            # The token stream supplies cache keys. Allocation bounds the
            # other side under chunked prefill, where keys can be known early.
            target_save_num = self._clamp_save_window(
                ledger, min(token_count, allocated_tokens) // mbs
            )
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
                mask = self._state_complete_mask(ledger, range(target_save_num))
                tables = None
                pin_id = None
                if self._state_group_idxs or self._whole_page_mode:
                    if snapshot is None or self._kv_cache_manager is None:
                        # An engine without pin support can still publish attention.
                        # Never hand its unpinned recurrent pages to an async job.
                        mask = [False] * target_save_num
                    tables = self._tables_with_state_pages(
                        ledger, snapshot or ledger.block_ids_per_group, mask
                    )
                    if self._kv_cache_manager is not None:
                        pin_id = self._pin_save_blocks(tables, target_save_num)
                args = (
                    req_id,
                    request.all_token_ids[: target_save_num * mbs],
                    target_save_num,
                    mask,
                    tables,
                    pin_id,
                    self._epoch,
                )
                try:
                    write = self._http_executor.submit(
                        self.start_save_kvcache_async, *args
                    )
                    if self._whole_page_mode:
                        same_step_writes.append(write)
                except RuntimeError:
                    self._release_save_pin(pin_id)
                    raise
                ledger.scheduled_saving_count += 1
                if pin_id is not None:
                    # From now on the save job owns the exact source pages.
                    self._release_state_offers(ledger, target_save_num * mbs)
            ledger.has_saved_block_num = target_save_num

        # Keep admission on the bounded write executor. All requests can
        # acquire locations concurrently, but the producing step needs its
        # metadata before its sources can be staged.
        for write in same_step_writes:
            write.result()

    def _collect_load_instructions(self, meta: TairKvCacheConnectorMetadata) -> None:
        """Hand the worker the loads whose blocks were allocated.

        LoadRequests are built by update_state_after_alloc, at the moment
        both halves of their address (manager locations + physical slots)
        became known; this stage only moves them into the envelope."""
        for load_req in self._waiting_to_load_requests:
            ledger = self._tracked.get(load_req.req_id)
            if ledger is not None:
                ledger.load_pending = True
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
        candidates = []
        for save_req in new_save_reqs:
            ledger = self._tracked.get(save_req.req_id)
            if ledger is None:
                self._discard_unsubmitted_save(save_req)
                logger.warning(
                    "request %s is not tracked, skip saving", save_req.req_id
                )
                continue
            if save_req.deadline is not None and deadline_reached(
                save_req.deadline, self._extra_config.write_transfer_reserve_seconds
            ):
                logger.warning(
                    "req:%s write budget exhausted before handoff", save_req.req_id
                )
                self._record_canceled_save(
                    save_req.req_id, save_req.pin_id, save_req.write_session_id
                )
                continue
            # Snapshot before registration: no worker can access these pages yet.
            if not save_req.all_block_ids:
                save_req.all_block_ids = [list(b) for b in ledger.block_ids_per_group]
            candidates.append((save_req, ledger))

        accepted = self._register_saves([save_req for save_req, _ in candidates])
        for (save_req, ledger), handed_off in zip(candidates, accepted, strict=True):
            if handed_off:
                if save_req.pin_id is not None:
                    self._ensure_drain_watcher()
                meta.add_save_request(save_req)
            else:
                self._discard_unsubmitted_save(save_req)
            ledger.sent_saving_count += 1
            if (
                ledger.need_report_after_saving_finished
                and ledger.scheduled_saving_count == ledger.sent_saving_count
            ):
                self._retire_request(save_req.req_id)

        self.handle_canceled_save_req()

    def _register_saves(self, saves: List[SaveRequest]) -> List[bool]:
        if not saves:
            return []
        events = [
            SendBlockStartEvent(req.req_id, req.write_session_id, req.target_locations)
            for req in saves
        ]
        try:
            return self._coordinator_client.register_saves(events)
        except EventDeliveryError as exc:
            if exc.possibly_delivered:
                # This step never reaches workers. Only TP may settle a lease
                # in the batch, even when the acknowledgment did not arrive.
                for req in saves:
                    self._release_save_pin(req.pin_id)
                raise
            logger.warning("could not send TP registration for %d saves", len(saves))
        except (EventRejected, TypeError, ValueError):
            logger.warning(
                "TP registration failed for %d unsubmitted saves",
                len(saves),
                exc_info=True,
            )
        return [False] * len(saves)

    def _discard_unsubmitted_save(self, save_req: SaveRequest) -> None:
        self._release_save_pin(save_req.pin_id)
        self._queue_cancellation(save_req.write_session_id)

    def _collect_finish_instructions(self, meta: TairKvCacheConnectorMetadata) -> None:
        """Flush retirements queued since the last step. Runs last on purpose:
        save settlement above may retire a request within this very step."""
        for finish_req in self._waiting_to_finish_requests:
            meta.add_finish_request(finish_req)
        self._waiting_to_finish_requests = []

    def _retire_request(self, req_id: str, *, notify_worker: bool = True) -> None:
        """The request's save obligations are settled: tell the worker to drop
        its bookkeeping and stop tracking the request ourselves."""
        ledger = self._tracked.pop(req_id)
        if notify_worker:
            self._waiting_to_finish_requests.append(
                FinishRequest(req_id, ledger.receive_owns_retirement)
            )
        self._load_failed.discard(req_id)
        self._load_attempted.discard(req_id)
        self._location_query_manager.invalidate(req_id)

    def start_save_kvcache_async(
        self,
        req_id: str,
        token_ids: Sequence[int],
        target_save_num: int,
        state_complete_mask: List[bool],
        block_tables: Optional[List[List[int]]] = None,
        pin_id: Optional[int] = None,
        epoch: Optional[int] = None,
    ) -> None:
        """Ask the manager for write locations for a request's first
        ``target_save_num`` manager blocks.

        ``state_complete_mask[i]`` says whether manager block i has a
        materialized recurrent state. Blocks without one are announced under
        the attention-only spec group, so the manager allocates (and later
        advertises) only the specs that will really hold data -- absence is
        never encoded as a successful write.
        """
        request = {
            "trace_id": "%s_%d" % (req_id, self._epoch if epoch is None else epoch),
            "instance_id": self._extra_config.instance_id,
            "write_timeout_seconds": self._extra_config.write_timeout_seconds,
        }
        if self._state_group_idxs:
            assert len(state_complete_mask) == target_save_num, (
                f"state mask {len(state_complete_mask)} != {target_save_num} blocks"
            )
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
        write_session_id = None
        queued_for_handoff = False
        try:
            if self._closing or (
                self._extra_config.write_timeout_seconds
                <= self._extra_config.write_transfer_reserve_seconds
            ):
                return
            if self._hybrid_explicit_block_keys:
                keys = manager_block_keys(token_ids, self._manager_block_size)
                if not keys or len(keys) != target_save_num:
                    raise ValueError(
                        "hybrid write key count disagrees with the save window"
                    )
                request["block_keys"] = keys
            else:
                request["block_keys"] = []
                request["token_ids"] = (
                    token_ids if isinstance(token_ids, list) else list(token_ids)
                )
            deadline = time.monotonic() + self._extra_config.write_timeout_seconds
            response = self._manager_client.start_write_cache(request)
            write_session_id = response["write_session_id"]
            locations = response["locations"]
            if not isinstance(write_session_id, str) or not write_session_id:
                raise ValueError("invalid write session ID")
            if not isinstance(locations, list) or any(
                not isinstance(location, dict) for location in locations
            ):
                raise ValueError("invalid write locations")
            if not locations:
                return
            if deadline_reached(
                deadline, self._extra_config.write_transfer_reserve_seconds
            ):
                logger.warning("req:%s write budget exhausted during admission", req_id)
                return
            need_block_idx = self.parse_block_mask_to_save_indices(
                response, target_save_num
            )
            if len(need_block_idx) != len(locations) or any(
                index < 0 or index >= target_save_num for index in need_block_idx
            ):
                raise ValueError("write locations and block mask disagree")
            logger.debug(
                "req:%s save session %s: block_mask=%s locations=%d",
                req_id,
                write_session_id[:8],
                response.get("block_mask"),
                len(locations),
            )
            save_req = SaveRequest(
                req_id,
                locations,
                need_block_idx,
                write_session_id,
                block_tables or [],
                pin_id,
                deadline,
            )
            with self._waiting_to_save_requests_lock:
                if not self._closing:
                    self._waiting_to_save_requests.append(save_req)
                    queued_for_handoff = True
        except Exception as exc:
            logger.warning(
                "req:%s start_write_cache failed, skip saving: %s", req_id, exc
            )
        finally:
            if not queued_for_handoff:
                self._record_canceled_save(req_id, pin_id, write_session_id)

    def _record_canceled_save(
        self, req_id: str, pin_id: Optional[int], write_session_id: Optional[str]
    ) -> None:
        with self._canceled_save_request_ids_lock:
            self._canceled_save_request_ids.append((req_id, pin_id))
            if isinstance(write_session_id, str) and write_session_id:
                self._pending_write_cancellations.append(write_session_id)

    def _queue_cancellation(self, session: str) -> None:
        if not self._cancel_slots.acquire(blocking=False):
            self._skip_cancellation()
            return
        self._cancel_executor.submit(self._cancel_write_session, session)

    def _skip_cancellation(self) -> None:
        with self._canceled_save_request_ids_lock:
            self._skipped_cancellations += 1
            count = self._skipped_cancellations
        if count & (count - 1) == 0:
            logger.warning("left %d unsubmitted writes to Manager expiry", count)

    def _write_cleanup_deadline(self) -> Optional[float]:
        return self._cancel_deadline

    def _cancel_write_session(self, write_session_id: str) -> None:
        try:
            if deadline_reached(self._cancel_deadline):
                self._skip_cancellation()
                return
            self._manager_client.finish_write_cache(
                {
                    "trace_id": "finish_%s" % write_session_id[:8],
                    "instance_id": self._extra_config.instance_id,
                    "write_session_id": write_session_id,
                    "success_blocks": {"bool_masks": {"offset": 0}},
                },
                cleanup_deadline=self._write_cleanup_deadline,
            )
        except WriteCleanupExpired:
            self._skip_cancellation()
        except Exception:
            logger.exception(
                "finish_write_cache failed for session %s", write_session_id
            )
        finally:
            self._cancel_slots.release()

    def handle_canceled_save_req(self) -> None:
        with self._canceled_save_request_ids_lock:
            canceled = self._canceled_save_request_ids
            self._canceled_save_request_ids = []
            write_cancellations = self._pending_write_cancellations
            self._pending_write_cancellations = []
        for req_id, pin_id in canceled:
            self._release_save_pin(pin_id)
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

        # Submit HTTP cleanup after this step's admissions have returned.
        # An expired lease must not hold up the handoff of its peers.
        for write_session_id in write_cancellations:
            self._queue_cancellation(write_session_id)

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

        ledger.receive_owns_retirement = ledger.load_pending
        self._release_state_offers(ledger)
        if (
            self._whole_page_mode
            and not ledger.load_pending
            and ledger.scheduled_saving_count == 0
        ):
            self._retire_request(req_id, notify_worker=False)
            return False, extra_info
        if ledger.scheduled_saving_count == ledger.sent_saving_count:
            self._retire_request(req_id)
            return True, extra_info

        # Saves still in flight; delay freeing the blocks until they land.
        ledger.need_report_after_saving_finished = True
        return True, extra_info
