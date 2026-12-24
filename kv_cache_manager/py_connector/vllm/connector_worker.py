"""Worker side of the connector: translation and data-plane transfer.

Owns the transfer client and the paged-cache views (TransferGroups). Every
instruction arriving through the metadata is self-contained (LoadRequest /
SaveRequest carry their own block tables), so the worker keeps no mirrored
request state -- tp0's per-request save-session ledger is the only
request-level bookkeeping. Per-step metadata is passed in explicitly by the
shell.
"""

import copy
import json
import threading
import time
import typing
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# kvcm_py_client is the compiled pybind11 client; it ships no type stubs.
from kv_cache_manager.client.pybind import kvcm_py_client  # ty: ignore[unresolved-import]

import torch
from vllm.distributed import get_tensor_model_parallel_rank

from kv_cache_manager.py_connector.common.logger import logger
from kv_cache_manager.py_connector.common.manager_client import KvCacheManagerClient
from kv_cache_manager.py_connector.common.tp_coordinator import (
    SaveContext,
    TpCoordinatorClient,
    TpCoordinatorServer,
)
from kv_cache_manager.py_connector.vllm.config import TairKvCacheConnectorExtraConfig
from kv_cache_manager.py_connector.vllm.metadata import TairKvCacheConnectorMetadata
from kv_cache_manager.py_connector.vllm.save_session import (
    SaveDisposition,
    SaveSessionBook,
    finish_save_session,
    finish_write_cache_payload,
    flush_mask,
)
from kv_cache_manager.py_connector.vllm.transfer_backend import (
    MultiResult,
    TransferBackend,
    client_span,
    configure_host_spans,
    get_device_module,
    make_transfer_backend,
)
from kv_cache_manager.py_connector.vllm.transfer_types import (
    AttentionTransferGroup,
    KVCacheInfo,
    PageTransferGroup,
    StateTransferGroup,
    TransferChunk,
    TransferGroup,
    TransferPlan,
)
from kv_cache_manager.py_connector.vllm.vllm_common import (
    AttentionGroupMeta,
    GroupMeta,
    PageGroupMeta,
    StateGroupMeta,
    attention_page_view,
    attn_kv_views,
    spec_name,
    state_kv_view,
)

if typing.TYPE_CHECKING:
    from vllm.forward_context import ForwardContext

    # vllm.attention no longer exists in vLLM >= 0.26; kept for the older
    # eras this connector supports.
    from vllm.attention import AttentionMetadata  # ty: ignore[unresolved-import]


# Kept for callers of the original private helper; new deferred factories use
# transfer_backend.client_span directly.
_client_span = client_span


def _multi_group_invalid_block_recovery() -> bool:
    """Whether the engine can act on a failed load whose block table has >1 group.

    vLLM 0.29's own recovery unpacks ``(req_block_ids,) = ...get_block_ids(...)``,
    so upstream can only be told about a single-group table; telling it about a
    hybrid one raises there instead of recovering. An engine that backports
    vLLM #50388 marks its patched ``Scheduler``; with that mark the recovery
    resets the request's computed tokens to 0 for any group's block id, so
    reporting is both safe and necessary -- the alternative is decoding from
    whatever bytes a partial load left in the paged cache.
    """
    try:
        from vllm.v1.core.sched.scheduler import Scheduler
    except Exception:  # noqa: BLE001 - a probe must not decide a load's fate
        return False
    return bool(getattr(Scheduler, "_multi_group_kv_load_failure_recovery", False))


class ConnectorWorker:
    """State and hooks for the worker-role connector instance (one per worker
    rank; see worker_rank)."""

    _whole_page_mode = False

    def __init__(
        self,
        extra_config: TairKvCacheConnectorExtraConfig,
        group_metas: List[GroupMeta],
        manager_block_size: int,
        tp_size: int,
        host_ip: str,
        manager_client: KvCacheManagerClient,
        coordinator_client: TpCoordinatorClient,
        register_response: Dict[str, Any],
    ) -> None:
        self._extra_config = extra_config
        self._group_metas = group_metas
        self._whole_page_mode = any(
            isinstance(meta, PageGroupMeta) for meta in group_metas
        )
        self.failed_recving: set[str] = set()
        self._num_groups = len(group_metas)
        self._manager_block_size = manager_block_size
        self._tp_size = tp_size
        self._manager_client = manager_client
        self._coordinator_client = coordinator_client

        # Per-request in-flight save sessions (write_session granularity).
        # tp0 only; this is the worker's whole request-level state -- there is
        # no mirrored request table (every instruction is self-contained).
        self._pending_saves: dict = {}
        self._finish_pending: set = set()
        # vLLM may expose save instructions only to an idle get_finished step.
        # These markers make wait_for_save/get_finished execute them once.
        self._ran_saves = False
        self._settled_meta: Optional[TairKvCacheConnectorMetadata] = None

        self._tp_rank = self.worker_rank()
        # torch device module (torch.cuda / torch.musa / ...), set in
        # register_kv_caches; Any because the module surface is dynamic.
        self._device_mod: Any = None
        # Built in register_kv_caches, once the KV tensors exist.
        self._backend: Optional[TransferBackend] = None
        port = extra_config.coordinator_base_port
        if self._tp_rank == 0:
            self._coordinator_server = TpCoordinatorServer(
                host_ip, port, self.world_size(), self.on_save_finished
            )

        self._self_spec_names = {
            meta.group_idx: spec_name(
                self._tp_rank, meta.group_idx, whole_page=self._whole_page_mode
            )
            for meta in self._group_metas
        }
        max_group_bytes = max(m.per_block_bytes for m in self._group_metas)
        self._iov_size = max_group_bytes * extra_config.hf3fs_concurrent_io_block_count

        self._storage_configs = register_response["storage_configs"]
        sdk_backend_configs = self.parse_hf3fs_configs(self._storage_configs)
        transfer_client_json = {
            "instance_group": extra_config.instance_group,
            "instance_id": extra_config.instance_id,
            "block_size": self._manager_block_size,
            "sdk_config": {
                "thread_num": extra_config.sdk_thread_num,
                "queue_size": extra_config.sdk_queue_size,
                "sdk_backend_configs": sdk_backend_configs,
                "timeout_config": {
                    "get_timeout_ms": extra_config.sdk_get_timeout_ms,
                    "put_timeout_ms": extra_config.sdk_put_timeout_ms,
                },
            },
            "location_spec_infos": {
                self._self_spec_names[meta.group_idx]: meta.per_block_bytes
                for meta in self._group_metas
            },
        }
        self._self_location_spec_name = self._self_spec_names[
            self._group_metas[0].group_idx
        ]
        self._transfer_client_config = json.dumps(transfer_client_json)
        # The client is created in register_kv_caches: the backend is built
        # first so it can state its host segments, and Create is the only place
        # they can be handed over.
        self._transfer_client = None
        logger.warning(
            "TairKvCacheConnector worker inited, rank: %d/%d, host: %s:%d, groups: %d",
            self._tp_rank,
            self.world_size(),
            host_ip,
            port,
            self._num_groups,
        )

    # ------------------------------------------------------------------ #
    # Rank space (overridable)
    # ------------------------------------------------------------------ #
    def worker_rank(self) -> int:
        """This worker's rank in the connector's world.

        Default: the tensor-parallel rank, i.e. one worker per TP rank. The
        rank keys the location spec names and the coordinator's per-rank
        verdicts. Called from ``__init__``, so an override may only read what
        is already assigned there (``extra_config`` / ``group_metas``).

        Overriding it is not sufficient on its own: the spec names registered
        with the manager and the scheduler's coverage check still count in TP
        ranks, so a deployment that shards KV on another axis must also
        register names for its own rank space. See also
        ``allow_pipeline_parallel``."""
        return get_tensor_model_parallel_rank()

    def world_size(self) -> int:
        """Number of workers whose verdicts one save/load is ANDed over.

        Same override contract as ``worker_rank``: the coordinator's world
        follows it, everything TP-shaped in the scheduler does not."""
        return self._tp_size

    def shutdown(self) -> None:
        """Finish rank-0's open leases, then release the data plane.

        The coordinator thread and transfer client are process-scoped and are
        not torn down here. Backends without a SaveSessionBook keep the legacy
        shutdown path; backends with one must close it before stopping their IO.
        """
        self._finish_open_save_sessions()
        if self._backend is not None:
            self._backend.shutdown()

    def _finish_open_save_sessions(self) -> None:
        """Flush sessions no coordinator fold will finish before teardown."""
        backend = self._backend
        if self._tp_rank != 0 or not isinstance(backend, SaveSessionBook):
            return
        budget_s = self._extra_config.sdk_put_timeout_ms / 1000.0 / 10
        deadline = time.monotonic() + budget_s
        while backend.open_save_sessions() and time.monotonic() < deadline:
            time.sleep(0.02)
        sessions = backend.take_open_save_sessions()
        self._pending_saves.clear()
        if not sessions:
            return
        try:
            for session in sessions:
                vetoed, verdicts = backend.save_session_flush_state(session)
                mask = (
                    [False] * session.num_blocks
                    if vetoed
                    else flush_mask(verdicts, world=self.world_size())
                )
                finish_save_session(
                    manager_client=self._manager_client,
                    instance_id=self._extra_config.instance_id,
                    write_session_id=session.write_session_id,
                    mask=mask,
                    reason=(
                        f"the engine stopped; request {session.req_id}, vetoed={vetoed}"
                    ),
                )
        finally:
            backend.complete_save_session_flush(sessions)

    # ------------------------------------------------------------------ #
    # Storage config plumbing
    # ------------------------------------------------------------------ #
    def parse_hf3fs_configs(self, storage_configs: str) -> List[Dict[str, Any]]:
        hf3fs_configs: List[Dict[str, Any]] = []
        storage_configs_json = json.loads(storage_configs)
        for storage_config in storage_configs_json:
            if storage_config["type"] == "vcns_hf3fs":
                storage_config["type"] = "hf3fs"
            if storage_config["type"] == "hf3fs" and storage_config["is_available"]:
                hf3fs_configs.append(
                    {
                        "type": storage_config["type"],
                        "mountpoint": storage_config["storage_spec"]["mountpoint"],
                        "root_dir": storage_config["storage_spec"]["root_dir"],
                        "read_iov_block_size": self._extra_config.read_iov_block_size,
                        "read_iov_size": self._iov_size,
                        "write_iov_block_size": self._extra_config.write_iov_block_size,
                        "write_iov_size": self._iov_size,
                    }
                )
        self._storage_configs = json.dumps(storage_configs_json)
        return hf3fs_configs

    # ------------------------------------------------------------------ #
    # KV cache registration
    # ------------------------------------------------------------------ #
    def register_kv_caches(self, kv_caches: Dict[str, Any]) -> None:
        self._kv_caches = kv_caches
        first_attn = next(
            kv_caches[name]
            for meta in self._group_metas
            if isinstance(meta, AttentionGroupMeta)
            for name in meta.layer_names
        )
        self._dtype = first_attn.dtype
        self._device = first_attn.device
        self._device_mod = get_device_module(self._device)

        groups: List[TransferGroup] = []
        for meta in self._group_metas:
            if isinstance(meta, PageGroupMeta):
                groups.append(self._build_page_group(meta, kv_caches))
            elif isinstance(meta, AttentionGroupMeta):
                groups.append(self._build_attention_group(meta, kv_caches))
            else:
                # parse_groups only produces attention/state GroupMetas;
                # ty cannot infer that the complement is StateGroupMeta.
                groups.append(
                    self._build_state_group(meta, kv_caches)  # ty: ignore[invalid-argument-type]
                )

        self._kvcache_info = KVCacheInfo(
            tp_rank=self._tp_rank,
            world_size=self.world_size(),
            groups=groups,
            device=self._device,
            dtype=self._dtype,
        )
        # Backend first: it owns the host buffers, and the client must be told
        # about them at Create time (one registration call, before any byte
        # moves). The GPU backend states none, which keeps its path unchanged.
        self._backend = make_transfer_backend(
            extra_config=self._extra_config,
            kvcache_info=self._kvcache_info,
            manager_block_size=self._manager_block_size,
            transfer_client=None,
            coordinator_client=self._coordinator_client,
            device=self._device,
        )
        self._backend.attach_transfer_client(self._create_transfer_client())

        logger.warning(
            "register_kv_caches done: %s",
            [
                (g.spec_name, type(g).__name__, g.layer_num, g.per_block_bytes)
                for g in groups
            ],
        )

    def _create_transfer_client(self) -> Any:
        """Create the KVCM client, carrying the backend's host segments.

        A client that knows ``regist_spans`` takes the whole set; an older one
        takes none, and the backend falls back to per-task I/O buffers. The
        probe is on the binding, not on a version string."""
        spans = self._backend.host_spans()
        init_params = kvcm_py_client.InitParams()
        init_params.role_type = kvcm_py_client.RoleType.WORKER
        init_params.self_location_spec_name = self._self_location_spec_name
        init_params.storage_configs = f"{self._storage_configs}"
        configure_host_spans(kvcm_py_client, init_params, spans)
        logger.info("transfer_client_config: %s", self._transfer_client_config)
        client = kvcm_py_client.TransferClient.Create(
            self._transfer_client_config, init_params
        )
        assert client is not None, "kvcm_py_client.TransferClient.Create failed"
        return client

    def _build_page_group(
        self, meta: PageGroupMeta, kv_caches: Dict[str, Any]
    ) -> PageTransferGroup:
        kernel_sizes = getattr(kv_caches, "kernel_block_sizes", None)
        if kernel_sizes is not None and kernel_sizes[meta.group_idx] != meta.block_size:
            raise NotImplementedError(
                f"group {meta.group_idx}: split kernel pages are unsupported"
            )
        views = [
            attention_page_view(kv_caches[name], size)
            for name, size in zip(meta.layer_names, meta.layer_page_bytes, strict=True)
        ]
        return PageTransferGroup(
            group_idx=meta.group_idx,
            spec_name=self._self_spec_names[meta.group_idx],
            layer_names=meta.layer_names,
            block_size=meta.block_size,
            per_block_bytes=meta.per_block_bytes,
            layer_num=len(views),
            block_view_tensors=views,
        )

    def _build_attention_group(
        self, meta: AttentionGroupMeta, kv_caches: Dict[str, Any]
    ) -> AttentionTransferGroup:
        spec = self._self_spec_names[meta.group_idx]
        tensors = [kv_caches[name] for name in meta.layer_names]
        ref = tensors[0]
        for t in tensors:
            assert t.shape == ref.shape and t.stride() == ref.stride(), (
                "attention layers in one group must share shape/stride"
            )
        # Normalize the layout into per-pointer token-major views of shape
        # (num_blocks, kernel_block_size, heads, content_dim); everything
        # below is layout-independent. Split-K/V layouts (vllm <= 0.25.x)
        # yield two views (= two transfer pointers) per layer, the packed
        # layout (vllm >= 0.26.0) yields one.
        ref_views, kv_layout = attn_kv_views(ref)
        view = ref_views[0]
        kernel_block_size = view.shape[1]
        assert meta.block_size % kernel_block_size == 0, (
            f"group block size {meta.block_size} not a multiple of kernel "
            f"block size {kernel_block_size}"
        )
        per_token_dim = view.shape[2] * view.shape[3]  # heads * content_dim
        # The gather/scatter kernel needs token-major memory inside a page:
        # logical dims (blk, tok, head, dim) contiguous within a block. This
        # is vLLM's NHD order; HND would interleave heads across tokens.
        for v in ref_views:
            assert v.stride()[1:] == (per_token_dim, v.shape[3], 1), (
                f"kv cache page not token-major: shape={tuple(v.shape)} "
                f"stride={v.stride()}; set VLLM_KV_CACHE_LAYOUT=NHD"
            )
        # Non-flat block layouts (page_size_padded gaps, or split K/V
        # interleaved per block as in the 5-D N-first layout) go through the
        # kernel's strided path. Stride 0 = fast flat indexing.
        flat = view.stride(0) == kernel_block_size * per_token_dim
        block_stride = 0 if flat else view.stride(0)
        # Pointer array ordered [K0, V0, K1, V1, ...] for split layouts and
        # [L0, L1, ...] for the packed layout; each view's data_ptr() is its
        # own storage base, so the kernel never adds a K->V offset.
        ptrs = [v.data_ptr() for t in tensors for v in attn_kv_views(t)[0]]
        ptr_tensor = torch.tensor(ptrs, dtype=torch.int64, device="cpu").to(
            self._device
        )
        return AttentionTransferGroup(
            group_idx=meta.group_idx,
            spec_name=spec,
            layer_names=meta.layer_names,
            block_size=meta.block_size,
            per_block_bytes=meta.per_block_bytes,
            layer_num=len(meta.layer_names),
            kv_layout=kv_layout,
            kvcache_ptr_tensor_gpu=ptr_tensor,
            num_kv_ptrs=len(ptrs),
            per_token_dim=per_token_dim,
            kernel_block_size=kernel_block_size,
            block_stride=block_stride,
        )

    def _build_state_group(
        self, meta: StateGroupMeta, kv_caches: Dict[str, Any]
    ) -> StateTransferGroup:
        spec = self._self_spec_names[meta.group_idx]
        block_views = []
        for name in meta.layer_names:
            try:
                block_views.append(state_kv_view(kv_caches[name], meta.page_size_bytes))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"state layer {name!r}: {exc}") from exc
        return StateTransferGroup(
            group_idx=meta.group_idx,
            spec_name=spec,
            layer_names=meta.layer_names,
            block_size=meta.block_size,
            per_block_bytes=meta.per_block_bytes,
            layer_num=len(meta.layer_names),
            block_view_tensors=block_views,
            page_size_bytes=meta.page_size_bytes,
        )

    # ------------------------------------------------------------------ #
    # Block index translation
    # ------------------------------------------------------------------ #
    def _attn_token_indices(
        self,
        group: AttentionTransferGroup,
        manager_block_idxes: Sequence[int],
        block_table: List[int],
    ) -> List[List[int]]:
        """Map manager blocks to flat token slots of one attention group.

        Three-tier hierarchy:
          manager block (KVCM unit) -> global token idx
          -> group block (block_table unit, group.block_size tokens)
          -> kernel physical block (tensor unit; ratio physical per group block).
        """
        mbs = self._manager_block_size
        gbs = group.block_size
        kbs = group.kernel_block_size
        ratio = gbs // kbs
        out = []
        for mb in manager_block_idxes:
            idxs = []
            base = mb * mbs
            for i in range(mbs):
                tok = base + i
                logical = tok // gbs
                assert logical < len(block_table), (
                    f"group block {logical} out of range (len={len(block_table)})"
                )
                off = tok % gbs
                phys = block_table[logical] * ratio + off // kbs
                idxs.append(phys * kbs + off % kbs)
            out.append(idxs)
        return out

    def _state_block_ids(
        self,
        group: StateTransferGroup,
        manager_block_idxes: Sequence[int],
        block_table: List[int],
    ) -> List[int]:
        """Map manager blocks to block ids of a state (mamba) group.

        State is stored once per group block and covers the whole prefix up to
        that block, so the manager block's last token selects the block.

        KNOWN LIMITATION (mamba_cache_mode="none"): without prefix caching
        vLLM keeps only one resident state block per request, so every manager
        block resolves to that same block id here. Saves then publish the
        *current* state bytes under every manager block's key (mislabeled as
        earlier prefixes) and loads overwrite one block repeatedly (last write
        wins). Hybrid serving is only supported with prefix caching enabled
        (mamba_cache_mode="align"), where the table is position-indexed."""
        mbs = self._manager_block_size
        gbs = group.block_size
        out = []
        for mb in manager_block_idxes:
            # The group block whose *last token* is the boundary the manager
            # block ends at: the engine hands off `blocks[idx]` for
            # `boundary=(idx+1)*block_size` (MambaManager.cache_blocks), and its
            # slot invariant is "slot p holds the state after exactly
            # (p+1)*block_size tokens". The quotient would select the block that
            # *starts* at the boundary -- one state ahead of the KV a reader gets.
            # A position before or past the table means the engine never
            # materialized that boundary, which is the null block id (0) the
            # transfer task already understands as "no state here".
            logical = ((mb + 1) * mbs) // gbs - 1
            out.append(block_table[logical] if 0 <= logical < len(block_table) else 0)
        return out

    # ------------------------------------------------------------------ #
    # Load / save
    # ------------------------------------------------------------------ #
    def _iter_backend_tasks(
        self, plans: List[TransferPlan], per_task: int
    ) -> Iterator[TransferChunk]:
        """Slice plans into canonical backend tasks, preserving manager ids.

        This is the worker's submission path. ``_iter_task_chunks`` below keeps
        the older four-element shape for external planners that built on it;
        keeping the compatibility view here avoids making them append a second
        copy of the manager ids when the canonical path gained them.
        """
        for plan in plans:
            n = len(plan.uris)
            declared_ids = getattr(plan, "manager_block_ids", ())
            manager_ids = declared_ids if len(declared_ids) == n else None
            for i in range(0, n, per_task):
                end = min(n, i + per_task)
                yield (
                    plan.group,
                    plan.uris[i:end],
                    plan.token_indices[i:end]
                    if plan.token_indices is not None
                    else None,
                    plan.block_ids[i:end] if plan.block_ids is not None else None,
                    manager_ids[i:end] if manager_ids is not None else None,
                )

    def _iter_task_chunks(
        self, plans: List[TransferPlan], per_task: int
    ) -> Iterator[
        Tuple[
            TransferGroup,
            List[Optional[str]],
            Optional[List[List[int]]],
            Optional[List[int]],
        ]
    ]:
        """Compatibility view of a chunk without its manager-block ids.

        New backends are submitted through ``_iter_backend_tasks``. Existing
        subclasses may still consume this four-tuple and append their own
        addressing field; their task signature keeps working during migration.
        """
        for (
            group,
            uris,
            token_indices,
            block_ids,
            _,
        ) in ConnectorWorker._iter_backend_tasks(self, plans, per_task):
            yield group, uris, token_indices, block_ids

    def _plan_group_transfers(
        self,
        locations: List[Dict[str, Any]],
        manager_block_idxes: Sequence[int],
        block_ids_per_group: List[List[int]],
        *,
        require_state_tip: bool = False,
    ) -> Optional[List[TransferPlan]]:
        """Build the per-group TransferPlans for a set of manager blocks.

        ``uris`` is positionally aligned with ``manager_block_idxes`` and may
        contain ``None`` where a block carries no data for that group's spec
        (hybrid per-block spec coverage, see ``build_spec_groups``). Deciding
        what a hole means is the transfer task's job: for attention groups a
        hole is a failure, for state groups it must agree with the block
        table (a null state block). Returns None only if the manager returned
        the wrong number of locations altogether.
        """
        num_blocks = len(manager_block_idxes)
        if len(locations) != num_blocks:
            logger.warning(
                "%d locations for %d blocks, skip transfer", len(locations), num_blocks
            )
            return None
        # One pass over the locations: per block, map spec name -> uri. The
        # per-group extraction below then reads by name instead of rescanning
        # every location's spec list for every group.
        per_block_uri_maps = [
            {s.get("name"): s.get("uri") for s in location.get("location_specs", [])}
            for location in locations
        ]
        if self._whole_page_mode and any(
            group.group_idx >= len(block_ids_per_group)
            for group in self._kvcache_info.groups
        ):
            logger.warning("missing block table for a full-prefix cache group")
            return None
        self._check_block_table_covers(block_ids_per_group)
        plans = []
        for group in self._kvcache_info.groups:
            uris = [m.get(group.spec_name) for m in per_block_uri_maps]
            # block_ids_per_group is indexed by the vLLM group index.
            block_table = block_ids_per_group[group.group_idx]
            if isinstance(group, AttentionTransferGroup):
                plans.append(
                    TransferPlan(
                        group=group,
                        uris=uris,
                        token_indices=self._attn_token_indices(
                            group, manager_block_idxes, block_table
                        ),
                        manager_block_ids=tuple(manager_block_idxes),
                    )
                )
            elif isinstance(group, StateTransferGroup):
                pages = self._state_block_ids(group, manager_block_idxes, block_table)
                if require_state_tip and (not pages or pages[-1] <= 0):
                    logger.warning(
                        "group %s: missing recurrent destination", group.spec_name
                    )
                    return None
                plans.append(
                    TransferPlan(
                        group=group,
                        uris=uris,
                        block_ids=pages,
                        manager_block_ids=tuple(manager_block_idxes),
                    )
                )
            else:
                if any(not 0 <= idx < len(block_table) for idx in manager_block_idxes):
                    logger.warning(
                        "group %s: incomplete full-prefix block table", group.spec_name
                    )
                    return None
                page_ids = [block_table[idx] for idx in manager_block_idxes]
                if any(page_id <= 0 for page_id in page_ids) or not all(uris):
                    logger.warning(
                        "group %s: missing full-prefix page or location",
                        group.spec_name,
                    )
                    return None
                plans.append(
                    TransferPlan(
                        group=group,
                        uris=uris,
                        block_ids=page_ids,
                        manager_block_ids=tuple(manager_block_idxes),
                    )
                )
        return plans

    def _check_block_table_covers(self, block_ids_per_group: List[List[int]]) -> None:
        """``block_ids_per_group`` is indexed by the raw vLLM group index --
        a guarantee vLLM provides today
        (https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/v1/core/sched/output.py,
        CachedRequestData.new_block_ids: one entry per kv cache group) but
        that we must not silently rely on. Fail loudly when the table cannot
        address every transferred group."""
        if not block_ids_per_group:
            return
        need = max(m.group_idx for m in self._group_metas)
        assert len(block_ids_per_group) > need, (
            f"block table has {len(block_ids_per_group)} groups but the "
            f"connector transfers vLLM group {need}; the group-index "
            f"alignment between vLLM and this connector is broken"
        )

    def start_load_kv(
        self,
        forward_context: "ForwardContext",
        meta: TairKvCacheConnectorMetadata,
        **kwargs: Any,
    ) -> None:
        for load_req in meta.to_load_requests:
            assert self._backend is not None, (
                "start_load_kv before register_kv_caches: the data plane only "
                "exists once the KV tensors are known"
            )
            num_blocks = len(load_req.manager_block_idxes)
            # No locations is a real rank-level abstention, not an instruction
            # to stay silent: the coordinator still needs this rank's verdict
            # for the exact request generation. A non-empty location list with
            # the wrong cardinality remains a whole-load failure in the planner.
            whole_pages = self._whole_page_mode
            load_options = {"require_state_tip": True} if whole_pages else {}
            plans = (
                self._plan_group_transfers(
                    load_req.need_load_locations,
                    load_req.manager_block_idxes,
                    load_req.all_block_ids,
                    **load_options,
                )
                if whole_pages or load_req.need_load_locations
                else []
            )

            # Legacy vLLM expects physical IDs against a single block table.
            # Whole-page engines recover at request granularity after TP drain.
            report_ids = []
            report_failures = (
                not whole_pages
                and (plans is None or bool(plans))
                and (
                    len(load_req.all_block_ids) == 1
                    or _multi_group_invalid_block_recovery()
                )
            )
            if report_failures:
                only = next(
                    (
                        meta
                        for meta in self._group_metas
                        if isinstance(meta, AttentionGroupMeta)
                    ),
                    None,
                )
                if only is None or only.group_idx >= len(load_req.all_block_ids):
                    report_failures = False
                else:
                    table = load_req.all_block_ids[only.group_idx]
                    gbs = only.block_size
                    report_ids = [
                        table[(mb * self._manager_block_size) // gbs]
                        for mb in load_req.manager_block_idxes
                    ]
            failure_options = {"report_request_failure": True} if whole_pages else {}
            done_cb = self._backend.create_load_done_callback(
                load_req.req_id,
                self._tp_rank,
                meta.epoch,
                copy.copy(report_ids),
                num_blocks,
                report_failures=report_failures,
                **failure_options,
            )

            if plans is None:
                # Nothing submitted; report the whole load as failed.
                mr = MultiResult(1, done_cb)
                mr.submit_result(0, [False] * num_blocks * self._num_groups)
                continue

            chunks = list(
                self._iter_backend_tasks(plans, self._extra_config.block_per_load_task)
            )
            if not chunks:
                # This rank owns no byte-moving task. Report an abstention as
                # success for every block (never as a failed load), and do not
                # construct MultiResult(0), whose callback could never fire.
                done_cb([True] * num_blocks * self._num_groups)
                continue
            multi_result = MultiResult(len(chunks), done_cb)
            submit_load = getattr(self._backend, "submit_load", None)
            if submit_load is not None:
                # Backends with device-page lifetimes attach every task to the
                # exact (request, epoch) session instead of guessing its owner.
                submit_load(load_req.req_id, meta.epoch, multi_result, chunks)
            else:
                for task_idx, chunk in enumerate(chunks):
                    self._backend.submit(
                        self._backend.load_task, multi_result, task_idx, *chunk
                    )

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        pass

    def wait_for_save(self, meta: TairKvCacheConnectorMetadata) -> None:
        self._ran_saves = True
        if not meta.to_save_requests:
            return
        assert self._backend is not None, (
            "wait_for_save before register_kv_caches: the data plane only "
            "exists once the KV tensors are known"
        )
        ready_event = self._device_mod.Event()
        ready_event.record(self._device_mod.current_stream())
        source_reads = []

        for save_req in meta.to_save_requests:
            num_blocks = len(save_req.manager_block_idxes)
            plans = self._plan_group_transfers(
                save_req.target_locations,
                save_req.manager_block_idxes,
                save_req.all_block_ids,
            )

            done_cb = self._backend.create_save_done_callback(
                save_req.req_id, self._tp_rank, save_req.write_session_id, num_blocks
            )

            if plans is None:
                mr = MultiResult(1, done_cb)
                mr.submit_result(0, [False] * num_blocks * self._num_groups)
                continue

            chunks = list(
                self._iter_backend_tasks(plans, self._extra_config.block_per_save_task)
            )
            if not chunks:
                # A silent rank abstains successfully; a zero-sized MultiResult
                # would never call back and would hold the write lease forever.
                done_cb([True] * num_blocks * self._num_groups)
            else:
                multi_result = MultiResult(len(chunks), done_cb)
                for task_idx, chunk in enumerate(chunks):
                    if self._whole_page_mode:
                        source_read = threading.Event()
                        task = self._backend.submit(
                            self._backend.save_task,
                            multi_result,
                            task_idx,
                            *chunk,
                            ready_event,
                            source_read_done=source_read,
                        )
                        task.add_done_callback(lambda _, event=source_read: event.set())
                        source_reads.append((source_read, task))
                    else:
                        self._backend.submit(
                            self._backend.save_task,
                            multi_result,
                            task_idx,
                            *chunk,
                            ready_event,
                        )
            if self._tp_rank == 0:
                # One session in flight; the coordinator's completion event
                # for this req decrements it (see get_finished).
                self._pending_saves[save_req.req_id] = (
                    self._pending_saves.get(save_req.req_id, 0) + 1
                )

        # Whole-page hand-offs are valid on this step. Drain the source
        # reads before a later forward can recycle the underlying pages.
        staging_start = time.monotonic()
        for source_read, task in source_reads:
            source_read.wait()
            if task.done():
                task.result()
        if source_reads:
            logger.debug(
                "waited %.3fs for whole-page source reads",
                time.monotonic() - staging_start,
            )

    def on_save_finished(
        self, write_session_id: str, save_context: SaveContext
    ) -> None:
        disposition = SaveDisposition.PUBLISH
        backend = getattr(self, "_backend", None)
        if isinstance(backend, SaveSessionBook):
            disposition = backend.close_save_session(write_session_id)
        if disposition is SaveDisposition.ALREADY_REPORTED:
            return
        if disposition is SaveDisposition.VETO:
            # Source-page ownership is gone. Preserve the all-rank AND shape,
            # but force this rank's verdict false so late success cannot publish.
            num_blocks = len(save_context.locations)
            save_context.result_per_rank[self.worker_rank()] = [False] * num_blocks
            logger.warning(
                "vetoing late save session %s because its source pages were released",
                write_session_id,
            )
        save_context.success_mask = [
            all(
                save_context.result_per_rank[rank][block_idx]
                for rank in range(self.world_size())
            )
            for block_idx in range(len(save_context.locations))
        ]
        logger.debug(
            "finish_write_cache mask:%s session:%s",
            save_context.success_mask,
            write_session_id,
        )
        try:
            self._manager_client.finish_write_cache(
                finish_write_cache_payload(
                    instance_id=self._extra_config.instance_id,
                    write_session_id=write_session_id,
                    mask=save_context.success_mask,
                )
            )
        except Exception as e:
            logger.warning(
                "finish_write_cache failed, session: %s, error: %s", write_session_id, e
            )

    def _veto_saves_from_metadata(
        self, meta: TairKvCacheConnectorMetadata
    ) -> frozenset[str]:
        """Terminally veto old sessions before their source pages can be reused."""
        req_ids = frozenset(getattr(meta, "preempted_req_ids", ()) or ())
        req_ids |= frozenset(getattr(meta, "vetoed_save_req_ids", ()) or ())
        backend = self._backend
        veto = getattr(backend, "veto_save_sessions", None)
        if req_ids and callable(veto):
            veto(req_ids)
        return req_ids

    def _report_untouched_save(self, save_req: Any, *, written: bool) -> None:
        """Report a rank that will move no bytes, through the normal session seam."""
        num_blocks = len(save_req.target_locations)
        if num_blocks <= 0:
            return
        assert self._backend is not None
        done_cb = self._backend.create_save_done_callback(
            save_req.req_id,
            self._tp_rank,
            save_req.write_session_id,
            num_blocks,
        )
        done_cb([written] * num_blocks * self._num_groups)

    def handle_preemptions(self, meta: TairKvCacheConnectorMetadata) -> None:
        """Drop saves whose source pages are about to change ownership.

        Existing sessions are vetoed first. Instructions removed here still send
        an all-false rank verdict, so every manager lease settles instead of
        waiting for a transfer that will never be submitted.
        """
        req_ids = self._veto_saves_from_metadata(meta)
        if not req_ids:
            return
        save_reqs = list(getattr(meta, "to_save_requests", ()) or ())
        doomed = [req for req in save_reqs if req.req_id in req_ids]
        if not doomed:
            return
        meta.to_save_requests = [req for req in save_reqs if req.req_id not in req_ids]
        for save_req in doomed:
            logger.info(
                "dropping save of preempted req=%s: its source pages may be reused",
                save_req.req_id,
            )
            self._report_untouched_save(save_req, written=False)

    def get_finished(
        self, finished_req_ids: set, meta: TairKvCacheConnectorMetadata
    ) -> Tuple[Optional[set], Optional[set]]:
        """Report request completion to vLLM.

        A request is reported once its last save session has settled on the
        coordinator (tp0 aggregates the per-rank verdicts into
        finish_write_cache). The scheduler's FinishRequest -- sent when its
        own ledger says the request is settled -- either reports immediately
        or defers until the last session lands."""
        veto = getattr(self, "_veto_saves_from_metadata", None)
        if veto is not None:
            veto(meta)
        try:
            if (
                meta is not getattr(self, "_settled_meta", None)
                and not getattr(self, "_ran_saves", False)
                and getattr(meta, "to_save_requests", None)
            ):
                # No forward means no wait_for_save call. The instructions are
                # still live, so run them once here rather than letting the
                # manager expire a lease nobody executed.
                self._settled_meta = meta
                self.handle_preemptions(meta)
                self.wait_for_save(meta)
        finally:
            self._ran_saves = False
        if self._tp_rank != 0:
            for finish_req in meta.to_finish_requests:
                self._pending_saves.pop(finish_req.req_id, None)
                self._finish_pending.discard(finish_req.req_id)
            return None, None

        finished_saving = []
        with_ids = getattr(
            self._coordinator_server, "get_finished_tasks_with_ids", None
        )
        if self._whole_page_mode:
            finished_saving_tasks, finished_load_ids, self.failed_recving = (
                self._coordinator_server.get_finished_tasks_with_failures()
            )
            self._last_finished_load_ids = set(finished_load_ids)
            finished_loading_tasks = [item.request_id for item in finished_load_ids]
        elif with_ids is None:
            finished_saving_tasks, finished_loading_tasks = (
                self._coordinator_server.get_finished_tasks()
            )
            self._last_finished_load_ids = set()
        else:
            finished_saving_tasks, finished_load_ids = with_ids()
            self._last_finished_load_ids = set(finished_load_ids)
            finished_loading_tasks = [item.request_id for item in finished_load_ids]
        for req_id in finished_saving_tasks:
            remaining = self._pending_saves.get(req_id, 0) - 1
            if remaining > 0:
                self._pending_saves[req_id] = remaining
                continue
            self._pending_saves.pop(req_id, None)
            if req_id in self._finish_pending:
                self._finish_pending.discard(req_id)
                finished_saving.append(req_id)

        for finish_req in meta.to_finish_requests:
            if finish_req.req_id not in self._pending_saves:
                finished_saving.append(finish_req.req_id)
            else:
                self._finish_pending.add(finish_req.req_id)
        return set(finished_saving), set(finished_loading_tasks)

    def get_block_ids_with_load_errors(self) -> set:
        if self._tp_rank != 0 or self._whole_page_mode:
            return set()
        failed = self._coordinator_server.get_failed_loading_block_idxs()
        if failed:
            logger.warning("block_ids_with_load_errors: %s", failed)
        return failed
