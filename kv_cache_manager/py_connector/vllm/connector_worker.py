"""Worker side of the connector: translation and data-plane transfer.

Owns the transfer client and the paged-cache views (TransferGroups). Every
instruction arriving through the metadata is self-contained (LoadRequest /
SaveRequest carry their own block tables), so the worker keeps no mirrored
request block tables. Rank 0 tracks load epochs and pending save sessions. Per-step metadata is passed in explicitly by the
shell.
"""

import json
import threading
import typing
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# kvcm_py_client is the compiled pybind11 client; it ships no type stubs.
from kv_cache_manager.client.pybind import kvcm_py_client  # ty: ignore[unresolved-import]

import torch
from vllm.distributed import get_tensor_model_parallel_rank

from kv_cache_manager.py_connector.common.logger import logger
from kv_cache_manager.py_connector.common.manager_client import KvCacheManagerClient
from kv_cache_manager.py_connector.common.tp_coordinator import (
    EventDeliveryError,
    EventRejected,
    RunningId,
    SaveContext,
    TpCoordinatorClient,
    TpCoordinatorServer,
)
from kv_cache_manager.py_connector.vllm.config import TairKvCacheConnectorExtraConfig
from kv_cache_manager.py_connector.vllm.data_transfer import (
    DeviceTransferError,
    MultiResult,
    DataTransferManager,
    _get_device_module,
)
from kv_cache_manager.py_connector.vllm.metadata import (
    SavePinCompletions,
    TairKvCacheConnectorMetadata,
    deadline_reached,
    monotonic_clock_domain,
)
from kv_cache_manager.py_connector.vllm.transfer_types import (
    AttentionTransferGroup,
    KVCacheInfo,
    PageTransferGroup,
    StateTransferGroup,
    TransferGroup,
    TransferPlan,
)
from kv_cache_manager.py_connector.vllm.vllm_common import (
    AttentionGroupMeta,
    GroupMeta,
    PageGroupMeta,
    StateGroupMeta,
    attn_kv_views,
    attention_page_view,
    block_failure_group,
    spec_name,
    state_kv_view,
)

if typing.TYPE_CHECKING:
    from vllm.forward_context import ForwardContext

    # vllm.attention no longer exists in vLLM >= 0.26; kept for the older
    # eras this connector supports.
    from vllm.attention import AttentionMetadata  # ty: ignore[unresolved-import]


class ConnectorWorker:
    """State and hooks for the worker-role connector instance (one per TP rank)."""

    _whole_page_mode = False
    _report_request_failure = False
    _report_block_failure = True
    _whole_page_block_count: Optional[int] = None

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
        *,
        report_request_failure: bool,
        report_block_failure: bool,
        whole_page_block_count: Optional[int],
    ) -> None:
        self._extra_config = extra_config
        self._report_request_failure = report_request_failure
        self._report_block_failure = report_block_failure
        self._whole_page_block_count = whole_page_block_count
        self._clock_domain = monotonic_clock_domain()
        self._group_metas = group_metas
        self._whole_page_mode = any(
            isinstance(meta, PageGroupMeta) for meta in group_metas
        )
        self._num_groups = len(group_metas)
        self._manager_block_size = manager_block_size
        self._tp_size = tp_size
        self._manager_client = manager_client
        self._coordinator_client = coordinator_client
        # Includes inline staging, which reads pinned device pages before
        # the first I/O future exists. get_finished may call wait_for_save.
        self._submission_lock = threading.RLock()
        self._closing = False

        # Per-request in-flight save sessions (write_session granularity).
        # Rank 0 accounts for sessions across all peers. Instructions carry
        # their own block tables, independently of completion bookkeeping.
        self._pending_saves: dict = {}
        self._finish_pending: Dict[str, bool] = {}
        self._peer_finished = threading.Condition()
        self._peer_retirements: set[str] = set()
        self._peer_retirement_thread: Optional[threading.Thread] = None
        self._peer_retirement_closed = False
        self._peer_retirement_error: Optional[Exception] = None
        # Rank 0 alone reports to vLLM. Keep failures and retirement behind the
        # barrier for the exact generation whose device writes were submitted.
        self._active_load_epochs: Dict[str, int] = {}
        self._aborted_loads: set[str] = set()
        self._load_errors: set[int] = set()
        self._failed_receives: set[str] = set()
        self._save_pin_ids: Dict[RunningId, Optional[int]] = {}
        # Set before rank 0 can report and consumed by the coordinator callback.
        self._save_deadlines: Dict[str, float] = {}
        self._finished_save_pins: set[int] = set()
        # Epoch of the last metadata whose saves were submitted. vLLM skips
        # wait_for_save on steps with no scheduled tokens
        # (kv_connector_no_forward), so get_finished submits them instead.
        self._saves_submitted_epoch: Optional[int] = None
        self._saves_accounted_epoch: Optional[int] = None

        self._tp_rank = get_tensor_model_parallel_rank()
        # torch device module (torch.cuda / torch.musa / ...), set in
        # register_kv_caches; Any because the module surface is dynamic.
        self._device_mod: Any = None
        port = extra_config.coordinator_base_port
        if self._tp_rank == 0:
            self._coordinator_server = TpCoordinatorServer(
                host_ip,
                port,
                tp_size,
                self.on_save_finished,
                extra_config.coordinator_query_port,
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
        init_params = kvcm_py_client.InitParams()
        init_params.role_type = kvcm_py_client.RoleType.WORKER
        init_params.self_location_spec_name = self._self_spec_names[
            self._group_metas[0].group_idx
        ]
        init_params.storage_configs = f"{self._storage_configs}"
        transfer_client_config = json.dumps(transfer_client_json)
        logger.info("transfer_client_config: %s", transfer_client_config)
        self._transfer_client = kvcm_py_client.TransferClient.Create(
            transfer_client_config, init_params
        )
        assert self._transfer_client is not None, (
            "kvcm_py_client.TransferClient.Create failed"
        )
        logger.warning(
            "TairKvCacheConnector worker inited, tp rank: %d/%d, host: %s:%d, groups: %d",
            self._tp_rank,
            self._tp_size,
            host_ip,
            port,
            self._num_groups,
        )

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
        self._device_mod = _get_device_module(self._device)

        groups: List[TransferGroup] = []
        for meta in self._group_metas:
            if isinstance(meta, PageGroupMeta):
                groups.append(self._build_page_group(meta, kv_caches))
            elif isinstance(meta, AttentionGroupMeta):
                groups.append(self._build_attention_group(meta, kv_caches))
            elif isinstance(meta, StateGroupMeta):
                groups.append(self._build_state_group(meta, kv_caches))

        self._kvcache_info = KVCacheInfo(
            tp_rank=self._tp_rank,
            world_size=self._tp_size,
            groups=groups,
            device=self._device,
            dtype=self._dtype,
        )
        self._data_transfer = DataTransferManager(
            self._kvcache_info,
            self._manager_block_size,
            self._transfer_client,
            self._coordinator_client,
            self._extra_config,
            kv_caches=kv_caches,
        )

        logger.warning(
            "register_kv_caches done: %s",
            [
                (g.spec_name, type(g).__name__, g.layer_num, g.per_block_bytes)
                for g in groups
            ],
        )

    def _build_page_group(
        self, meta: PageGroupMeta, kv_caches: Dict[str, Any]
    ) -> PageTransferGroup:
        views = [
            attention_page_view(kv_caches[name], size, self._whole_page_block_count)
            for name, size in zip(meta.layer_names, meta.layer_page_bytes, strict=True)
        ]
        return PageTransferGroup(
            meta.group_idx,
            self._self_spec_names[meta.group_idx],
            meta.layer_names,
            meta.block_size,
            meta.per_block_bytes,
            len(views),
            views,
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
        # layout (vllm >= 0.26.0) and the MLA latent cache yield one.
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
            assert all(
                size == 1 or stride == expected
                for size, stride, expected in zip(
                    v.shape[1:], v.stride()[1:], (per_token_dim, v.shape[3], 1)
                )
            ), (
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
        """Select the state slot ending exactly at each manager block's boundary."""
        mbs = self._manager_block_size
        gbs = group.block_size
        out = []
        for mb in manager_block_idxes:
            boundary = (mb + 1) * mbs
            slot = boundary // gbs - 1
            out.append(
                block_table[slot]
                if boundary % gbs == 0 and 0 <= slot < len(block_table)
                else 0
            )
        return out

    # ------------------------------------------------------------------ #
    # Load / save
    # ------------------------------------------------------------------ #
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
        """Slice each plan's blocks into per-task chunks.

        Pure generator: the task index is the consumer's concern (enumerate
        there); this only reads the plans."""
        for plan in plans:
            n = len(plan.uris)
            for i in range(0, n, per_task):
                end = min(n, i + per_task)
                yield (
                    plan.group,
                    plan.uris[i:end],
                    plan.token_indices[i:end]
                    if plan.token_indices is not None
                    else None,
                    plan.block_ids[i:end] if plan.block_ids is not None else None,
                )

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
        table (a null state block). Return None for an invalid transfer plan.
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
            {
                spec.get("name"): spec.get("uri") or None
                for spec in location.get("location_specs", [])
            }
            for location in locations
        ]
        if self._whole_page_mode:
            if not manager_block_idxes or any(
                group.group_idx >= len(block_ids_per_group)
                for group in self._kvcache_info.groups
            ):
                return None
        else:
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
                    )
                )
            elif isinstance(group, StateTransferGroup):
                pages = self._state_block_ids(group, manager_block_idxes, block_table)
                if require_state_tip and (not pages or pages[-1] <= 0 or not uris[-1]):
                    logger.warning(
                        "group %s: missing recurrent load endpoint", group.spec_name
                    )
                    return None
                plans.append(TransferPlan(group=group, uris=uris, block_ids=pages))
            elif isinstance(group, PageTransferGroup):
                if any(not 0 <= idx < len(block_table) for idx in manager_block_idxes):
                    logger.warning(
                        "group %s: incomplete full-prefix block table", group.spec_name
                    )
                    return None
                pages = [block_table[idx] for idx in manager_block_idxes]
                if any(page <= 0 for page in pages) or not all(uris):
                    logger.warning(
                        "group %s: missing full-prefix page or URI", group.spec_name
                    )
                    return None
                plans.append(TransferPlan(group=group, uris=uris, block_ids=pages))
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

    def _transfer_budget_exhausted(
        self,
        meta: TairKvCacheConnectorMetadata,
        deadline: Optional[float],
        reserve: float,
    ) -> bool:
        return deadline is not None and (
            self._clock_domain is None
            or self._clock_domain != meta.clock_domain
            or deadline_reached(deadline, reserve)
        )

    def start_load_kv(
        self,
        forward_context: "ForwardContext",
        meta: TairKvCacheConnectorMetadata,
        **kwargs: Any,
    ) -> None:
        with self._submission_lock:
            self._check_running()
            self._submit_loads(meta)

    def _submit_loads(self, meta: TairKvCacheConnectorMetadata) -> None:
        # Validate the entire step before any local device work can enter.
        loads = [
            (load, block_failure_group(self._group_metas, len(load.all_block_ids)))
            for load in meta.to_load_requests
        ]
        for load, attention in loads:
            supported = (
                self._report_request_failure
                if attention is None
                else self._report_block_failure
            )
            if load.report_request_failure != (attention is None) or not supported:
                raise RuntimeError(
                    f"rank {self._tp_rank}: incompatible KV load failure protocol "
                    f"for request {load.req_id}"
                )

        for load_req, attention in loads:
            if self._tp_rank == 0:
                self._active_load_epochs[load_req.req_id] = meta.epoch
            num_blocks = len(load_req.manager_block_idxes)
            report_ids = []
            if attention is not None:
                table = load_req.all_block_ids[0]
                report_ids = [
                    table[(mb * self._manager_block_size) // attention.block_size]
                    for mb in load_req.manager_block_idxes
                ]
            done_cb = self._data_transfer.create_load_done_callback(
                load_req.req_id,
                self._tp_rank,
                meta.epoch,
                report_ids,
                num_blocks,
                report_failures=attention is not None,
                report_request_failure=load_req.report_request_failure,
            )

            if load_req.deadline is not None and self._transfer_budget_exhausted(
                meta, load_req.deadline, self._extra_config.sdk_get_timeout_ms / 1000
            ):
                logger.warning(
                    "req:%s load budget exhausted before dispatch", load_req.req_id
                )
                plans = None
            else:
                plans = self._plan_group_transfers(
                    load_req.need_load_locations,
                    load_req.manager_block_idxes,
                    load_req.all_block_ids,
                    require_state_tip=self._whole_page_mode,
                )
            chunks = (
                list(
                    self._iter_task_chunks(
                        plans, self._extra_config.block_per_load_task
                    )
                )
                if plans is not None
                else []
            )
            if not chunks:
                # An admitted load with no usable transfer is a complete failure.
                done_cb([False] * num_blocks * self._num_groups)
                continue
            multi_result = MultiResult(len(chunks), done_cb)
            for task_idx, chunk in enumerate(chunks):
                self._data_transfer.submit_task(
                    self._data_transfer.load_task,
                    multi_result,
                    task_idx,
                    *chunk,
                    deadline=load_req.deadline,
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

    def _account_saves(self, meta: TairKvCacheConnectorMetadata) -> None:
        if self._tp_rank != 0 or self._saves_accounted_epoch == meta.epoch:
            return
        self._saves_accounted_epoch = meta.epoch
        for save_req in meta.to_save_requests:
            save_id = RunningId(save_req.write_session_id, save_req.req_id)
            if save_id in self._save_pin_ids:
                continue
            self._save_pin_ids[save_id] = save_req.pin_id
            if save_req.deadline is not None:
                self._save_deadlines[save_req.write_session_id] = save_req.deadline
            self._pending_saves[save_req.req_id] = (
                self._pending_saves.get(save_req.req_id, 0) + 1
            )

    def wait_for_save(self, meta: TairKvCacheConnectorMetadata) -> None:
        with self._submission_lock:
            self._check_running()
            self._submit_saves(meta)

    def _submit_saves(self, meta: TairKvCacheConnectorMetadata) -> None:
        self._account_saves(meta)
        if not meta.to_save_requests or self._saves_submitted_epoch == meta.epoch:
            return
        self._saves_submitted_epoch = meta.epoch
        ready_event = self._device_mod.Event()
        ready_event.record(self._device_mod.current_stream())

        for save_req in meta.to_save_requests:
            num_blocks = len(save_req.manager_block_idxes)
            done_cb = self._data_transfer.create_save_done_callback(
                save_req.req_id, self._tp_rank, save_req.write_session_id, num_blocks
            )

            if save_req.deadline is not None and self._transfer_budget_exhausted(
                meta,
                save_req.deadline,
                self._extra_config.write_transfer_reserve_seconds,
            ):
                logger.warning(
                    "req:%s write budget exhausted before dispatch", save_req.req_id
                )
                plans = None
            else:
                plans = self._plan_group_transfers(
                    save_req.target_locations,
                    save_req.manager_block_idxes,
                    save_req.all_block_ids,
                )
            if plans is None:
                mr = MultiResult(1, done_cb)
                mr.submit_result(0, [False] * num_blocks * self._num_groups)
                continue

            chunks = list(
                self._iter_task_chunks(plans, self._extra_config.block_per_save_task)
            )
            multi_result = MultiResult(len(chunks), done_cb)
            for task_idx, chunk in enumerate(chunks):
                if self._whole_page_mode:
                    self._data_transfer.stage_page_save(
                        multi_result,
                        task_idx,
                        *chunk,
                        ready_event,
                        deadline=save_req.deadline,
                    )
                else:
                    self._data_transfer.submit_task(
                        self._data_transfer.save_task,
                        multi_result,
                        task_idx,
                        *chunk,
                        ready_event,
                        deadline=save_req.deadline,
                    )

    def on_save_finished(
        self, write_session_id: str, save_context: SaveContext
    ) -> None:
        success_mask = [
            not save_context.cancelled
            and save_context.get_size() == self._tp_size
            and all(
                block_idx < len(result) and result[block_idx]
                for result in save_context.result_per_rank.values()
            )
            for block_idx in range(len(save_context.locations))
        ]
        deadline = self._save_deadlines.pop(write_session_id, None)
        if (
            deadline is not None
            and any(success_mask)
            and deadline_reached(deadline, self._extra_config.request_timeout_seconds)
        ):
            logger.warning(
                "write budget exhausted before finishing session %s", write_session_id
            )
            success_mask[:] = [False] * len(save_context.locations)
        logger.debug(
            "finish_write_cache mask:%s session:%s", success_mask, write_session_id
        )
        self._manager_client.finish_write_cache(
            {
                "trace_id": "finish_%s" % write_session_id[:8],
                "instance_id": self._extra_config.instance_id,
                "write_session_id": write_session_id,
                "success_blocks": {"bool_masks": {"values": success_mask}},
            },
            deadline=deadline,
            cleanup_deadline=save_context.cleanup_deadline,
        )

    def _queue_peer_retirements(self, request_ids: set[str]) -> None:
        with self._peer_finished:
            if self._peer_retirement_error is not None:
                raise RuntimeError(
                    "TP retirement worker failed"
                ) from self._peer_retirement_error
            if not request_ids:
                return
            self._peer_retirements.update(request_ids)
            if self._peer_retirement_thread is None:
                self._peer_retirement_thread = threading.Thread(
                    target=self._drain_peer_retirements, daemon=True
                )
                self._peer_retirement_thread.start()
            self._peer_finished.notify()

    def _drain_peer_retirements(self) -> None:
        acknowledged: set[str] = set()
        warned = False
        try:
            while True:
                with self._peer_finished:
                    self._peer_finished.wait_for(
                        lambda: (
                            self._peer_retirement_closed or bool(self._peer_retirements)
                        )
                    )
                    if self._peer_retirement_closed:
                        return
                    request_ids = self._peer_retirements.copy()
                if not acknowledged:
                    reply = self._coordinator_client.finished_saves(
                        self._tp_rank, request_ids, timeout_ms=100
                    )
                    if reply is not None:
                        warned = False
                        acknowledged = reply
                    elif not warned:
                        logger.warning(
                            "TP rank %d timed out reading retirements", self._tp_rank
                        )
                        warned = True
                if acknowledged and self._coordinator_client.acknowledge_finished_saves(
                    self._tp_rank, acknowledged, timeout_ms=100
                ):
                    with self._peer_finished:
                        self._peer_retirements.difference_update(acknowledged)
                    acknowledged.clear()
                    continue
                with self._peer_finished:
                    if not self._peer_retirement_closed:
                        self._peer_finished.wait(timeout=0.02)
        except Exception as exc:
            logger.exception("TP rank %d could not process retirements", self._tp_rank)
            with self._peer_finished:
                self._peer_retirement_error = exc

    def _check_device_access(self) -> None:
        transfer = getattr(self, "_data_transfer", None)
        if transfer is not None:
            transfer.raise_if_device_failed()

    def _check_running(self) -> None:
        self._check_device_access()
        if self._closing:
            raise RuntimeError("TP worker is shutting down")
        self._coordinator_client.raise_if_completion_failed()

    def _report_shutdown_progress(self) -> None:
        try:
            self._coordinator_client.rank_progress(self._tp_rank)
        except (EventDeliveryError, EventRejected):
            logger.warning(
                "could not report TP rank %d I/O drain progress", self._tp_rank
            )

    def shutdown(self) -> None:
        # Inline page staging may itself wait on a long-running device event.
        while not self._submission_lock.acquire(timeout=0.5):
            self._report_shutdown_progress()
        try:
            if self._closing:
                self._check_device_access()
                return
            self._closing = True
        finally:
            self._submission_lock.release()
        if self._tp_rank == 0:
            self._coordinator_server.stop_accepting_writes()
        device_failed = False
        try:
            try:
                data_transfer = getattr(self, "_data_transfer", None)
                if data_transfer is not None:
                    data_transfer.shutdown(on_progress=self._report_shutdown_progress)
                self._coordinator_client.rank_drained(self._tp_rank)
            except DeviceTransferError:
                device_failed = True
                raise
            finally:
                with self._peer_finished:
                    self._peer_retirement_closed = True
                    self._peer_finished.notify_all()
                if self._peer_retirement_thread is not None:
                    self._peer_retirement_thread.join()
                if self._tp_rank == 0 and device_failed:
                    self._coordinator_server.close()
                elif self._tp_rank == 0:
                    io_timeout_seconds = (
                        max(
                            self._extra_config.sdk_get_timeout_ms,
                            self._extra_config.sdk_put_timeout_ms,
                        )
                        / 1000
                    )
                    self._coordinator_server.close_after_workers(io_timeout_seconds)
            self._coordinator_client.raise_if_completion_failed()
        finally:
            self._coordinator_client.close()

    def get_finished(
        self,
        finished_req_ids: set,
        meta: TairKvCacheConnectorMetadata,
        *,
        submit_saves: bool = True,
    ) -> Tuple[Optional[set], Optional[set]]:
        """Report request completion to vLLM.

        A request is reported once its last save session has settled on the
        coordinator (tp0 aggregates the per-rank verdicts into
        finish_write_cache). The scheduler's FinishRequest -- sent when its
        own ledger says the request is settled -- either reports immediately
        or defers until the last session lands."""
        with self._submission_lock:
            self._check_running()
            return self._collect_finished(finished_req_ids, meta, submit_saves)

    def _collect_finished(
        self,
        finished_req_ids: set,
        meta: TairKvCacheConnectorMetadata,
        submit_saves: bool,
    ) -> Tuple[Optional[set], Optional[set]]:
        # Legacy no-forward steps omit wait_for_save. Newer runners may call
        # get_finished before the draft forward and submit saves in finalize_step.
        self._account_saves(meta)
        if submit_saves:
            self.wait_for_save(meta)
        finish_ids = {finish_req.req_id for finish_req in meta.to_finish_requests}
        if self._tp_rank != 0:
            self._queue_peer_retirements(finish_ids)
            return None, None
        self._finish_pending.update(
            (finish_req.req_id, finish_req.receive_owns_retirement)
            for finish_req in meta.to_finish_requests
        )

        self._aborted_loads.update(
            (finished_req_ids | finish_ids) & self._active_load_epochs.keys()
        )
        self._load_errors.clear()
        self._failed_receives.clear()
        finished_loading = set()
        finished_saving_tasks, completed_loads = (
            self._coordinator_server.drain_finished_tasks()
        )
        for completion in completed_loads:
            req_id = completion.load_id.request_id
            if self._active_load_epochs.get(req_id) != completion.load_id.epoch:
                continue
            del self._active_load_epochs[req_id]
            if req_id not in self._aborted_loads:
                finished_loading.add(req_id)
                self._load_errors.update(completion.failed_block_idxs)
                if completion.load_failed:
                    self._failed_receives.add(req_id)

        for save_id in finished_saving_tasks:
            if save_id not in self._save_pin_ids:
                continue
            pin_id = self._save_pin_ids.pop(save_id)
            if pin_id is not None:
                self._finished_save_pins.add(pin_id)
            req_id = save_id.request_id
            remaining = self._pending_saves.get(req_id, 0) - 1
            if remaining > 0:
                self._pending_saves[req_id] = remaining
                continue
            self._pending_saves.pop(req_id, None)

        retired = (
            self._finish_pending.keys()
            - self._pending_saves.keys()
            - self._active_load_epochs.keys()
        )
        # An aborted load has a single owner for engine retirement even when
        # the receive was already emitted and the scheduler has yet to see it.
        receive_owned = {
            req_id for req_id in retired if self._finish_pending.pop(req_id)
        }
        aborted = retired & self._aborted_loads
        self._aborted_loads.difference_update(aborted)
        self._check_device_access()
        self._coordinator_server.publish_finished_saving(retired)
        return retired - receive_owned - aborted, finished_loading | aborted

    def get_block_ids_with_load_errors(self) -> set[int]:
        self._check_device_access()
        failed, self._load_errors = self._load_errors, set()
        if failed:
            logger.warning("block_ids_with_load_errors: %s", failed)
        return failed

    def get_failed_receives(self) -> set[str]:
        self._check_device_access()
        failed, self._failed_receives = self._failed_receives, set()
        return failed

    def build_connector_worker_meta(self) -> Optional[SavePinCompletions]:
        self._check_device_access()
        if not self._finished_save_pins:
            return None
        completed, self._finished_save_pins = self._finished_save_pins, set()
        return SavePinCompletions(completed)
