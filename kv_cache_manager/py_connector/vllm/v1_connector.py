"""KVCM vLLM connector (v1): a thin shell over the per-role implementations.

vLLM instantiates one connector per role (a scheduler instance and one
worker instance per TP rank) from a single registered class, so this shell
is the plugin entry point: it performs the role-agnostic setup (config
parsing, manager registration) and delegates every hook to the role object
it owns -- ``connector_scheduler`` on scheduler-role instances,
``connector_worker`` on worker-role instances; the other slot stays None,
and every hook asserts the slot it needs (the mooncake pattern):

* ``ConnectorScheduler`` -- matching, saving orchestration, request
  finishing (connector_scheduler.py);
* ``ConnectorWorker`` -- block translation and data-plane transfer
  (connector_worker.py).

Shared vocabulary (GroupMeta / spec naming / KV layout normalization /
hybrid gate) lives in vllm_common.py.
"""

import typing
from typing import Any, Dict, List, Optional, Tuple

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import base as connector_base
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)

try:
    # vllm >= v0.11.1
    from vllm.utils.torch_utils import get_kv_cache_torch_dtype
    from vllm.utils.network_utils import get_ip
except ImportError:
    # vllm <= v0.11.0; these names left vllm.utils in newer vLLM.
    from vllm.utils import (
        get_kv_cache_torch_dtype,  # ty: ignore[unresolved-import]
        get_ip,  # ty: ignore[unresolved-import]
    )

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput

from kv_cache_manager.py_connector.common.manager_client import KvCacheManagerClient
from kv_cache_manager.py_connector.common.tp_coordinator import TpCoordinatorClient
from kv_cache_manager.py_connector.common.logger import logger, configure_log_level

try:
    # Stamped into the wheel at build time (bazel version_info_py);
    # absent in a source checkout.
    from kv_cache_manager.py_connector.common._version_info import (  # ty: ignore[unresolved-import]
        FULL_VERSION,
        GIT_COMMIT,
        BUILD_TIME,
    )
except ImportError:
    # The literals clash with the generated module's when a built
    # worktree makes the import above resolvable.
    FULL_VERSION, GIT_COMMIT, BUILD_TIME = (
        "dev",  # ty: ignore[invalid-assignment]
        "source",  # ty: ignore[invalid-assignment]
        "source",
    )

from kv_cache_manager.py_connector.vllm.config import TairKvCacheConnectorExtraConfig
from kv_cache_manager.py_connector.vllm.connector_scheduler import ConnectorScheduler
from kv_cache_manager.py_connector.vllm.connector_worker import ConnectorWorker
from kv_cache_manager.py_connector.vllm.metadata import SavePinCompletions
from kv_cache_manager.py_connector.vllm.vllm_common import (
    GroupMeta,
    PageGroupMeta,
    StateGroupMeta,
    attn_kv_views,
    block_failure_group,
    build_spec_groups,
    parse_groups,
    spec_name,
    supports_block_load_failures,
    supports_request_load_failures,
)

if typing.TYPE_CHECKING:
    from vllm.forward_context import ForwardContext

    # vllm.attention no longer exists in vLLM >= 0.26; kept for the older
    # eras this connector supports.
    from vllm.attention import AttentionMetadata  # ty: ignore[unresolved-import]
    from vllm.v1.request import Request
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig

# Compatibility re-exports: tests and the e2e harness import these from
# v1_connector (their original home before the role split).
__all__ = [
    "TairKvCacheConnector",
    "attn_kv_views",
    "GroupMeta",
    "spec_name",
    "build_spec_groups",
    "parse_groups",
]


class TairKvCacheConnector(KVConnectorBase_V1, SupportsHMA):
    # ------------------------------------------------------------------ #
    # Init / registration (role-agnostic)
    # ------------------------------------------------------------------ #
    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ) -> None:
        # The base signature declares kv_cache_config non-Optional; the
        # assert right after enforces our stricter contract.
        super().__init__(
            vllm_config,
            role,
            kv_cache_config,  # ty: ignore[invalid-argument-type]
        )
        assert kv_cache_config is not None, (
            "TairKvCacheConnector requires vLLM to pass kv_cache_config (vllm >= 0.11.1)"
        )

        logger.warning(
            "KVCM vllm connector version: %s (commit: %s, build: %s)",
            FULL_VERSION,
            GIT_COMMIT,
            BUILD_TIME,
        )

        # A KV connector is always created from a kv_transfer_config; vLLM
        # types the field as Optional.
        extra_config = TairKvCacheConnectorExtraConfig(
            **vllm_config.kv_transfer_config.kv_connector_extra_config  # ty: ignore[unresolved-attribute]
        )
        configure_log_level(extra_config.log_level)

        model_config = vllm_config.model_config
        assert vllm_config.parallel_config.pipeline_parallel_size == 1
        # MLA models transfer a token-granular latent cache (one vector per
        # token instead of K+V); parse_groups gates the unsupported MLA
        # variants (compression, packed fp8, quantized KV).
        self._use_mla = bool(getattr(model_config, "use_mla", False))

        self._vllm_block_size = vllm_config.cache_config.block_size
        self._tp_size = vllm_config.parallel_config.tensor_parallel_size
        self._kv_dtype = get_kv_cache_torch_dtype(
            vllm_config.cache_config.cache_dtype, model_config.dtype
        )

        groups = kv_cache_config.kv_cache_groups
        manager_block_size = self._vllm_block_size
        self._group_metas = parse_groups(kv_cache_config, manager_block_size)
        whole_pages = any(isinstance(meta, PageGroupMeta) for meta in self._group_metas)
        if whole_pages:
            if getattr(kv_cache_config, "kv_cache_layout", None) != "BLNHC":
                raise NotImplementedError(
                    "Whole-page transfer requires VLLM_KV_CACHE_LAYOUT=BLNHC"
                )
            if vllm_config.scheduler_config.async_scheduling:
                raise NotImplementedError(
                    "Whole-page transfer requires --no-async-scheduling"
                )
            if vllm_config.num_speculative_tokens or any(
                getattr(vllm_config.parallel_config, attr, 1) != 1
                for attr in (
                    "decode_context_parallel_size",
                    "prefill_context_parallel_size",
                )
            ):
                raise NotImplementedError(
                    "Whole-page transfer requires speculation and context parallelism disabled"
                )
        elif extra_config.preferred_block_size and not any(
            isinstance(meta, StateGroupMeta) for meta in self._group_metas
        ):
            manager_block_size = extra_config.preferred_block_size
            if manager_block_size != self._vllm_block_size:
                self._group_metas = parse_groups(kv_cache_config, manager_block_size)
        self._manager_block_size = manager_block_size
        self._supports_request_load_failures = supports_request_load_failures()
        block_failures = supports_block_load_failures()
        use_block_failures = (
            block_failure_group(self._group_metas, len(groups)) is not None
        )
        aligned = not whole_pages or all(
            getattr(kv_cache_config, field, None) in (None, manager_block_size)
            for field in ("cache_hit_alignment_tokens", "hash_block_size")
        )
        external_loads_enabled = aligned and (
            block_failures
            if use_block_failures
            else self._supports_request_load_failures
        )
        if extra_config.force_hybrid_support:
            logger.warning(
                "force_hybrid_support is deprecated and ignored; KVCM requires "
                "vLLM's public request-level failure protocol for hybrid external loads"
            )
        if role == KVConnectorRole.SCHEDULER and not external_loads_enabled:
            logger.warning(
                "KVCM external loads disabled: unavailable %s failure reporting "
                "or incompatible cache hit/hash alignment (%d block tables)",
                "block-level" if use_block_failures else "request-level",
                len(groups),
            )
        if extra_config.preferred_block_size not in (0, manager_block_size):
            logger.warning(
                "preferred_block_size=%d ignored (manager blocks use %d tokens)",
                extra_config.preferred_block_size,
                manager_block_size,
            )

        deployment = {
            "model_name": model_config.served_model_name,
            "dtype": str(self._kv_dtype)[6:],  # strip "torch."
            "use_mla": self._use_mla,
            "tp_size": self._tp_size,
            "dp_size": vllm_config.parallel_config.data_parallel_size,
            "pp_size": vllm_config.parallel_config.pipeline_parallel_size,
        }
        logger.info("deployment: %s, groups: %s", deployment, self._group_metas)

        self._manager_client = KvCacheManagerClient.from_connector_config(
            extra_config.model_dump()
        )
        host_ip = get_ip()

        register_request = {
            "trace_id": "register_%s" % extra_config.instance_id,
            "instance_group": extra_config.instance_group,
            "instance_id": extra_config.instance_id,
            "model_deployment": deployment,
            "block_size": manager_block_size,
            "location_spec_infos": [
                {
                    "name": spec_name(rank, meta.group_idx, whole_page=whole_pages),
                    "size": meta.per_block_bytes,
                }
                for rank in range(self._tp_size)
                for meta in self._group_metas
            ],
        }
        spec_groups = build_spec_groups(self._group_metas, self._tp_size)
        if spec_groups:
            # Hybrid models publish per-block spec coverage
            # (see vllm_common.build_spec_groups).
            register_request["location_spec_groups"] = spec_groups
        register_response = self._manager_client.register_instance(register_request)

        # One role object per instance; the other slot stays None and every
        # hook asserts the slot it needs.
        self.connector_scheduler: Optional[ConnectorScheduler] = None
        self.connector_worker: Optional[ConnectorWorker] = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = ConnectorScheduler(
                extra_config,
                self._group_metas,
                manager_block_size,
                self._vllm_block_size,
                self._tp_size,
                self._manager_client,
                TpCoordinatorClient(
                    host_ip,
                    extra_config.coordinator_base_port,
                    extra_config.coordinator_query_port,
                ),
                external_loads_enabled=external_loads_enabled,
            )
            logger.warning(
                "TairKvCacheConnector scheduler inited, extra_config: %r, "
                "manager block size: %d, vllm block size: %d, groups: %d",
                extra_config.model_dump(),
                manager_block_size,
                self._vllm_block_size,
                len(self._group_metas),
            )
        else:
            self.connector_worker = ConnectorWorker(
                extra_config,
                self._group_metas,
                manager_block_size,
                self._tp_size,
                host_ip,
                self._manager_client,
                TpCoordinatorClient(
                    host_ip,
                    extra_config.coordinator_base_port,
                    extra_config.coordinator_query_port,
                ),
                register_response,
                report_request_failure=self._supports_request_load_failures and aligned,
                report_block_failure=block_failures,
                whole_page_block_count=kv_cache_config.num_blocks
                if whole_pages
                else None,
            )

    def shutdown(self) -> None:
        try:
            if self.connector_scheduler is not None:
                self.connector_scheduler.shutdown()
            if self.connector_worker is not None:
                self.connector_worker.shutdown()
        finally:
            self._manager_client.close()

    # ------------------------------------------------------------------ #
    # Scheduler hooks (called on the scheduler-role instance)
    # ------------------------------------------------------------------ #
    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> Tuple[Optional[int], bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.bind_kv_cache_manager(kv_cache_manager)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished_all_groups(
        self, request: "Request", block_ids: Tuple[List[int], ...]
    ) -> Tuple[bool, Optional[dict]]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished_all_groups(request, block_ids)

    def request_finished(
        self, request: "Request", block_ids: List[int]
    ) -> Tuple[bool, Optional[dict]]:
        # Only reached on vLLM versions without SupportsHMA dispatch
        # (https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/v1/core/sched/scheduler.py#L2513
        # -- upstream plans to deprecate this path). Kept as a shim for the
        # three vLLM eras this connector supports; remove once the minimum
        # supported version dispatches via SupportsHMA only.
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def get_finished_count(self) -> int:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_finished_count()

    # ------------------------------------------------------------------ #
    # Worker hooks (called on each worker-role instance)
    # ------------------------------------------------------------------ #
    def register_kv_caches(self, kv_caches: Dict[str, Any]) -> None:
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        # The worker consumes each instruction directly from the metadata
        # (start_load_kv / wait_for_save receive it explicitly); no mirror
        # to replay here.
        super().bind_connector_metadata(connector_metadata)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        assert self.connector_worker is not None
        # _get_connector_metadata is typed with vLLM's base metadata type;
        # this connector only ever binds its own subclass.
        self.connector_worker.start_load_kv(
            forward_context,
            self._get_connector_metadata(),  # ty: ignore[invalid-argument-type]
            **kwargs,
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        assert self.connector_worker is not None
        self.connector_worker.wait_for_layer_load(layer_name)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        assert self.connector_worker is not None
        self.connector_worker.save_kv_layer(
            layer_name, kv_layer, attn_metadata, **kwargs
        )

    def wait_for_save(self) -> None:
        assert self.connector_worker is not None
        # See start_load_kv: the bound metadata is always our subclass.
        self.connector_worker.wait_for_save(
            self._get_connector_metadata(),  # ty: ignore[invalid-argument-type]
        )

    def get_finished(
        self, finished_req_ids: set
    ) -> Tuple[Optional[set], Optional[set]]:
        assert self.connector_worker is not None
        finished = self.connector_worker.get_finished(
            finished_req_ids,
            self._get_connector_metadata(),  # ty: ignore[invalid-argument-type]
        )
        if self.connector_worker.get_failed_receives():
            raise RuntimeError("legacy get_finished cannot report failed KV receives")
        return finished

    def get_block_ids_with_load_errors(self) -> set:
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    @property
    def has_unordered_loads(self) -> bool:
        """The transfer stream writes load pages independently of the model stream."""
        return True

    def get_transfer_results(self, finished_req_ids: set[str]) -> Any:
        results_cls = getattr(connector_base, "KVConnectorTransferResults", None)
        if results_cls is None:
            raise RuntimeError("vLLM does not expose KVConnectorTransferResults")
        assert self.connector_worker is not None
        sending, receiving = self.connector_worker.get_finished(
            finished_req_ids,
            self._get_connector_metadata(),  # ty: ignore[invalid-argument-type]
            # New engines submit saves via wait_for_save, possibly after the
            # draft forward. A completion snapshot only accounts for them.
            submit_saves=False,
        )
        results = results_cls(
            finished_sending=set(sending or ()), finished_recving=set(receiving or ())
        )
        failed = self.connector_worker.get_failed_receives()
        if failed:
            failure_field = getattr(results, "failed_recving", None)
            finished = getattr(results, "finished_recving", None) or ()
            if failure_field is None or not failed.issubset(finished):
                raise RuntimeError(
                    "vLLM cannot report failed KV receives with their completions"
                )
            failure_field.update(failed)
        return results

    def build_connector_worker_meta(self) -> Optional[SavePinCompletions]:
        assert self.connector_worker is not None
        return self.connector_worker.build_connector_worker_meta()
