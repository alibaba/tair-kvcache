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
from kv_cache_manager.py_connector.vllm.vllm_common import (
    GroupMeta,
    StateGroupMeta,
    attn_kv_views,
    build_spec_groups,
    ensure_hybrid_supported,
    parse_groups,
    spec_name,
)

if typing.TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorTransferResults,
    )
    from vllm.forward_context import ForwardContext

    # vllm.attention no longer exists in vLLM >= 0.26; kept for the older
    # eras this connector supports.
    from vllm.attention import AttentionMetadata  # ty: ignore[unresolved-import]
    from vllm.v1.request import Request
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig

# Compatibility re-exports: tests and the e2e harness import these from
# v1_connector (their original home before the role split).
__all__ = [
    "TairKvCacheConnector",
    "attn_kv_views",
    "ensure_hybrid_supported",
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
        pp_size = vllm_config.parallel_config.pipeline_parallel_size
        if pp_size != 1 and not (
            extra_config.allow_pipeline_parallel
            and extra_config.transfer_backend_module_path
        ):
            raise NotImplementedError(
                f"TairKvCacheConnector: pipeline_parallel_size={pp_size} is not "
                "supported here: the write session, the coordinator world and the "
                "location spec names this class registers all assume a single "
                "pipeline stage, so the stock worker would hand several stages the "
                "same spec names and the same coordinator rank. This check is only "
                "waived for a deployment that brings its own rank space and data "
                "plane: set kv_connector_extra_config "
                '{"allow_pipeline_parallel": true, "transfer_backend_module_path": '
                '"<module with make_backend>"}, pin the coordinator address with '
                '"coordinator_host", and make every stage rank/spec-unique in its '
                "own connector."
            )
        if getattr(model_config, "use_mla", False):
            raise NotImplementedError(
                "MLA models are not supported by TairKvCacheConnector"
            )

        self._vllm_block_size = vllm_config.cache_config.block_size
        self._tp_size = vllm_config.parallel_config.tensor_parallel_size
        self._kv_dtype = get_kv_cache_torch_dtype(
            vllm_config.cache_config.cache_dtype, model_config.dtype
        )

        # Manager block size: attention KV is token-granular and can be re-blocked,
        # but mamba state exists once per scheduler block, so hybrid models must
        # keep manager block == scheduler block.
        manager_block_size = self._vllm_block_size
        # New-style groups carry per-layer specs and use whole-block pages.
        nightly_groups = any(
            hasattr(group, "kv_cache_specs")
            for group in kv_cache_config.kv_cache_groups
        )
        if nightly_groups:
            if kv_cache_config.kv_cache_layout != "BLNHC":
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
                    "Whole-page transfer requires speculative decoding and context parallelism disabled"
                )
            if extra_config.transfer_backend_module_path:
                raise NotImplementedError(
                    "Whole-page transfer requires the built-in staging backend"
                )
        else:
            from vllm.v1.kv_cache_interface import MambaSpec

            if extra_config.preferred_block_size and not any(
                isinstance(group.kv_cache_spec, MambaSpec)
                for group in kv_cache_config.kv_cache_groups
            ):
                manager_block_size = extra_config.preferred_block_size
        self._manager_block_size = manager_block_size
        self._group_metas = parse_groups(kv_cache_config, manager_block_size)
        if nightly_groups and (
            kv_cache_config.cache_hit_alignment_tokens not in (None, manager_block_size)
            or kv_cache_config.hash_block_size not in (None, manager_block_size)
        ):
            raise NotImplementedError(
                "Whole-page transfer requires cache hit and hash alignment at the manager block size"
            )
        self._whole_page_mode = nightly_groups
        self._has_state_groups = any(
            isinstance(meta, StateGroupMeta) for meta in self._group_metas
        )
        if self._has_state_groups:
            ensure_hybrid_supported(force=extra_config.force_hybrid_support)
        if extra_config.preferred_block_size not in (0, manager_block_size):
            logger.warning(
                "preferred_block_size=%d ignored: whole-block transfer requires %d tokens",
                extra_config.preferred_block_size,
                manager_block_size,
            )

        deployment = {
            "model_name": model_config.served_model_name,
            "dtype": str(self._kv_dtype)[6:],  # strip "torch."
            "use_mla": False,
            "tp_size": self._tp_size,
            "dp_size": vllm_config.parallel_config.data_parallel_size,
            "pp_size": vllm_config.parallel_config.pipeline_parallel_size,
        }
        logger.info("deployment: %s, groups: %s", deployment, self._group_metas)

        self._manager_client = KvCacheManagerClient.from_connector_config(
            extra_config.model_dump()
        )
        # One address for both roles: only rank 0 binds the coordinator, and
        # in a multi-host pipeline that rank runs where the override points.
        host_ip = extra_config.coordinator_host or get_ip()

        register_request = {
            "trace_id": "register_%s" % extra_config.instance_id,
            "instance_group": extra_config.instance_group,
            "instance_id": extra_config.instance_id,
            "model_deployment": deployment,
            "block_size": manager_block_size,
            "location_spec_infos": [
                {
                    "name": spec_name(rank, meta.group_idx, whole_page=nightly_groups),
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
                TpCoordinatorClient(host_ip, extra_config.coordinator_base_port),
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
                TpCoordinatorClient(host_ip, extra_config.coordinator_base_port),
                register_response,
            )

    def shutdown(self) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.shutdown()
        if self.connector_worker is not None:
            self.connector_worker.shutdown()
        self._manager_client.close()
        return None

    # ------------------------------------------------------------------ #
    # Scheduler hooks (called on the scheduler-role instance)
    # ------------------------------------------------------------------ #
    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        """Forward the optional page-lifetime seam, then retain base behavior."""
        if self.connector_scheduler is not None:
            self.connector_scheduler.bind_block_pool(gpu_block_pool)
        base_bind = getattr(super(), "bind_gpu_block_pool", None)
        if base_bind is not None:
            base_bind(gpu_block_pool)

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

    def handle_preemptions(self, kv_connector_metadata: Any) -> None:
        """Forward the source-page ownership fence to the worker role."""
        if self.connector_worker is not None:
            self.connector_worker.handle_preemptions(kv_connector_metadata)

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
        # See start_load_kv: the bound metadata is always our subclass.
        return self.connector_worker.get_finished(
            finished_req_ids,
            self._get_connector_metadata(),  # ty: ignore[invalid-argument-type]
        )

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> "KVConnectorTransferResults":
        if not self._whole_page_mode:
            return super().get_transfer_results(finished_req_ids)

        from vllm.distributed.kv_transfer.kv_connector.v1.base import (
            KVConnectorTransferResults,
        )

        finished_sending, finished_recving = self.get_finished(finished_req_ids)
        assert self.connector_worker is not None
        return KVConnectorTransferResults(
            finished_sending=set(finished_sending or ()),
            finished_recving=set(finished_recving or ()),
            failed_recving=self.connector_worker.failed_recving,
        )

    def get_block_ids_with_load_errors(self) -> set:
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()
