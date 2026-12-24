"""Shared vocabulary between the scheduler side and the worker side.

Everything here is role-agnostic: the data model both cores speak
(GroupMeta), the spec naming scheme shared with the manager
registration, the KV layout normalization, the hybrid capability gate and
the kv_cache_config parsing. The two cores (scheduler_core / worker_core)
and the thin connector shell (v1_connector) build on this module; nothing
here may import them.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import TYPE_CHECKING, Any, List, Optional

import torch

from vllm.v1 import kv_cache_interface
from vllm.v1.kv_cache_interface import MambaSpec

from kv_cache_manager.py_connector.common.logger import logger
from kv_cache_manager.py_connector.vllm.transfer_types import (
    KVLayout,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, MLAAttentionSpec

# Spec group names advertised at registration and used per key in
# start_write_cache. See build_spec_groups for the semantics.
#
# NOTE: the wire strings are frozen protocol: the manager keys on the
# "full" prefix (meta_searcher.cc) and its tests / the optimizer client
# emit these literals. Only the Python-side names below are free to move;
# "attn" reads as attention-only coverage, "full" as attention + every
# recurrent state group (the union, i.e. *all* specs).
ATTN_ONLY_SPEC_GROUP = "attn"
ALL_SPEC_GROUP = "full"


def spec_name(tp_rank: int, group_idx: int, *, whole_page: bool = False) -> str:
    """Location spec name for a TP/group shard and its byte format."""
    name = f"tp{tp_rank}_g{group_idx}"
    return f"{name}_blnhc_v1" if whole_page else name


def build_spec_groups(group_metas: List["GroupMeta"], tp_size: int) -> List[dict]:
    """LocationSpecGroups describing which specs a block may carry.

    Hybrid (mamba "align") models write a *sparse* set of recurrent states:
    vLLM materializes a state only at segment boundaries, so the interior
    manager blocks of a request have attention KV but no state. Declaring
    two groups lets ``start_write_cache`` say, per block, which specs that
    block will actually hold:

    * ``full`` -- *all* specs: attention KV + every recurrent state;
    * ``attn`` -- attention specs only (no state was materialized).

    The manager then stores exactly the advertised specs, reports the real
    per-block coverage in ``getCacheLocation``, and later lets a
    complementary write fill in a block's missing state specs.

    Full-attention models have nothing to be sparse about: they declare no
    groups at all, which keeps their requests byte-identical to before (and
    compatible with managers that predate spec groups).
    """
    state_groups = [m for m in group_metas if isinstance(m, StateGroupMeta)]
    if not state_groups:
        return []
    whole_page = any(isinstance(meta, PageGroupMeta) for meta in group_metas)
    attn_specs = sorted(
        spec_name(rank, meta.group_idx, whole_page=whole_page)
        for rank in range(tp_size)
        for meta in group_metas
        if isinstance(meta, AttentionGroupMeta)
    )
    all_specs = sorted(
        spec_name(rank, meta.group_idx, whole_page=whole_page)
        for rank in range(tp_size)
        for meta in group_metas
    )
    return [
        {"name": ATTN_ONLY_SPEC_GROUP, "spec_names": attn_specs},
        {"name": ALL_SPEC_GROUP, "spec_names": all_specs},
    ]


@dataclass(frozen=True)
class GroupMeta:
    """Static description of one kv_cache_group, derived from KVCacheConfig
    (see parse_groups). Available in both scheduler and worker roles (before
    tensors exist). Kind-specific subclasses carry the kind-specific sizing."""

    group_idx: int
    layer_names: List[str]
    # The group's block table granularity in tokens (spec.block_size).
    block_size: int
    # Bytes stored per manager block for the whole group.
    per_block_bytes: int


@dataclass(frozen=True)
class AttentionGroupMeta(GroupMeta):
    """FullAttentionSpec group: token-granular KV, re-blockable to the
    manager block size. Sizing derives from the *compact* page size (see
    parse_groups)."""


@dataclass(frozen=True)
class StateGroupMeta(GroupMeta):
    """MambaSpec group: one opaque state per block, verbatim byte copies.
    page_size_bytes is per layer; per_block_bytes = page_size_bytes * layers."""

    # Bytes per block per state layer (spec.page_size_bytes).
    page_size_bytes: int = 0


@dataclass(frozen=True)
class PageGroupMeta(AttentionGroupMeta):
    """Full-prefix pages in one block table, possibly with different layouts."""

    layer_page_bytes: tuple[int, ...]


def block_failure_group(
    group_metas: List[GroupMeta], num_block_tables: int
) -> Optional[AttentionGroupMeta]:
    """Identify the token-granular group recoverable by flat block IDs."""
    if num_block_tables != 1 or len(group_metas) != 1:
        return None
    group = group_metas[0]
    if (
        isinstance(group, AttentionGroupMeta)
        and not isinstance(group, PageGroupMeta)
        and group.group_idx == 0
    ):
        return group
    return None


def _has_envelope_fields(envelope: object, *names: str) -> bool:
    return (
        isinstance(envelope, type)
        and is_dataclass(envelope)
        and set(names) <= {field.name for field in fields(envelope)}
    )


def supports_request_load_failures() -> bool:
    """Check the public request-level transfer and scheduler output contract."""
    from vllm.distributed.kv_transfer.kv_connector.v1 import base
    from vllm.v1.outputs import KVConnectorOutput

    required = ("failed_recving", "finished_recving", "finished_sending")
    return (
        callable(getattr(base.KVConnectorBase_V1, "get_transfer_results", None))
        and _has_envelope_fields(
            getattr(base, "KVConnectorTransferResults", None), *required
        )
        and _has_envelope_fields(KVConnectorOutput, *required)
    )


def supports_block_load_failures() -> bool:
    """Check the legacy block-level reporting contract before admitting loads."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
    from vllm.v1.outputs import KVConnectorOutput

    return callable(
        getattr(KVConnectorBase_V1, "get_block_ids_with_load_errors", None)
    ) and _has_envelope_fields(
        KVConnectorOutput, "invalid_block_ids", "finished_recving", "finished_sending"
    )


def state_kv_view(
    cache: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    page_size_bytes: int,
) -> torch.Tensor:
    """View state pages as bytes, preserving layer offsets and block strides.

    Older vLLM supplies typed conv/SSM views sharing storage. Current vLLM
    supplies a per-layer [B, 1, 1, C] byte view into a shared allocation;
    C excludes page padding, and consecutive blocks need not be contiguous.

    Invalid layouts raise before set_ can resize the shared storage. Checks
    are explicit so the same safety contract applies under Python -O.
    """
    if not isinstance(page_size_bytes, int):
        raise TypeError(f"state page size must be an integer, got {page_size_bytes!r}")
    if page_size_bytes <= 0:
        raise ValueError(f"state page size must be positive, got {page_size_bytes}")
    byte_cache = isinstance(cache, torch.Tensor)
    if isinstance(cache, torch.Tensor):
        states = (cache,)
    elif isinstance(cache, (list, tuple)) and cache:
        states = cache
    else:
        raise TypeError(
            "state cache must be a byte tensor or a nonempty sequence of state tensors"
        )

    for index, state in enumerate(states):
        if not isinstance(state, torch.Tensor):
            raise TypeError(f"state component {index} must be a tensor")
        if state.layout != torch.strided or state.device.type == "meta":
            raise ValueError(
                f"state component {index} must have materialized strided storage"
            )
        if state.dim() == 0:
            raise ValueError(f"state component {index} must have a block dimension")

    first = states[0]
    if byte_cache:
        if first.dtype not in (torch.int8, torch.uint8):
            raise ValueError(f"state cache must be a byte tensor, got {first.dtype}")
        if first.dim() != 4 or first.shape[1:3] != (1, 1):
            raise ValueError(
                f"state cache must have shape [B, 1, 1, C], got {tuple(first.shape)}"
            )
        if first.stride(-1) != 1 or not 0 < first.shape[-1] <= page_size_bytes:
            raise ValueError(
                f"state content must be contiguous and fit page {page_size_bytes}: "
                f"shape={tuple(first.shape)}, stride={first.stride()}"
            )

    storage = first.untyped_storage()
    num_blocks = first.shape[0]
    if num_blocks <= 0:
        raise ValueError(
            f"state cache must have a positive block count, got {num_blocks}"
        )
    offset = first.storage_offset() * first.element_size()
    block_stride = first.stride(0) * first.element_size()
    if block_stride < page_size_bytes:
        raise ValueError(
            f"state block stride {block_stride} < page size {page_size_bytes}"
        )
    for index, state in enumerate(states):
        if (
            state.device != first.device
            or state.untyped_storage().data_ptr() != storage.data_ptr()
        ):
            raise ValueError(
                f"state component {index}: state tensors do not share storage"
            )
        if (
            state.shape[0] != num_blocks
            or state.stride(0) * state.element_size() != block_stride
        ):
            raise ValueError(
                f"state component {index} must share block count {num_blocks} "
                f"and byte stride {block_stride}"
            )
        # Bound the full strided extent, not merely the starting address or
        # numel: gaps between dimensions are part of the physical page.
        state_offset = state.storage_offset() * state.element_size()
        span_elements = 0
        if state.numel():
            span_elements = 1 + sum(
                (size - 1) * stride
                for size, stride in zip(state.shape[1:], state.stride()[1:])
            )
        state_end = state_offset + span_elements * state.element_size()
        if state_offset < offset or state_end > offset + page_size_bytes:
            raise ValueError(
                f"state component {index} byte range [{state_offset}, {state_end}) "
                f"lies outside page [{offset}, {offset + page_size_bytes})"
            )
    end = offset + (num_blocks - 1) * block_stride + page_size_bytes
    if storage.nbytes() < end:
        raise ValueError(f"state storage {storage.nbytes()} < required end {end}")
    return torch.empty(0, dtype=torch.uint8, device=first.device).set_(
        storage, offset, (num_blocks, page_size_bytes), (block_stride, 1)
    )


def _check_mla_supported(idx: int, spec: "MLAAttentionSpec") -> None:
    """Gate the MLA latent-cache variants to the token-granular ones.

    A plain MLAAttentionSpec stores one latent vector per token
    (kv_lora_rank + qk_rope_head_dim, num_kv_heads == 1), so the
    token-granular transfer path (per-token sizing, slot-mapped gather /
    scatter) works unchanged. The variants below look superficially
    transferable but are not, and each breaks a different assumption:

    * compress_ratio > 1 (DeepSeek V4): one stored row covers multiple
      tokens -- there is no per-token slot to gather;
    * cache_dtype_str "fp8_ds_mla" (DeepSeek V3.2/V4): a custom packed
      byte layout (e.g. 656 B/token) whose per-token byte size is not
      head_size * dtype_size;
    * any kv quantization: per-token-head scales live outside the paged
      tensor (or are packed into it), so a verbatim byte round trip loses
      them and a load would decode garbage.
    """
    if getattr(spec, "compress_ratio", 1) != 1:
        raise NotImplementedError(
            f"group {idx}: MLAAttentionSpec compress_ratio="
            f"{spec.compress_ratio} stores one latent row per "
            f"{spec.compress_ratio} tokens; compressed MLA KV is not "
            f"supported by TairKvCacheConnector"
        )
    if getattr(spec, "cache_dtype_str", None) in ("fp8_ds_mla", "nvfp4_ds_mla"):
        raise NotImplementedError(
            f"group {idx}: MLAAttentionSpec cache_dtype_str={spec.cache_dtype_str} is a "
            f"custom packed layout; it is not yet supported by "
            f"TairKvCacheConnector"
        )
    if getattr(spec, "kv_quant_mode", None):
        raise NotImplementedError(
            f"group {idx}: MLAAttentionSpec kv_quant_mode={spec.kv_quant_mode} "
            f"carries scales outside the paged tensor (or packed into it); "
            f"quantized MLA KV caches are not supported by "
            f"TairKvCacheConnector"
        )


def attention_page_view(
    cache: torch.Tensor, page_bytes: int, block_count: Optional[int] = None
) -> torch.Tensor:
    """Alias a dense [B, H, N, C] view as compact byte pages."""
    if cache.ndim != 4 or cache.shape[0] <= 0:
        raise ValueError(f"expected [B, H, N, C] page view, got {cache.shape}")
    if block_count is not None and cache.shape[0] != block_count:
        raise ValueError(f"expected {block_count} unsplit pages, got {cache.shape[0]}")
    size = 1
    for stride, dim in sorted(zip(cache.stride()[1:], cache.shape[1:])):
        if dim == 1:
            continue
        if stride != size or dim <= 0:
            raise ValueError(
                f"cache page is not dense: {cache.shape}, {cache.stride()}"
            )
        size *= dim
    itemsize = cache.element_size()
    block_stride = cache.stride(0) * itemsize
    offset = cache.storage_offset() * itemsize
    num_blocks = cache.shape[0]
    storage = cache.untyped_storage()
    if (
        size * itemsize != page_bytes
        or block_stride < page_bytes
        or offset + (num_blocks - 1) * block_stride + page_bytes > storage.nbytes()
    ):
        raise ValueError(f"cache does not match its {page_bytes}-byte pages")
    return torch.empty(0, dtype=torch.uint8, device=cache.device).set_(
        storage, offset, (num_blocks, page_bytes), (block_stride, 1)
    )


def _parse_layer_groups(
    groups: Sequence[Any], manager_block_size: int
) -> List[GroupMeta]:
    """Translate vLLM's per-layer specs and public prefix-cache policy."""
    from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

    transferable = [
        (idx, group) for idx, group in enumerate(groups) if group.enable_kv_transfer
    ]
    # Use the token path for a uniform single table of ordinary attention or
    # MLA. Other plans stage complete pages from the engine's live block tables.
    token_granular = False
    if len(transferable) == len(groups) == 1:
        specs = tuple(transferable[0][1].kv_cache_specs.values())
        token_granular = (
            bool(specs)
            and type(specs[0]) in (AttentionSpec, MLAAttentionSpec)
            and all(spec == specs[0] for spec in specs)
        )

    metas: List[GroupMeta] = []
    for idx, group in transferable:
        specs = group.kv_cache_specs
        if (
            not specs
            or group.host_resident
            or not group.prefix_cacheable
            or (not token_granular and group.block_size != manager_block_size)
            or any(spec.block_size != group.block_size for spec in specs.values())
        ):
            raise NotImplementedError(
                f"group {idx}: expected full-prefix device pages at a supported block size"
            )
        sizes = tuple(spec.real_page_size_bytes for spec in specs.values())
        if all(isinstance(spec, MambaSpec) for spec in specs.values()):
            if len(set(sizes)) != 1:
                raise NotImplementedError(f"group {idx}: unequal recurrent state pages")
            metas.append(
                StateGroupMeta(idx, list(specs), group.block_size, sum(sizes), sizes[0])
            )
        elif (
            group.sliding_window_reach is None
            and not group.prefix_replay_tokens
            and all(
                type(spec) in (AttentionSpec, MLAAttentionSpec)
                and spec.tokens_per_state == 1
                and spec.cache_role is None
                and not spec.kv_quant_mode
                for spec in specs.values()
            )
        ):
            for spec in specs.values():
                if isinstance(spec, MLAAttentionSpec):
                    _check_mla_supported(idx, spec)
            if token_granular:
                metas.append(
                    AttentionGroupMeta(
                        idx,
                        list(specs),
                        group.block_size,
                        sum(sizes) // group.block_size * manager_block_size,
                    )
                )
            else:
                metas.append(
                    PageGroupMeta(idx, list(specs), group.block_size, sum(sizes), sizes)
                )
        else:
            raise NotImplementedError(
                f"group {idx}: unsupported full-prefix specs "
                f"{[type(spec).__name__ for spec in specs.values()]}"
            )
    if not any(isinstance(meta, AttentionGroupMeta) for meta in metas):
        raise NotImplementedError("no transferable full attention KV cache groups")
    return metas


def parse_groups(
    kv_cache_config: "KVCacheConfig", manager_block_size: int
) -> List[GroupMeta]:
    """Derive transfer metadata from the engine's group and layer specs."""
    groups = kv_cache_config.kv_cache_groups
    layer_group = getattr(kv_cache_interface, "KVCacheGroup", None)
    if groups and layer_group is not None and isinstance(groups[0], layer_group):
        return _parse_layer_groups(groups, manager_block_size)
    return _parse_legacy_groups(kv_cache_config, manager_block_size)


def _parse_legacy_groups(
    kv_cache_config: "KVCacheConfig", manager_block_size: int
) -> List[GroupMeta]:
    """Derive the transferable GroupMeta list from vLLM's KVCacheConfig
    (https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/v1/kv_cache_interface.py#L952:
    kv_cache_groups holds one KVCacheGroupSpec per block table, each with its
    kv_cache_spec -- FullAttentionSpec at L227, MambaSpec at L690)."""
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    full_attention_spec = getattr(kv_cache_interface, "FullAttentionSpec", ())

    metas = []
    for idx, group in enumerate(kv_cache_config.kv_cache_groups):
        if getattr(group, "is_eagle_group", False):
            logger.warning(
                "skip eagle group %d (%d layers)", idx, len(group.layer_names)
            )
            continue
        spec = group.kv_cache_spec
        if isinstance(spec, MambaSpec):
            metas.append(
                StateGroupMeta(
                    group_idx=idx,
                    layer_names=list(group.layer_names),
                    block_size=spec.block_size,
                    per_block_bytes=spec.page_size_bytes * len(group.layer_names),
                    page_size_bytes=spec.page_size_bytes,
                )
            )
        elif isinstance(spec, full_attention_spec):
            if isinstance(spec, MLAAttentionSpec):
                _check_mla_supported(idx, spec)
            # FullAttentionSpec doubles as the merged spec of hybrid
            # SWA/chunked-attention models (vLLM merges window layers into
            # it, keeping sliding_window/attention_chunk_size set). Those
            # blocks hold windowed KV, not the full prefix -- publishing
            # them as prefix caches would corrupt reuse. Refuse explicitly.
            for window_field in ("sliding_window", "attention_chunk_size"):
                if getattr(spec, window_field, None) is not None:
                    raise NotImplementedError(
                        f"group {idx}: FullAttentionSpec has {window_field}="
                        f"{getattr(spec, window_field)}; sliding-window / "
                        f"chunked attention KV is not full-prefix and is "
                        f"not yet supported by TairKvCacheConnector"
                    )
            # Attention KV is token-granular; scale from the spec's page size
            # to the manager block size. Use the *compact* page size:
            # spec.page_size_bytes returns page_size_padded when set, which
            # includes an allocation-alignment gap the gather kernel never
            # copies -- sizing locations/staging buffers with it would break
            # the staging view() and waste storage. real_page_size_bytes is
            # exactly the raw KV bytes (2 * block * heads * head_dim * dtype).
            compact_page_bytes = getattr(spec, "real_page_size_bytes", None)
            if compact_page_bytes is None:
                if getattr(spec, "page_size_padded", None) is not None:
                    raise NotImplementedError(
                        f"group {idx}: page_size_padded="
                        f"{spec.page_size_padded} but this vLLM exposes no "
                        f"real_page_size_bytes to recover the compact page "
                        f"size; padded attention layouts are unsupported here"
                    )
                compact_page_bytes = spec.page_size_bytes
            per_token_bytes = compact_page_bytes // spec.block_size
            metas.append(
                AttentionGroupMeta(
                    group_idx=idx,
                    layer_names=list(group.layer_names),
                    block_size=spec.block_size,
                    per_block_bytes=per_token_bytes
                    * manager_block_size
                    * len(group.layer_names),
                )
            )
        else:
            raise NotImplementedError(
                f"Unsupported kv cache spec {type(spec).__name__} in group {idx}"
            )
    if not metas:
        # Every group was skipped (all-EAGLE config or an empty group list):
        # nothing to transfer, refuse explicitly instead of asserting.
        raise NotImplementedError("no usable kv cache groups (all groups skipped?)")
    if not any(isinstance(m, AttentionGroupMeta) for m in metas):
        # Pure-mamba / attention-free models have no attention KV to
        # transfer; the register_kv_caches path would fail obscurely later
        # (it requires an attention layer tensor). Refuse before init.
        raise NotImplementedError(
            "pure-mamba / attention-free models are not supported: "
            "TairKvCacheConnector transfers full-attention or hybrid "
            "(attention + mamba) KV caches only"
        )
    return metas


def attn_kv_views(ref: torch.Tensor) -> tuple:
    """Normalize one attention layer's paged KV cache into per-pointer views.

    vLLM's flash_attn backend changed ``get_kv_cache_shape`` twice; the three
    layouts (see KVLayout for the per-version source links) are detected from
    the tensor shape itself (never from version strings):

    * 3-D ``(num_blocks, block, head_size)`` -- MLA latent cache
      (``num_kv_heads == 1``: one latent vector per token, no K/V split).
      One transfer pointer per layer.
    * 4-D ``(num_blocks, H, block, 2*D)``  -- K/V packed into the content dim
      (vLLM >= 0.26.0). One transfer pointer per layer.
    * 5-D ``(num_blocks, 2, block, H, D)`` -- N-first split K/V
      (vLLM 0.23.0 - 0.25.x). Two pointers per layer: ``t[:, 0]`` / ``t[:, 1]``.
    * 5-D ``(2, num_blocks, block, H, D)`` -- KV-first split K/V
      (vLLM <= 0.22.1). Two pointers per layer: ``t[0]`` / ``t[1]``.

    Returns ``(views, layout)``. Every view has the logical shape
    ``(num_blocks, kernel_block_size, heads, content_dim)`` matching the NHD
    memory order, so all downstream math (per-token dim, token-major check,
    block stride, data_ptr) is layout-independent -- the layout travels along
    only for traceability. Unrecognized layouts raise.
    """
    if ref.dim() == 3:
        # MLA: (num_blocks, block, head_size) is already token-major with a
        # single implicit head; unsqueeze gives the shared (n, b, 1, d) shape
        # without copying. Padded MLA pages (block stride != b*d) flow through
        # the same strided path as the split layouts.
        return [ref.unsqueeze(2)], KVLayout.MLA_3D
    if ref.dim() == 4:
        # Packed content dim; permute to token-major logical order. The permuted
        # view shares storage, data_ptr() is the storage base.
        return [ref.permute(0, 2, 1, 3)], KVLayout.PACKED_4D
    if ref.dim() == 5:
        kv_first = ref.shape[0] == 2
        n_first = ref.shape[1] == 2
        if kv_first and n_first:
            raise NotImplementedError(
                f"ambiguous kv layout {tuple(ref.shape)}: cannot tell the K/V "
                f"dim from a num_blocks dim of size 2"
            )
        if kv_first:
            return [ref[0], ref[1]], KVLayout.SPLIT_KV_5D_KV_FIRST
        if n_first:
            return [ref[:, 0], ref[:, 1]], KVLayout.SPLIT_KV_5D_N_FIRST
    raise NotImplementedError(
        f"unrecognized kv cache layout {tuple(ref.shape)}; expected the packed "
        f"4-D (vllm >= 0.26.0) or one of the split K/V 5-D layouts "
        f"(vllm <= 0.25.x)"
    )
