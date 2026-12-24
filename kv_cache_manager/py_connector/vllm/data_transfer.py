"""Per-group KV cache transfer between vLLM's paged cache and KVCM storage.

Each ``TransferGroup`` is an independent transfer unit:

* Attention groups store token-granular KV; a manager block is gathered/scattered
  through the strided Triton kernel (``batch_gather_scatter_helper``) which handles
  both the contiguous full-attention layout and the block-strided hybrid layout.
* Mamba/linear/gdn groups store per-block opaque state; a manager block maps to a
  single logical block whose raw bytes are copied verbatim.

The transport itself is layout-agnostic and **zero-VRAM**: for every manager
block we hand the SDK a ``BlockBuffer`` (a pinned CPU region) and the block's
remote URI. Save gathers HBM -> pinned host directly and ``SaveKvCaches``;
load ``LoadKvCaches`` -> pinned host, then scatters pinned -> HBM directly.
The gather/scatter kernel addresses host pinned memory over PCIe (UVA
zero-copy), and state-group copies use plain ``copy_`` between the GPU tensors
and the pinned slices -- no device-side staging buffer exists anywhere on the
data path, so the connector competes with the engine for exactly zero HBM.
"""

import threading
import time
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Set, Tuple

import torch

# kvcm_py_client is the compiled pybind11 client; it ships no type stubs.
from kv_cache_manager.client.pybind import kvcm_py_client  # ty: ignore[unresolved-import]

from kv_cache_manager.py_connector.common.tp_coordinator import (
    CoordinateMsgSerializer,
    TpCoordinatorClient,
    CoordinateMessage,
    SendBlockFinishedEvent,
    LoadBlockFinishedEvent,
)
from kv_cache_manager.py_connector.common.logger import logger
from kv_cache_manager.py_connector.vllm.config import TairKvCacheConnectorExtraConfig
from kv_cache_manager.py_connector.vllm.metadata import deadline_reached
from kv_cache_manager.py_connector.vllm.transfer_types import (
    AttentionTransferGroup,
    KVCacheInfo,
    PageTransferGroup,
    StateTransferGroup,
    TransferGroup,
)
from kv_cache_manager.py_connector.kernel import batch_gather_scatter_helper


def _get_device_module(device: Optional[torch.device] = None) -> Any:
    """Return the torch device module matching the runtime device."""
    if device is not None and hasattr(torch, "get_device_module"):
        return torch.get_device_module(device)
    try:
        if hasattr(torch, "musa") and torch.musa.is_available():
            import torch_musa  # noqa: F401

            return torch.musa
    except Exception:
        pass
    return torch.cuda


# The SDK takes raw addresses and does not retain the backing tensor. Without
# a completion proof, even connector shutdown cannot safely release either
# owner. Keep one pair per affected pool until the worker process exits.
_pending_sdk_owners: List[Tuple[torch.Tensor, Any]] = []


class DeviceTransferError(RuntimeError):
    """Device access could not be confirmed to have ended."""


_failed_device_owners: List["DataTransferManager"] = []
_device_failure_lock = threading.Lock()


class _StagingPool:
    """Bounded, pre-allocated *pinned host* slots for one TransferGroup.

    Save and load share one pool. The slots are both the SDK's I/O buffers
    and the kernel's gather/scatter target: the strided kernel and plain
    ``copy_`` read/write host pinned memory directly over PCIe (UVA
    zero-copy), so the pool needs no device-side mirror and the connector
    reserves zero HBM. Waits for contiguous runs provide backpressure and
    stop at the supplied transfer deadline. Whole-page saves reserve slots
    without waiting because they stage live device pages within the step.

    Only successful or explicitly buffer-safe transfers return their slots.
    A batch that may still be in use is permanently removed from circulation.
    """

    def __init__(
        self,
        device: torch.device,
        per_block_bytes: int,
        max_blocks: int,
        spec_name: str = "",
    ) -> None:
        if max_blocks <= 0:
            raise ValueError("staging pool must have at least one block slot")
        self.block_bytes = per_block_bytes
        self.max_blocks = max_blocks
        self._spec_name = spec_name
        self._no_contiguous_slots = 0
        self._cond = threading.Condition()
        total = max_blocks * per_block_bytes
        # Pinned host memory needs a CUDA context; on other devices (tests,
        # CPU-only runs) fall back to pageable memory.
        self._cpu = torch.empty(
            total, dtype=torch.uint8, device="cpu", pin_memory=(device.type == "cuda")
        )
        # Free runs as [start, start+len) block ranges, kept sorted by start.
        self._runs = [[0, max_blocks]]
        self._quarantined: Dict[int, int] = {}
        self._device_failed = False
        self._max_reusable_run = max_blocks

    def _take_run(self, n: int) -> Optional[int]:
        for i, (start, length) in enumerate(self._runs):
            if length >= n:
                if length == n:
                    self._runs.pop(i)
                else:
                    self._runs[i] = [start + n, length - n]
                return start
        return None

    def _validate_count(self, n: int) -> None:
        if not 0 < n <= self.max_blocks:
            raise ValueError(
                f"staging task of {n} blocks exceeds valid range 1..{self.max_blocks}"
            )

    def _record_no_contiguous_slots(self, n: int) -> None:
        self._no_contiguous_slots += 1
        misses = self._no_contiguous_slots
        if misses & (misses - 1) == 0:
            logger.warning(
                "staging pool %s: no contiguous slots (requested=%d capacity=%d misses=%d)",
                self._spec_name,
                n,
                self.max_blocks,
                misses,
            )

    def acquire(self, n: int, *, deadline: Optional[float] = None) -> Optional[int]:
        """Wait for a contiguous run until the optional monotonic deadline."""
        self._validate_count(n)
        with self._cond:
            waited = False
            while True:
                self._check_device_access()
                remaining = (
                    deadline - time.monotonic() if deadline is not None else None
                )
                if remaining is not None and remaining <= 0:
                    if waited:
                        self._record_no_contiguous_slots(n)
                    return None
                start = self._take_run(n)
                if start is not None:
                    return start
                if n > self._max_reusable_run:
                    raise RuntimeError("staging quarantine prevents a contiguous batch")
                waited = True
                self._cond.wait(
                    timeout=min(remaining, threading.TIMEOUT_MAX)
                    if remaining is not None
                    else None
                )

    def try_acquire(self, n: int) -> Optional[int]:
        """Reserve a contiguous run without waiting for an outstanding I/O."""
        self._validate_count(n)
        with self._cond:
            self._check_device_access()
            start = self._take_run(n)
            if start is None:
                self._record_no_contiguous_slots(n)
            return start

    def quarantine(self, start: int, n: int, client: Any) -> None:
        """Keep an SDK-owned batch reserved and wake impossible waiters."""
        with self._cond:
            if not self._quarantined:
                _pending_sdk_owners.append((self._cpu, client))
            self._quarantined[start] = n
            # Count in-flight but reusable slots as available here. Only a
            # permanent gap should make an otherwise valid waiter give up.
            end = largest = 0
            for offset, length in sorted(self._quarantined.items()):
                largest = max(largest, offset - end)
                end = offset + length
            self._max_reusable_run = max(largest, self.max_blocks - end)
            self._cond.notify_all()
        logger.error(
            "quarantined %d staging slots after unconfirmed SDK completion; "
            "restart the worker to recover capacity",
            n,
        )

    def stop_device_access(self) -> None:
        with self._cond:
            self._device_failed = True
            self._cond.notify_all()

    def _check_device_access(self) -> None:
        if self._device_failed:
            raise DeviceTransferError(
                "staging disabled after unconfirmed device access"
            )

    def release(self, start: int, n: int) -> None:
        with self._cond:
            if self._device_failed or start in self._quarantined:
                return
            pos, run = 0, [start, n]
            for pos, (s, _len) in enumerate(self._runs):
                if s > start:
                    break
            else:
                pos = len(self._runs)
            self._runs.insert(pos, run)
            # Merge with the neighbours the release just glued together.
            merged = []
            for s, l in self._runs:
                if merged and merged[-1][0] + merged[-1][1] == s:
                    merged[-1][1] += l
                else:
                    merged.append([s, l])
            self._runs = merged
            self._cond.notify_all()

    def cpu_view(self, start: int, n: int) -> torch.Tensor:
        b = self.block_bytes
        return self._cpu[start * b : (start + n) * b]


class MultiResult:
    """Collect the per-block success flags of several async tasks and fire a
    callback once every task has reported. Each result is a list[bool] aligned
    with the manager blocks the task handled (in submission order)."""

    def __init__(self, size: int, callback: Callable[[List[Any]], None]) -> None:
        self._size = size
        self._results: List[Optional[Sequence[Any]]] = [None] * size
        self._lock = threading.Lock()
        self._finished_num = 0
        self._callback = callback

    def submit_result(self, idx: int, result: Sequence[Any]) -> None:
        with self._lock:
            assert self._results[idx] is None
            self._results[idx] = result
            self._finished_num += 1
            if self._finished_num == self._size:
                # Flatten in submission order. Every slot is filled by the
                # count check (submission asserts the slot was None), so the
                # per-part guard only documents the invariant for readers.
                flat = []
                for part in self._results:
                    assert part is not None
                    flat.extend(part)
                self._callback(flat)


def _effective_pool_blocks(
    configured: int, need: int, block_bytes: int, max_bytes: int
) -> int:
    """Blocks per staging-pool group under the per-group pinned-RAM ceiling.

    min(configured, max_bytes // block_bytes), floored at one full task
    batch: a task stages its whole batch contiguously, so the pool can never
    be smaller than the batch -- even when the byte cap alone would say so
    (the caller warns in that case). Pure so the sizing contract is
    unit-pinnable.
    """
    by_bytes = max_bytes // block_bytes if block_bytes > 0 else configured
    return max(need, min(configured, by_bytes))


class DataTransferManager:
    _device_error: Optional[BaseException] = None

    def __init__(
        self,
        kvcache_info: KVCacheInfo,
        manager_block_size: int,
        transfer_client: Any,
        coordinator_client: TpCoordinatorClient,
        extra_config: TairKvCacheConnectorExtraConfig,
        *,
        kv_caches: Dict[str, Any],
    ) -> None:
        # Attention transfer groups hold raw page addresses. Retain their tensors
        # along with the host staging buffers and streams after a device fault.
        self._kv_caches = kv_caches
        self._info = kvcache_info
        self._manager_block_size = manager_block_size
        self._transfer_client = transfer_client
        self._coordinator_client = coordinator_client
        self._extra_config = extra_config
        self._device = kvcache_info.device
        self._device_mod = _get_device_module(self._device)
        self._save_stream = self._device_mod.Stream()
        self._load_stream = self._device_mod.Stream()

        pool_blocks = extra_config.staging_pool_blocks
        need = max(extra_config.block_per_save_task, extra_config.block_per_load_task)
        if pool_blocks < need:
            raise ValueError(
                f"staging_pool_blocks={pool_blocks} is smaller than the "
                f"largest task batch ({need}); one task stages its whole "
                f"batch contiguously, so the pool must cover it -- raise "
                f"staging_pool_blocks or shrink block_per_save_task/"
                f"block_per_load_task"
            )
        # One pool per group: block shapes differ between attention and state
        # groups. The pool is pinned host memory only -- the kernel reaches it
        # over PCIe -- so the connector's device-memory footprint is zero.
        # The byte cap keeps the configured block count honest for groups
        # with large blocks (hybrid state/attention blocks are ~17.3 MiB vs
        # ~0.875 MiB for full attention): the same count would otherwise pin
        # ~17 GiB of host RAM per group and engine start dies in the pinned
        # allocator.
        self._pools = {}
        for g in kvcache_info.groups:
            blocks = _effective_pool_blocks(
                pool_blocks,
                need,
                g.per_block_bytes,
                extra_config.staging_pool_max_bytes_per_group,
            )
            if blocks < pool_blocks:
                logger.warning(
                    "staging pool %s: %d blocks x %d bytes would pin "
                    "%.1f GiB; capped to %d blocks (%.1f MiB) by "
                    "staging_pool_max_bytes_per_group=%d",
                    g.spec_name,
                    pool_blocks,
                    g.per_block_bytes,
                    pool_blocks * g.per_block_bytes / 2**30,
                    blocks,
                    blocks * g.per_block_bytes / 2**20,
                    extra_config.staging_pool_max_bytes_per_group,
                )
            self._pools[g.spec_name] = _StagingPool(
                self._device, g.per_block_bytes, blocks, g.spec_name
            )
        for name, pool in self._pools.items():
            logger.info(
                "staging pool %s: %d blocks x %d bytes (pinned %.1f MiB, GPU 0)",
                name,
                pool.max_blocks,
                pool.block_bytes,
                pool.max_blocks * pool.block_bytes / 2**20,
            )

        def _init_worker() -> None:
            self._device_mod.set_device(self._device)

        self._io_progress = threading.Condition()
        self._io_inflight = 0
        self._io_executor = ThreadPoolExecutor(
            max_workers=32, thread_name_prefix="kvcm_io_", initializer=_init_worker
        )

    def shutdown(self, on_progress: Optional[Callable[[], None]] = None) -> None:
        if on_progress is not None:
            self._io_executor.shutdown(wait=False)
            while True:
                with self._io_progress:
                    pending = self._io_inflight
                    if not pending:
                        break
                on_progress()
                with self._io_progress:
                    self._io_progress.wait_for(
                        lambda: self._io_inflight < pending, timeout=0.5
                    )
        self._io_executor.shutdown()
        self.raise_if_device_failed()

    def raise_if_device_failed(self) -> None:
        if self._device_error is not None:
            raise DeviceTransferError(
                "could not prove that KV device access ended"
            ) from self._device_error

    @contextmanager
    def _confirm_stream_completion(self, stream: Any) -> Generator[None, None, None]:
        self.raise_if_device_failed()
        try:
            yield
        except BaseException:
            try:
                stream.synchronize()
            except BaseException as exc:
                with _device_failure_lock:
                    if self._device_error is None:
                        self._device_error = exc
                        _failed_device_owners.append(self)
                        for pool in self._pools.values():
                            pool.stop_device_access()
                        logger.exception(
                            "KV device synchronization failed; retaining staging and cache owners"
                        )
                self.raise_if_device_failed()
            raise

    def _io_task_done(self, future: Future) -> None:
        with self._io_progress:
            self._io_inflight -= 1
            self._io_progress.notify()

    def submit_task(
        self, func: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Future:
        self.raise_if_device_failed()
        with self._io_progress:
            future = self._io_executor.submit(func, *args, **kwargs)
            self._io_inflight += 1
        future.add_done_callback(self._io_task_done)
        return future

    # ------------------------------------------------------------------ #
    # BlockBuffer helper
    # ------------------------------------------------------------------ #
    @staticmethod
    def _make_block_buffers(
        base_ptr: int, per_block_bytes: int, count: int
    ) -> List[kvcm_py_client.BlockBuffer]:
        buffers = []
        for i in range(count):
            buf = kvcm_py_client.BlockBuffer()
            iov = kvcm_py_client.Iov()
            iov.type = kvcm_py_client.MemoryType.CPU
            iov.base = base_ptr + i * per_block_bytes
            iov.size = per_block_bytes
            iov.ignore = False
            buf.iovs = [iov]
            buffers.append(buf)
        return buffers

    @staticmethod
    def _copy_pages(
        group: PageTransferGroup,
        buffer: torch.Tensor,
        block_ids: List[int],
        valid: List[int],
        *,
        load: bool,
    ) -> None:
        for packed_idx, block_idx in enumerate(valid):
            offset = packed_idx * group.per_block_bytes
            for layer in group.block_view_tensors:
                page = layer[block_ids[block_idx]]
                host = buffer[offset : offset + page.numel()]
                if load:
                    page.copy_(host, non_blocking=True)
                else:
                    host.copy_(page, non_blocking=True)
                offset += page.numel()

    # ------------------------------------------------------------------ #
    # Save
    # ------------------------------------------------------------------ #
    def save_task(
        self,
        multi_result: MultiResult,
        task_idx: int,
        group: TransferGroup,
        remote_uris: List[Optional[str]],
        block_token_indices: Optional[List[List[int]]],
        block_ids: Optional[List[int]],
        ready_event: Any,
        *,
        deadline: Optional[float] = None,
    ) -> None:
        """Gather one group's manager blocks from HBM and save them.

        block_token_indices: attention -> list[list[int]] flat token slots per block.
        block_ids:           state     -> list[int] block id per manager block.
        remote_uris:         positionally aligned with the manager blocks; None
                             where the manager allocated no location for this
                             group's spec (see ``_spec_groups``).

        A block is reported successful only when its data was actually written.
        Where a state group has no state (vLLM's null block in mamba "align"
        mode) the manager was already told so at start_write_cache time -- the
        block simply carries no spec for this group -- so nothing is written and
        nothing is claimed: the block is *excluded* from this group's verdict
        rather than reported as a success.
        """
        n = len(remote_uris)
        # Single exit: whatever happens below, the task reports, otherwise the
        # MultiResult callback never fires (submit_task drops the future, so an
        # escaping exception is silently swallowed) and the save session hangs.
        ok_mask = [False] * n
        try:
            # Three dispositions per block: abstain (this group holds no data
            # for it by design), transfer, or fail outright.
            skipped, failed = self._save_dispositions(group, remote_uris, block_ids, n)
            valid = [i for i in range(n) if i not in skipped and i not in failed]
            ok_mask = [None if i in skipped else False for i in range(n)]
            if valid:
                self._save_valid_blocks(
                    group,
                    remote_uris,
                    block_token_indices,
                    block_ids,
                    ready_event,
                    valid,
                    ok_mask,
                    deadline,
                )
        except DeviceTransferError:
            raise
        except Exception:
            # Fail the whole task: partially transferred blocks are unknown, so
            # report conservatively -- never publish a block we cannot vouch
            # for (abstentions included; that only costs hit rate, not truth).
            logger.exception(
                "save task crashed group=%s blocks=%d, failing them all",
                group.spec_name,
                n,
            )
            ok_mask = [False] * n
        self.raise_if_device_failed()
        multi_result.submit_result(task_idx, ok_mask)

    def _save_dispositions(
        self,
        group: TransferGroup,
        remote_uris: List[Optional[str]],
        block_ids: Optional[List[int]],
        n: int,
    ) -> Tuple[Set[int], Set[int]]:
        """Split the task's blocks into (abstained, failed); the rest transfer.

        A state group abstains for a manager block exactly when vLLM's block
        table points at the null block *and* the manager allocated no URI for
        the group's spec. The two must agree, because the scheduler derived the
        announced spec coverage from that very block table. Either disagreement
        fails the block:

        * location but no state -- writing the null block's bytes would publish
          a state the model never produced;
        * state but no location -- the state cannot be published at all.

        Attention KV is never sparse, so a missing location simply fails.
        """
        if not isinstance(group, StateTransferGroup):
            failed = {i for i in range(n) if remote_uris[i] is None}
            if failed:
                logger.warning(
                    "save group %s: %d/%d attention blocks have no "
                    "location, failing them",
                    group.spec_name,
                    len(failed),
                    n,
                )
            return set(), failed
        skipped, failed = set(), set()
        for i in range(n):
            is_null = block_ids[i] == 0  # ty: ignore[not-subscriptable]
            has_uri = remote_uris[i] is not None
            if is_null and not has_uri:
                skipped.add(i)
            elif is_null:
                failed.add(i)
                logger.warning(
                    "save group %s: block %d has a location but no "
                    "materialized state; failing it instead of "
                    "publishing bytes the model never produced",
                    group.spec_name,
                    i,
                )
            elif not has_uri:
                failed.add(i)
                logger.warning(
                    "save group %s: block %d has a materialized "
                    "state but no location to write it to; failing it",
                    group.spec_name,
                    i,
                )
        if skipped:
            logger.debug(
                "save group %s: %d/%d blocks carry no state (not published)",
                group.spec_name,
                len(skipped),
                n,
            )
        return skipped, failed

    @staticmethod
    def _load_skipped_blocks(
        group: TransferGroup,
        remote_uris: List[Optional[str]],
        block_ids: Optional[List[int]],
        n: int,
    ) -> Set[int]:
        """Blocks this group has nothing to load into.

        Asymmetric with the save side on purpose: on load, a null target means
        vLLM does not *need* this group's data for that block (in mamba "align"
        mode only the block ending the reused prefix needs its state), so the
        block is skipped whatever the manager published. The reverse -- a real
        target with nothing published -- is a genuine failure: the request would
        run on an unwritten state.
        """
        if not isinstance(group, StateTransferGroup):
            missing = sum(uri is None for uri in remote_uris)
            if missing:
                logger.warning(
                    "load group %s: %d/%d attention blocks have no "
                    "location, failing them",
                    group.spec_name,
                    missing,
                    n,
                )
            return set()
        # State tasks always carry block ids (see _iter_task_chunks).
        skipped = {i for i in range(n) if block_ids[i] == 0}  # ty: ignore[not-subscriptable]
        if skipped:
            logger.debug(
                "load group %s: %d/%d blocks need no state",
                group.spec_name,
                len(skipped),
                n,
            )
        return skipped

    def _stage_save(
        self,
        group: TransferGroup,
        cpu_buffer: torch.Tensor,
        block_token_indices: Optional[List[List[int]]],
        block_ids: Optional[List[int]],
        valid: List[int],
    ) -> None:
        with self._confirm_stream_completion(self._save_stream):
            with self._device_mod.stream(self._save_stream):
                # Gather straight into the pinned host slot: the kernel
                # (attention) and copy_ (state) write host pinned memory
                # directly over PCIe; no device-side staging copy exists.
                if isinstance(group, AttentionTransferGroup):
                    view = cpu_buffer.view(self._info.dtype).view(
                        len(valid),
                        group.num_kv_ptrs,
                        self._manager_block_size,
                        group.per_token_dim,
                    )
                    batch_gather_scatter_helper.batch_gather_kv_caches(
                        group.kvcache_ptr_tensor_gpu,
                        view,
                        # Attention tasks always carry token indices.
                        [block_token_indices[i] for i in valid],  # ty: ignore[not-subscriptable]
                        list(range(len(valid))),
                        self._manager_block_size,
                        group.per_token_dim,
                        block_stride=group.block_stride,
                        local_block_size=group.kernel_block_size,
                    )
                else:
                    assert (
                        isinstance(group, PageTransferGroup) and block_ids is not None
                    )
                    self._copy_pages(group, cpu_buffer, block_ids, valid, load=False)
                done = self._device_mod.Event()
                done.record(self._save_stream)
            done.synchronize()

    def _transfer_batch(
        self,
        group: TransferGroup,
        start: int,
        uris: List[Optional[str]],
        buffers: List[kvcm_py_client.BlockBuffer],
        *,
        load: bool,
    ) -> bool:
        self.raise_if_device_failed()
        # Safety is a separate verdict from success. A timeout, a malformed
        # reply or an exception can leave the SDK using the entire batch.
        count = len(buffers)
        safe = False
        try:
            if load:
                code = self._transfer_client.LoadKvCaches(uris, buffers)
            else:
                result = self._transfer_client.SaveKvCaches(uris, buffers)
                if (
                    type(result) is not tuple
                    or len(result) != 2
                    or type(result[1]) is not list
                ):
                    raise ValueError("invalid SDK save response")
                code = result[0]
            codes = kvcm_py_client.ClientErrorCode
            # Python equality alone also accepts floats and booleans.
            if type(code) is not type(codes.ER_OK):
                raise ValueError("invalid SDK status type")
            if code == codes.ER_OK:
                safe = True
                return True
            safe = code is not None and code in (
                getattr(codes, "ER_SDK_TIMEOUT_BUFFER_SAFE", None),
                getattr(codes, "ER_SDK_ERROR_BUFFER_SAFE", None),
            )
            logger.warning(
                "%s task failed group=%s uris=%d result=%s",
                "load" if load else "save",
                group.spec_name,
                len(uris),
                code,
            )
            return False
        finally:
            if not safe:
                self._pools[group.spec_name].quarantine(
                    start, count, self._transfer_client
                )

    def _write_start_deadline(self, deadline: Optional[float]) -> Optional[float]:
        if deadline is None:
            return None
        return deadline - self._extra_config.write_transfer_reserve_seconds

    def _write_staged_blocks(
        self,
        group: TransferGroup,
        start: int,
        cpu_buffer: torch.Tensor,
        remote_uris: List[Optional[str]],
        valid: List[int],
        ok_mask: List[Optional[bool]],
        deadline: Optional[float],
    ) -> None:
        uris = [remote_uris[i] for i in valid]
        assert all(uri is not None for uri in uris)
        buffers = self._make_block_buffers(
            cpu_buffer.data_ptr(), group.per_block_bytes, len(valid)
        )
        if deadline_reached(self._write_start_deadline(deadline)):
            return
        ok = self._transfer_batch(group, start, uris, buffers, load=False)
        if ok and deadline is not None:
            ok = not deadline_reached(
                deadline, self._extra_config.request_timeout_seconds
            )
        for i in valid:
            ok_mask[i] = ok

    def _save_valid_blocks(
        self,
        group: TransferGroup,
        remote_uris: List[Optional[str]],
        block_token_indices: Optional[List[List[int]]],
        block_ids: Optional[List[int]],
        ready_event: Any,
        valid: List[int],
        ok_mask: List[Optional[bool]],
        deadline: Optional[float] = None,
    ) -> None:
        start_by = self._write_start_deadline(deadline)
        if deadline_reached(start_by):
            return
        ready_event.wait(self._save_stream)
        pool = self._pools[group.spec_name]
        start = pool.acquire(len(valid), deadline=start_by)
        if start is None:
            return
        try:
            if deadline_reached(start_by):
                return
            cpu_buffer = pool.cpu_view(start, len(valid))
            self._stage_save(group, cpu_buffer, block_token_indices, block_ids, valid)
            self._write_staged_blocks(
                group, start, cpu_buffer, remote_uris, valid, ok_mask, deadline
            )
        finally:
            pool.release(start, len(valid))

    def stage_page_save(
        self,
        multi_result: MultiResult,
        task_idx: int,
        group: TransferGroup,
        remote_uris: List[Optional[str]],
        block_token_indices: Optional[List[List[int]]],
        block_ids: Optional[List[int]],
        ready_event: Any,
        *,
        deadline: Optional[float] = None,
    ) -> None:
        """Read sources this step, then queue only host-buffer persistence."""
        n = len(remote_uris)
        pool = self._pools[group.spec_name]
        start = None
        valid: List[int] = []
        ok_mask: List[Optional[bool]] = [False] * n
        try:
            skipped, failed = self._save_dispositions(group, remote_uris, block_ids, n)
            valid = [i for i in range(n) if i not in skipped and i not in failed]
            ok_mask = [None if i in skipped else False for i in range(n)]
            start_by = self._write_start_deadline(deadline)
            if valid and not deadline_reached(start_by):
                start = pool.try_acquire(len(valid))
                if start is not None and not deadline_reached(start_by):
                    ready_event.wait(self._save_stream)
                    cpu_buffer = pool.cpu_view(start, len(valid))
                    self._stage_save(
                        group, cpu_buffer, block_token_indices, block_ids, valid
                    )
                    if not deadline_reached(start_by):
                        self.submit_task(
                            self._persist_page_save,
                            multi_result,
                            task_idx,
                            group,
                            remote_uris,
                            valid,
                            ok_mask,
                            pool,
                            start,
                            cpu_buffer,
                            deadline,
                        )
                        start = None  # The persistence task now owns the slots.
                        return
        except DeviceTransferError:
            raise
        except Exception:
            logger.exception("could not stage whole-page save for %s", group.spec_name)
            ok_mask = [False] * n
        finally:
            if start is not None:
                pool.release(start, len(valid))
        self.raise_if_device_failed()
        multi_result.submit_result(task_idx, ok_mask)

    def _persist_page_save(
        self,
        multi_result: MultiResult,
        task_idx: int,
        group: TransferGroup,
        remote_uris: List[Optional[str]],
        valid: List[int],
        ok_mask: List[Optional[bool]],
        pool: _StagingPool,
        start: int,
        cpu_buffer: torch.Tensor,
        deadline: Optional[float],
    ) -> None:
        try:
            self._write_staged_blocks(
                group, start, cpu_buffer, remote_uris, valid, ok_mask, deadline
            )
        except Exception:
            logger.exception(
                "could not persist whole-page save for %s", group.spec_name
            )
            ok_mask = [False] * len(remote_uris)
        finally:
            pool.release(start, len(valid))
        self.raise_if_device_failed()
        multi_result.submit_result(task_idx, ok_mask)

    def create_save_done_callback(
        self,
        req_id: str,
        tp_rank: int,
        write_session_id: str,
        num_blocks: int,
    ) -> Callable[[List[Optional[bool]]], None]:
        """block success = AND across all groups that had data for the block.

        Task results are ordered group0[blocks], group1[blocks], ... so a
        block's verdict is the stride-AND ``flat[i % num_blocks]``. ``None``
        entries mean "this group holds no data for this block by design" (see
        save_task) and are skipped: they neither pass nor fail the block. A
        block whose every group is None was never written at all and must not
        be published.
        """

        def cb(flat: List[Optional[bool]]) -> None:
            is_success = [None] * num_blocks
            for i, ok in enumerate(flat):
                if ok is None:
                    continue
                b = i % num_blocks
                is_success[b] = ok if is_success[b] is None else (is_success[b] and ok)
            # No group wrote anything for the block -> nothing to publish.
            is_success = [bool(ok) for ok in is_success]
            msg = CoordinateMessage(
                time.time(),
                SendBlockFinishedEvent(
                    request_id=req_id,
                    tp_rank=tp_rank,
                    write_session_id=write_session_id,
                    is_success_list=is_success,
                ),
            )
            self.raise_if_device_failed()
            self._coordinator_client.send(
                CoordinateMsgSerializer.dumps(msg), completion=True
            )

        return cb

    # ------------------------------------------------------------------ #
    # Load
    # ------------------------------------------------------------------ #
    def load_task(
        self,
        multi_result: MultiResult,
        task_idx: int,
        group: TransferGroup,
        remote_uris: List[Optional[str]],
        block_token_indices: Optional[List[List[int]]],
        block_ids: Optional[List[int]],
        *,
        deadline: Optional[float] = None,
    ) -> None:
        """Load one group's manager blocks from storage into HBM.

        Mirror of ``save_task``: ``remote_uris`` is positionally aligned with
        the manager blocks and holds None where the published block carries no
        data for this group's spec. A state group's block is skipped only when
        vLLM's target is the null block *and* nothing was published -- i.e. the
        state is neither needed nor available. Everything else must transfer.
        """
        n = len(remote_uris)
        # Single exit, as in save_task: an escaping exception would silently
        # swallow the MultiResult callback, which under the connector's
        # synchronous-load contract leaves vLLM believing KV it never received.
        ok_mask = [False] * n
        try:
            skipped = self._load_skipped_blocks(group, remote_uris, block_ids, n)
            # A block we must restore but nothing was published for cannot be
            # loaded; fail it without letting it shift the staging batch.
            failed = {
                i for i in range(n) if i not in skipped and remote_uris[i] is None
            }
            valid = [i for i in range(n) if i not in skipped and i not in failed]
            ok_mask = [None if i in skipped else False for i in range(n)]
            if valid:
                ok = self._load_valid_blocks(
                    group, remote_uris, block_token_indices, block_ids, valid, deadline
                )
                for i in valid:
                    ok_mask[i] = ok
        except DeviceTransferError:
            raise
        except Exception:
            logger.exception(
                "load task crashed group=%s blocks=%d, failing them all",
                group.spec_name,
                n,
            )
            ok_mask = [False] * n
        self.raise_if_device_failed()
        multi_result.submit_result(task_idx, ok_mask)

    def _load_valid_blocks(
        self,
        group: TransferGroup,
        remote_uris: List[Optional[str]],
        block_token_indices: Optional[List[List[int]]],
        block_ids: Optional[List[int]],
        valid: List[int],
        deadline: Optional[float],
    ) -> bool:
        start_by = (
            deadline - self._extra_config.sdk_get_timeout_ms / 1000
            if deadline is not None
            else None
        )
        pool = self._pools[group.spec_name]
        start = pool.acquire(len(valid), deadline=start_by)
        if start is None:
            return False
        try:
            cpu_buffer = pool.cpu_view(start, len(valid))
            buffers = self._make_block_buffers(
                cpu_buffer.data_ptr(), group.per_block_bytes, len(valid)
            )
            uris = [remote_uris[i] for i in valid]
            assert all(uri is not None for uri in uris), (
                f"group {group.spec_name}: load batch contains a block without a "
                f"location; load_task must have failed it"
            )
            if deadline_reached(start_by):
                return False
            ok = self._transfer_batch(group, start, uris, buffers, load=True)
            if deadline_reached(deadline):
                return False
            if ok:
                with self._confirm_stream_completion(self._load_stream):
                    with self._device_mod.stream(self._load_stream):
                        # Scatter straight out of the pinned host slot: the
                        # kernel (attention) and copy_ (state) read host pinned
                        # memory directly over PCIe; no device-side staging copy.
                        if isinstance(group, AttentionTransferGroup):
                            view = cpu_buffer.view(self._info.dtype).view(
                                len(valid),
                                group.num_kv_ptrs,
                                self._manager_block_size,
                                group.per_token_dim,
                            )
                            batch_gather_scatter_helper.batch_scatter_kv_caches(
                                group.kvcache_ptr_tensor_gpu,
                                view,
                                # Attention tasks always carry token indices
                                # (see _iter_task_chunks).
                                [block_token_indices[i] for i in valid],  # ty: ignore[not-subscriptable]
                                list(range(len(valid))),
                                self._manager_block_size,
                                group.per_token_dim,
                                block_stride=group.block_stride,
                                local_block_size=group.kernel_block_size,
                            )
                        else:
                            assert (
                                isinstance(group, PageTransferGroup)
                                and block_ids is not None
                            )
                            self._copy_pages(
                                group, cpu_buffer, block_ids, valid, load=True
                            )
                        done = self._device_mod.Event()
                        done.record(self._load_stream)
                    done.synchronize()
            return ok
        finally:
            pool.release(start, len(valid))

    def create_load_done_callback(
        self,
        req_id: str,
        tp_rank: int,
        epoch: int,
        block_ids: List[int],
        num_blocks: int,
        report_failures: bool = True,
        *,
        report_request_failure: bool = False,
    ) -> Callable[[List[Optional[bool]]], None]:
        """A manager block is loaded only if every group that had data for it
        succeeded.

        ``None`` entries mean "this group has no data for this block by design"
        (mamba "align" interior blocks, see load_task) and are skipped, exactly
        as in the save callback.

        Single-group engines use invalid block ids to recover a valid prefix.
        Multi-group engines with request-level recovery do not accept block ids:
        a failed request must discard the entire external prefix.
        """

        def cb(flat: List[Optional[bool]]) -> None:
            merged = [None] * num_blocks
            for i, ok in enumerate(flat):
                if ok is None:
                    continue
                b = i % num_blocks
                merged[b] = ok if merged[b] is None else (merged[b] and ok)
            # A block no group loaded anything for was not restored.
            merged = [bool(ok) for ok in merged]
            failed = []
            if report_failures:
                failed = [
                    block_ids[i]
                    for i in range(min(num_blocks, len(block_ids)))
                    if not merged[i]
                ]
            elif not all(merged):
                logger.warning(
                    "load failed for %d/%d blocks of req %s (%s)",
                    merged.count(False),
                    num_blocks,
                    req_id,
                    "reporting request failure"
                    if report_request_failure
                    else "hybrid: not reporting invalid block ids",
                )
            msg = CoordinateMessage(
                time.time(),
                LoadBlockFinishedEvent(
                    request_id=req_id,
                    tp_rank=tp_rank,
                    epoch=epoch,
                    failed_block_idxs=failed,
                    load_failed=report_request_failure and not all(merged),
                ),
            )
            self.raise_if_device_failed()
            self._coordinator_client.send(
                CoordinateMsgSerializer.dumps(msg), completion=True
            )

        return cb
