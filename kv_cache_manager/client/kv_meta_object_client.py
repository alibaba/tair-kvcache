"""Small Python facade for KVCM's exact-size object client."""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import islice
from typing import Any, List, Optional, Tuple

KV_META_MAX_BATCH_ITEMS = 64
KV_META_MAX_ADDRESSES = 64
KV_META_MAX_ADDRESS_BYTES = 1024
KV_META_MAX_KEY_BYTES = 512
KV_META_MAX_INSTANCE_ID_BYTES = 512
KV_META_MAX_INSTANCE_GROUP_BYTES = 512
KV_META_MAX_USER_DATA_BYTES = 64 * 1024
KV_META_MAX_OBJECT_BYTES = 1024 * 1024 * 1024
KV_META_MAX_BATCH_BYTES = 4 * 1024 * 1024 * 1024
KV_META_MAX_CALL_TIMEOUT_MS = 600_000
KV_META_MAX_WRITE_TIMEOUT_SECONDS = 1800
KV_META_OBJECT_API_VERSION = 3
KV_META_MAX_OBJECT_USERDATA2_BYTES = 256

_MAX_UINT64 = (1 << 64) - 1
_MAX_INT32 = (1 << 31) - 1
_LOGGER = logging.getLogger(__name__)


def _utf8_size(value: str, description: str) -> int:
    try:
        return len(value.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise ValueError(f"{description} must be valid UTF-8") from error


def _bounded_text(value: Any, description: str, max_bytes: int) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{description} must be a non-empty string")
    if _utf8_size(value, description) > max_bytes:
        raise ValueError(f"{description} exceeds {max_bytes} UTF-8 bytes")
    return value


def _positive_int(value: Any, description: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{description} must be an integer")
    if not 0 < value <= maximum:
        raise ValueError(f"{description} must be in [1, {maximum}]")
    return value


def _snapshot_sequence(values: Any, description: str) -> Tuple[Any, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{description} must be a sequence")
    return tuple(values)


class KvMetaObjectMemory(str, Enum):
    CPU = "cpu"
    GPU = "gpu"


def _tensor_layout(tensor: Any) -> tuple:
    is_contiguous = getattr(tensor, "is_contiguous", None)
    data_ptr = getattr(tensor, "data_ptr", None)
    numel = getattr(tensor, "numel", None)
    element_size = getattr(tensor, "element_size", None)
    if not callable(is_contiguous) or not is_contiguous():
        raise ValueError("KVMeta tensor must be contiguous")
    if not callable(data_ptr) or not callable(numel) or not callable(element_size):
        raise TypeError("KVMeta tensor lacks the required tensor interface")

    device_type = getattr(getattr(tensor, "device", None), "type", None)
    if device_type == "cpu":
        memory = KvMetaObjectMemory.CPU
    elif device_type in ("cuda", "musa"):
        memory = KvMetaObjectMemory.GPU
    else:
        raise ValueError(f"KVMeta tensor device is unsupported: {device_type!r}")

    count = numel()
    width = element_size()
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("KVMeta tensor numel must be a non-negative integer")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError("KVMeta tensor element size must be a positive integer")
    if count > _MAX_UINT64 // width:
        raise ValueError("KVMeta tensor byte size exceeds uint64")
    return data_ptr(), count * width, memory


@dataclass(frozen=True)
class KvMetaObjectBuffer:
    """One caller-owned contiguous object buffer."""

    key: str
    pointer: int
    nbytes: int
    memory: KvMetaObjectMemory = KvMetaObjectMemory.CPU
    owner: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _bounded_text(self.key, "KVMeta object key", KV_META_MAX_KEY_BYTES)
        _positive_int(self.pointer, "KVMeta object pointer", _MAX_UINT64)
        _positive_int(self.nbytes, "KVMeta object size", KV_META_MAX_OBJECT_BYTES)
        if self.nbytes > _MAX_UINT64 - self.pointer:
            raise ValueError("KVMeta object buffer address range exceeds uint64")
        try:
            memory = KvMetaObjectMemory(self.memory)
        except (TypeError, ValueError) as error:
            raise ValueError("KVMeta object memory must be 'cpu' or 'gpu'") from error
        object.__setattr__(self, "memory", memory)

    @classmethod
    def from_tensor(cls, key: str, tensor: Any) -> "KvMetaObjectBuffer":
        """Describe a contiguous CPU/CUDA/MUSA tensor without importing torch."""

        return cls(key, *_tensor_layout(tensor), tensor)


@dataclass(frozen=True)
class KvMetaObjectSegments:
    """Ordered spans of one value. Every owner stays alive through the native call."""

    parts: Tuple[KvMetaObjectBuffer, ...]

    def __post_init__(self) -> None:
        parts = tuple(self.parts)
        if not parts or not all(isinstance(p, KvMetaObjectBuffer) for p in parts):
            raise ValueError("expected one or more KVMeta object buffers")
        if any(p.key != parts[0].key or p.memory != parts[0].memory for p in parts):
            raise ValueError("all segments must have the same key and memory type")
        object.__setattr__(self, "parts", parts)

    @property
    def key(self):
        return self.parts[0].key

    @property
    def memory(self) -> KvMetaObjectMemory:
        return self.parts[0].memory

    @property
    def nbytes(self):
        return sum(p.nbytes for p in self.parts)


@dataclass(frozen=True)
class KvMetaObjectClientConfig:
    addresses: Sequence[str]
    instance_id: str
    instance_group: str
    transfer_client_config: str = field(repr=False)
    user_data: str = field(default="", repr=False)
    call_timeout_ms: int = 3000
    write_timeout_seconds: int = 30
    max_object_bytes: int = KV_META_MAX_OBJECT_BYTES
    memory_base: int = 0
    memory_size: int = 0
    memory_fd: int = -1

    def __post_init__(self) -> None:
        if isinstance(self.addresses, (str, bytes)):
            raise TypeError("KVMeta addresses must be a sequence of endpoints")
        try:
            addresses = tuple(islice(iter(self.addresses), KV_META_MAX_ADDRESSES + 1))
        except TypeError as error:
            raise TypeError(
                "KVMeta addresses must be a sequence of endpoints"
            ) from error
        if not addresses or len(addresses) > KV_META_MAX_ADDRESSES:
            raise ValueError(
                f"KVMeta addresses must contain 1 to {KV_META_MAX_ADDRESSES} endpoints"
            )
        for address in addresses:
            _bounded_text(address, "KVMeta address", KV_META_MAX_ADDRESS_BYTES)
        if len(set(addresses)) != len(addresses):
            raise ValueError("KVMeta addresses must be unique")
        object.__setattr__(self, "addresses", addresses)

        _bounded_text(
            self.instance_id, "KVMeta instance_id", KV_META_MAX_INSTANCE_ID_BYTES
        )
        _bounded_text(
            self.instance_group,
            "KVMeta instance_group",
            KV_META_MAX_INSTANCE_GROUP_BYTES,
        )
        if not isinstance(self.user_data, str):
            raise TypeError("KVMeta user_data must be a string")
        if _utf8_size(self.user_data, "KVMeta user_data") > KV_META_MAX_USER_DATA_BYTES:
            raise ValueError(
                f"KVMeta user_data exceeds {KV_META_MAX_USER_DATA_BYTES} UTF-8 bytes"
            )
        if (
            not isinstance(self.transfer_client_config, str)
            or not self.transfer_client_config
        ):
            raise ValueError("KVMeta transfer_client_config must be a non-empty string")
        _utf8_size(self.transfer_client_config, "KVMeta transfer_client_config")

        _positive_int(
            self.call_timeout_ms,
            "KVMeta call_timeout_ms",
            KV_META_MAX_CALL_TIMEOUT_MS,
        )
        _positive_int(
            self.write_timeout_seconds,
            "KVMeta write_timeout_seconds",
            KV_META_MAX_WRITE_TIMEOUT_SECONDS,
        )
        _positive_int(
            self.max_object_bytes,
            "KVMeta max_object_bytes",
            KV_META_MAX_OBJECT_BYTES,
        )

        for value, description, minimum, maximum in (
            (self.memory_base, "KVMeta memory_base", 0, _MAX_UINT64),
            (self.memory_size, "KVMeta memory_size", 0, _MAX_UINT64),
            (self.memory_fd, "KVMeta memory_fd", -1, _MAX_INT32),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < minimum
                or value > maximum
            ):
                raise ValueError(
                    f"{description} must be an integer in [{minimum}, {maximum}]"
                )
        if (self.memory_base == 0) != (self.memory_size == 0):
            raise ValueError(
                "KVMeta memory_base and memory_size must both be zero or positive"
            )
        if self.memory_base > 0 and self.memory_size > _MAX_UINT64 - self.memory_base:
            raise ValueError("KVMeta registered memory address range exceeds uint64")
        if self.memory_fd >= 0 and self.memory_base == 0:
            raise ValueError("KVMeta memory_fd requires a registered memory range")


def _safe_code_label(code: Any) -> str:
    if type(code) is int:
        return str(code)
    if isinstance(code, Enum):
        return f"{type(code).__name__}.{code.name}"
    return type(code).__name__


class KvMetaObjectClientError(RuntimeError):
    """If a transfer may still be in flight, retain its buffers without reusing them."""

    def __init__(
        self,
        operation: str,
        code: Any,
        *,
        unknown_outcome: bool = False,
        batch_index: int = 0,
        batch_count: int = 1,
        batch_start: int = 0,
        batch_size: int = 0,
        completed_items: int = 0,
        data_transfer_may_be_inflight: bool = True,
    ) -> None:
        self.operation = operation
        self.code = code
        self.unknown_outcome = unknown_outcome
        self.batch_index = batch_index
        self.batch_count = batch_count
        self.batch_start = batch_start
        self.batch_size = batch_size
        self.completed_items = completed_items
        # Mutation outcome and caller-buffer safety are independent. Legacy
        # clients and malformed/throwing native calls remain conservative.
        self.data_transfer_may_be_inflight = data_transfer_may_be_inflight is not False
        uncertainty = "; mutation outcome is unknown" if unknown_outcome else ""
        transfer = (
            "; data transfer may still be in flight"
            if self.data_transfer_may_be_inflight
            else "; data transfer is quiescent"
        )
        super().__init__(
            f"KVCM {operation} failed with client error {_safe_code_label(code)} "
            f"in service batch {batch_index + 1}/{batch_count}{uncertainty}{transfer}"
        )


def _load_kvcm_pybind():
    try:
        from kv_cache_manager.client.pybind import kvcm_py_client
    except Exception as error:
        raise ImportError(
            "KvMetaObjectClient requires the kvcm_py_client wheel with KVMeta support"
        ) from error
    return getattr(kvcm_py_client, "_objects", kvcm_py_client)


def _validate_pybind_module(pybind: Any) -> None:
    required = (
        "ClientErrorCode",
        "MemoryType",
        "RoleType",
        "KvMetaClientConfig",
        "KvMetaObjectClientConfig",
        "KvMetaObjectClient",
        "InitParams",
        "RegistSpan",
        "Iov",
        "BlockBuffer",
    )
    try:
        version = getattr(pybind, "KV_META_OBJECT_API_VERSION", None)
        complete = all(hasattr(pybind, name) for name in required)
        factory = (
            getattr(pybind.KvMetaObjectClient, "Create", None) if complete else None
        )
    except Exception as error:
        raise ImportError("installed kvcm_py_client cannot be inspected") from error
    if version != KV_META_OBJECT_API_VERSION:
        raise ImportError("installed kvcm_py_client has an incompatible object API")
    if not complete:
        raise ImportError("installed kvcm_py_client exports an incomplete object API")
    if not callable(factory):
        raise ImportError("installed kvcm_py_client has no object client factory")


def _matches_native_code(pybind: Any, code: Any, name: str, raw_value: int) -> bool:
    if type(code) is int:
        return code == raw_value
    try:
        expected = getattr(pybind.ClientErrorCode, name, None)
    except Exception:
        return False
    return expected is not None and type(code) is type(expected) and code == expected


def _is_ok_code(pybind: Any, code: Any) -> bool:
    return _matches_native_code(pybind, code, "ER_OK", 0)


def _mutation_outcome_is_unknown(pybind: Any, code: Any) -> bool:
    try:
        if _matches_native_code(pybind, code, "ER_INVALID_GRPCSTATUS", 2):
            return True
        members = tuple(pybind.ClientErrorCode.__members__.values())
    except Exception:
        return True
    if type(code) is int:
        return not any(getattr(member, "value", None) == code for member in members)
    return not any(type(code) is type(member) and code == member for member in members)


def _remove_outcome_is_unknown(pybind: Any, code: Any) -> bool:
    # Most service errors can follow partial deletion. These rejections
    # guarantee that the batch never reached the mutation handler.
    return not any(
        _matches_native_code(pybind, code, name, value)
        for name, value in (
            ("ER_INVALID_STUB", 1),
            ("ER_INVALID_PARAMS", 3),
            ("ER_CLIENT_NOT_EXISTS", 15),
            ("ER_SERVICE_BUSY", 57),
            ("ER_SDK_TIMEOUT", 100),
        )
    )


def _best_effort_close(client: Any, phase: str) -> None:
    if client is None:
        return
    for method_name in ("Close", "close"):
        close = getattr(client, method_name, None)
        if callable(close):
            try:
                close()
            except Exception as error:
                _LOGGER.warning(
                    "KVCM client cleanup failed during %s (exception_type=%s)",
                    phase,
                    type(error).__name__,
                )
            return


def _gpu_registration_spans(tensors: Any) -> tuple:
    if isinstance(tensors, (str, bytes)) or not isinstance(tensors, Sequence):
        raise TypeError("GPU registration tensors must be a sequence")
    if len(tensors) > 64:
        raise ValueError("at most 64 GPU registration tensors are allowed")
    owners = tuple(tensors)
    spans = []
    for tensor in owners:
        pointer, nbytes, _ = _tensor_layout(tensor)
        _positive_int(pointer, "GPU registration pointer", _MAX_UINT64)
        _positive_int(nbytes, "GPU registration size", _MAX_UINT64)
        if nbytes > _MAX_UINT64 - pointer:
            raise ValueError("GPU registration address range exceeds uint64")
        storage_offset = getattr(tensor, "storage_offset", None)
        if callable(storage_offset) and storage_offset() != 0:
            raise ValueError("GPU registration requires an allocation-root tensor")
        storage = getattr(tensor, "untyped_storage", None)
        if callable(storage) and storage().nbytes() != nbytes:
            raise ValueError("GPU registration tensor must cover its complete storage")
        device = tensor.device
        index = getattr(device, "index", None)
        if device.type != "cuda" or type(index) is not int or index < 0:
            raise ValueError("GPU registration requires an indexed CUDA device")
        for base, size, _ in spans:
            if pointer < base + size and base < pointer + nbytes:
                raise ValueError("GPU registration tensors must not overlap")
        spans.append((pointer, nbytes, index))
    return owners, tuple(spans)


class KvMetaObjectClient:
    """Thread-safe synchronous client for variable-size opaque objects.

    CPU and GPU objects may be interleaved. Each change of memory type
    starts a new native batch in input order. Segments of one object must
    share a memory type. Errors report completed_items across prior batches.

    Optional gpu_tensors register immutable CUDA arenas before PACE starts.
    Keep their storage unchanged (no resize/rebind) until close. The client holds
    strong references until native Close has drained operations. Synchronize the
    CUDA producer stream before save, and keep concurrent operations disjoint.
    Registration requests GPUDirect eligibility; PACE may use staging when the
    hardware or transport cannot support it. It does not certify a GDR transfer.
    """

    def __init__(
        self,
        config: KvMetaObjectClientConfig,
        *,
        registration_owner: Any = None,
        gpu_tensors: Sequence[Any] = (),
        _object_client: Any = None,
        _pybind_module: Any = None,
    ) -> None:
        if not isinstance(config, KvMetaObjectClientConfig):
            raise TypeError("config must be a KvMetaObjectClientConfig")
        gpu_owners, gpu_spans = _gpu_registration_spans(gpu_tensors)
        self.config = config
        self._gpu_registration_owners = gpu_owners
        self._gpu_registration_spans = gpu_spans
        # Python only serializes close itself. The native client owns operation
        # lifetime and drains calls already in flight from Close().
        self._close_condition = threading.Condition()
        self._closing = False
        self._closed = False
        self._registration_owner = registration_owner
        self._client = _object_client
        self._pybind = _pybind_module
        try:
            if self._pybind is None:
                self._pybind = _load_kvcm_pybind()
            _validate_pybind_module(self._pybind)
            if (
                gpu_spans
                and getattr(self._pybind, "KV_META_GPU_REGISTRATION", False) is not True
            ):
                raise ImportError(
                    "installed kvcm_py_client lacks GPU registration support"
                )
            if self._client is None:
                self._client = self._create_client()
            if not all(
                callable(getattr(self._client, name, None))
                for name in ("SaveObjects", "LoadObjects", "Remove", "Close")
            ):
                raise TypeError("native KVMeta object client is incomplete")
        except Exception:
            client, self._client = self._client, None
            _best_effort_close(client, "initialization rollback")
            self._registration_owner = None
            self._gpu_registration_owners = ()
            raise

    @staticmethod
    def _generated_trace_id(operation: str) -> str:
        return f"kvcm-py-{operation}-{uuid.uuid4().hex}"

    @classmethod
    def _resolve_trace_id(cls, operation: str, trace_id: Optional[str]) -> str:
        if trace_id is None:
            return cls._generated_trace_id(operation)
        if not isinstance(trace_id, str):
            raise TypeError("KVMeta trace_id must be a string")
        if not trace_id:
            raise ValueError("KVMeta trace_id must not be empty")
        _utf8_size(trace_id, "KVMeta trace_id")
        return trace_id

    @staticmethod
    def _batch_trace_id(base: str, index: int, count: int) -> str:
        return base if count == 1 else f"{base}:batch-{index + 1}-of-{count}"

    def _create_client(self):
        metadata = self._pybind.KvMetaClientConfig()
        metadata.addresses = list(self.config.addresses)
        metadata.instance_id = self.config.instance_id
        metadata.call_timeout_ms = self.config.call_timeout_ms

        init_params = self._pybind.InitParams()
        init_params.role_type = self._pybind.RoleType.WORKER
        init_params.self_location_spec_name = "value"
        if self.config.memory_base > 0:
            span = self._pybind.RegistSpan()
            span.base = self.config.memory_base
            span.size = self.config.memory_size
            if self.config.memory_fd >= 0:
                span.fd = self.config.memory_fd
            if hasattr(span, "owner"):
                span.owner = self._registration_owner
            init_params.regist_span = span

        native_config = self._pybind.KvMetaObjectClientConfig()
        native_config.metadata = metadata
        native_config.instance_group = self.config.instance_group
        native_config.user_data = self.config.user_data
        native_config.transfer_client_config = self.config.transfer_client_config
        native_config.transfer_init_params = init_params
        native_config.max_object_bytes = self.config.max_object_bytes
        native_config.write_timeout_seconds = self.config.write_timeout_seconds
        if self._gpu_registration_spans:
            native_config.gpu_memory_spans = list(self._gpu_registration_spans)
            native_config.gpu_memory_owner = self._gpu_registration_owners

        try:
            code, client = self._pybind.KvMetaObjectClient.Create(
                self._generated_trace_id("init"), native_config
            )
        except Exception as error:
            raise KvMetaObjectClientError("init", type(error).__name__) from error
        if client is None or not _is_ok_code(self._pybind, code):
            _best_effort_close(client, "failed native creation")
            raise KvMetaObjectClientError("init", code)
        return client

    def _client_snapshot(self):
        with self._close_condition:
            if self._closing or self._closed or self._client is None:
                raise RuntimeError("KvMetaObjectClient is closed")
            return self._client

    def _validate_buffers(self, objects: Any) -> Tuple[KvMetaObjectBuffer, ...]:
        materialized = _snapshot_sequence(objects, "KVMeta object buffers")
        if not materialized:
            raise ValueError("KVMeta object operation must not be empty")
        keys = set()
        for index, obj in enumerate(materialized):
            if not isinstance(obj, (KvMetaObjectBuffer, KvMetaObjectSegments)):
                raise TypeError(f"objects[{index}] must be a KvMetaObjectBuffer")
            if obj.nbytes > self.config.max_object_bytes:
                raise ValueError(
                    f"objects[{index}] exceeds configured max_object_bytes"
                )
            if obj.key in keys:
                raise ValueError("KVMeta object keys must be unique")
            keys.add(obj.key)
        return materialized

    @staticmethod
    def _partition(objects: Tuple[KvMetaObjectBuffer, ...]) -> List[Tuple[int, int]]:
        batches = []
        begin = 0
        while begin < len(objects):
            end = begin
            batch_bytes = 0
            while (
                end < len(objects)
                and end - begin < KV_META_MAX_BATCH_ITEMS
                and objects[end].memory == objects[begin].memory
                and objects[end].nbytes <= KV_META_MAX_BATCH_BYTES - batch_bytes
            ):
                batch_bytes += objects[end].nbytes
                end += 1
            if end == begin:
                raise ValueError("KVMeta object cannot fit in a service batch")
            batches.append((begin, end))
            begin = end
        return batches

    def _native_iov(self, part):
        iov = self._pybind.Iov()
        iov.type = (
            self._pybind.MemoryType.GPU
            if part.memory == KvMetaObjectMemory.GPU
            else self._pybind.MemoryType.CPU
        )
        iov.base = part.pointer
        iov.size = part.nbytes
        iov.ignore = False
        return iov

    def _native_buffer(self, obj):
        parts = obj.parts if isinstance(obj, KvMetaObjectSegments) else (obj,)
        block = self._pybind.BlockBuffer()
        block.iovs = [self._native_iov(part) for part in parts]
        return block

    def _invoke_buffers(
        self, operation: str, objects: Any, trace_id: Optional[str], user_data=()
    ) -> None:
        materialized = self._validate_buffers(objects)
        batches = self._partition(materialized)
        native_user_data = ()
        if user_data:
            entries = _snapshot_sequence(user_data, "KVMeta user data")
            if len(entries) != len(materialized):
                raise ValueError("KVMeta user data must align with keys")
            native_user_data = tuple(self._native_user_data(entry) for entry in entries)
        keys = tuple(obj.key for obj in materialized)
        sizes = tuple(obj.nbytes for obj in materialized)
        native_buffers = tuple(self._native_buffer(obj) for obj in materialized)
        base_trace = self._resolve_trace_id(operation, trace_id)
        client = self._client_snapshot()
        try:
            method = client.SaveObjects if operation == "save" else client.LoadObjects
            with_transfer_state = (
                getattr(self._pybind, "KV_META_OBJECT_TRANSFER_STATE_VERSION", 0) == 1
            )
            if with_transfer_state:
                method = getattr(
                    client,
                    (
                        "SaveObjectsWithTransferState"
                        if operation == "save"
                        else "LoadObjectsWithTransferState"
                    ),
                )
            if native_user_data:
                method = client.SaveObjectsWithUserData
                with_transfer_state = True
        except Exception as error:
            raise KvMetaObjectClientError(
                operation,
                type(error).__name__,
                unknown_outcome=operation == "save",
                batch_count=len(batches),
                batch_size=batches[0][1],
            ) from error

        for batch_index, (begin, end) in enumerate(batches):
            may_be_inflight = True
            try:
                args = (
                    self._batch_trace_id(base_trace, batch_index, len(batches)),
                    list(keys[begin:end]),
                    list(sizes[begin:end]),
                    list(native_buffers[begin:end]),
                )
                if native_user_data:
                    args += (list(native_user_data[begin:end]),)
                result = method(*args)
                if with_transfer_state:
                    if (
                        not isinstance(result, tuple)
                        or len(result) != 2
                        or type(result[1]) is not bool
                    ):
                        raise RuntimeError("invalid native KVMeta transfer state")
                    code, may_be_inflight = result
                    if _is_ok_code(self._pybind, code) and may_be_inflight:
                        raise RuntimeError(
                            "successful KVMeta transfer is still in flight"
                        )
                else:
                    code = result
            except Exception as error:
                raise KvMetaObjectClientError(
                    operation,
                    type(error).__name__,
                    unknown_outcome=operation == "save",
                    batch_index=batch_index,
                    batch_count=len(batches),
                    batch_start=begin,
                    batch_size=end - begin,
                    completed_items=begin,
                ) from error
            if not _is_ok_code(self._pybind, code):
                raise KvMetaObjectClientError(
                    operation,
                    code,
                    unknown_outcome=(
                        operation == "save"
                        and _mutation_outcome_is_unknown(self._pybind, code)
                    ),
                    batch_index=batch_index,
                    batch_count=len(batches),
                    batch_start=begin,
                    batch_size=end - begin,
                    completed_items=begin,
                    data_transfer_may_be_inflight=may_be_inflight,
                )

    def _native_user_data(self, entry):
        value = self._pybind.KvMetaObjectUserData()
        if entry is None:
            return value
        userdata1, userdata2 = entry
        if userdata1 is not None:
            if type(userdata1) is not int or not -(1 << 31) <= userdata1 <= _MAX_INT32:
                raise ValueError("KVMeta userdata1 must be a signed 32-bit integer")
            value.userdata1 = userdata1
        if userdata2 is not None:
            if not isinstance(userdata2, str) or _utf8_size(userdata2, "KVMeta userdata2") > KV_META_MAX_OBJECT_USERDATA2_BYTES:
                raise ValueError("KVMeta userdata2 must be a string of at most 256 UTF-8 bytes")
            value.userdata2 = userdata2
        return value

    @staticmethod
    def _buffers_from_tensors(
        keys: Any, tensors: Any
    ) -> Tuple[KvMetaObjectBuffer, ...]:
        materialized_keys = _snapshot_sequence(keys, "KVMeta keys")
        materialized_tensors = _snapshot_sequence(tensors, "KVMeta tensors")
        if len(materialized_keys) != len(materialized_tensors):
            raise ValueError("KVMeta keys and tensors length mismatch")
        return tuple(
            KvMetaObjectBuffer.from_tensor(key, tensor)
            for key, tensor in zip(materialized_keys, materialized_tensors)
        )

    def save(
        self,
        keys: Sequence[str],
        tensors: Sequence[Any],
        *,
        trace_id: Optional[str] = None,
    ) -> None:
        self.save_buffers(self._buffers_from_tensors(keys, tensors), trace_id=trace_id)

    def save_with_user_data(self, keys, tensors, user_data, *, trace_id=None) -> None:
        self._invoke_buffers("save", self._buffers_from_tensors(keys, tensors), trace_id, user_data)

    def load(
        self,
        keys: Sequence[str],
        tensors: Sequence[Any],
        *,
        trace_id: Optional[str] = None,
    ) -> None:
        self.load_buffers(self._buffers_from_tensors(keys, tensors), trace_id=trace_id)

    def save_buffers(
        self,
        objects: Sequence[KvMetaObjectBuffer],
        *,
        trace_id: Optional[str] = None,
    ) -> None:
        self._invoke_buffers("save", objects, trace_id)

    def load_buffers(
        self,
        objects: Sequence[KvMetaObjectBuffer],
        *,
        trace_id: Optional[str] = None,
    ) -> None:
        self._invoke_buffers("load", objects, trace_id)

    def remove(self, keys: Sequence[str], *, trace_id: Optional[str] = None) -> None:
        materialized = _snapshot_sequence(keys, "KVMeta remove keys")
        if not materialized:
            return
        unique = set()
        for index, key in enumerate(materialized):
            _bounded_text(key, f"keys[{index}]", KV_META_MAX_KEY_BYTES)
            if key in unique:
                raise ValueError("KVMeta remove keys must be unique")
            unique.add(key)

        batches = [
            (begin, min(begin + KV_META_MAX_BATCH_ITEMS, len(materialized)))
            for begin in range(0, len(materialized), KV_META_MAX_BATCH_ITEMS)
        ]
        base_trace = self._resolve_trace_id("remove", trace_id)
        client = self._client_snapshot()
        completed = 0
        for batch_index, (begin, end) in enumerate(batches):
            try:
                code = client.Remove(
                    self._batch_trace_id(base_trace, batch_index, len(batches)),
                    list(materialized[begin:end]),
                )
            except Exception as error:
                raise KvMetaObjectClientError(
                    "remove",
                    type(error).__name__,
                    unknown_outcome=True,
                    batch_index=batch_index,
                    batch_count=len(batches),
                    batch_start=begin,
                    batch_size=end - begin,
                    completed_items=completed,
                ) from error
            if not _is_ok_code(self._pybind, code):
                raise KvMetaObjectClientError(
                    "remove",
                    code,
                    unknown_outcome=_remove_outcome_is_unknown(self._pybind, code),
                    batch_index=batch_index,
                    batch_count=len(batches),
                    batch_start=begin,
                    batch_size=end - begin,
                    completed_items=completed,
                )
            completed += end - begin

    def native_object_api(self):
        """Own a native exact-object save handle to this registered client."""
        return self._client_snapshot().native_object_api()

    def get_object_meta(
        self, key: str, timeout_ms: int, *, trace_id: Optional[str] = None
    ):
        """Return ObjectMeta or None using the existing native metadata client."""
        return self._get_object_meta(key, timeout_ms, trace_id, native_load=False)

    @property
    def supports_native_object_load(self) -> bool:
        return getattr(self._pybind, "KV_META_OBJECT_NATIVE_LOAD_VERSION", None) == 1

    def get_object_meta_with_native_load(
        self, key: str, timeout_ms: int, *, trace_id: Optional[str] = None
    ):
        """Return (ObjectMeta, load capability) from one metadata lookup."""
        return self._get_object_meta(key, timeout_ms, trace_id, native_load=True)

    def _get_object_meta(self, key, timeout_ms, trace_id, *, native_load):
        _bounded_text(key, "KVMeta object key", KV_META_MAX_KEY_BYTES)
        _positive_int(timeout_ms, "KVMeta lookup timeout_ms", KV_META_MAX_CALL_TIMEOUT_MS)
        trace_id = self._resolve_trace_id("get_object_meta", trace_id)
        client = self._client_snapshot()
        method = "get_object_meta_with_native_load" if native_load else "get_object_meta"
        lookup = getattr(client, method, None)
        if getattr(self._pybind, "KV_META_OBJECT_METADATA_VERSION", None) != 1 or not callable(lookup):
            raise ImportError("installed kvcm_py_client lacks native object metadata lookup")
        try:
            code, meta, *handle = lookup(key, timeout_ms, trace_id=trace_id)
        except Exception as error:
            raise KvMetaObjectClientError(
                "get_object_meta", type(error).__name__, data_transfer_may_be_inflight=False
            ) from error
        if not _is_ok_code(self._pybind, code):
            raise KvMetaObjectClientError("get_object_meta", code, data_transfer_may_be_inflight=False)
        if native_load:
            return meta, handle[0]
        return meta

    def load_from_meta(self, meta, buffer: Any, *, trace_id: Optional[str] = None) -> None:
        """Read the object location obtained from this client's get_object_meta."""
        if not isinstance(meta, self._pybind.ObjectMeta):
            raise TypeError("meta must be a KVCM ObjectMeta")
        if not isinstance(buffer, (KvMetaObjectBuffer, KvMetaObjectSegments)):
            buffer = KvMetaObjectBuffer.from_tensor("read", buffer)
        if buffer.nbytes != meta.size_bytes:
            raise ValueError("KVMeta read buffer must match ObjectMeta.size_bytes")
        block = self._native_buffer(buffer)
        trace_id = self._resolve_trace_id("load", trace_id)
        client = self._client_snapshot()
        try:
            code, may_be_inflight = client.load_from_meta(meta, block, trace_id=trace_id)
        except Exception as error:
            raise KvMetaObjectClientError("load", type(error).__name__) from error
        if not _is_ok_code(self._pybind, code):
            raise KvMetaObjectClientError(
                "load", code, data_transfer_may_be_inflight=may_be_inflight
            )

    def update_addresses(self, addresses: Sequence[str]) -> None:
        """Replace metadata endpoints without recreating transfer resources.

        The discovery caller owns refresh cadence and must retain its previous
        endpoint set on failure. Existing calls finish on their old snapshot.
        """
        validated = replace(self.config, addresses=addresses).addresses
        client = self._client_snapshot()
        update = getattr(client, "UpdateMetadataAddresses", None)
        if (
            getattr(self._pybind, "KV_META_OBJECT_ADDRESS_UPDATE_VERSION", None) != 1
            or not callable(update)
        ):
            raise ImportError("installed kvcm_py_client lacks metadata address updates")
        try:
            code = update(list(validated))
        except Exception as error:
            raise KvMetaObjectClientError(
                "update_addresses", type(error).__name__, data_transfer_may_be_inflight=False
            ) from error
        if not _is_ok_code(self._pybind, code):
            raise KvMetaObjectClientError(
                "update_addresses", code, data_transfer_may_be_inflight=False
            )

    def close(self) -> None:
        """Close once; native Close drains admitted operations.

        Unconfirmed transfer or deregistration raises. Retain any external
        allocation pool until process exit. Native ownership retains the
        registered buffers. Subsequent GPU registrations require a restart.
        """

        with self._close_condition:
            while self._closing:
                self._close_condition.wait()
            if self._closed:
                return
            self._closing = True
            client = self._client
            self._client = None
        try:
            client.Close()
        finally:
            # Native state must be released before the registered-memory owner.
            client = None
            self._registration_owner = None
            self._gpu_registration_owners = ()
            with self._close_condition:
                self._closed = True
                self._closing = False
                self._close_condition.notify_all()

    def __enter__(self) -> "KvMetaObjectClient":
        self._client_snapshot()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is None:
            self.close()
            return
        try:
            self.close()
        except Exception as error:
            _LOGGER.warning(
                "KVCM close failed while preserving an active exception "
                "(exception_type=%s)",
                type(error).__name__,
            )
