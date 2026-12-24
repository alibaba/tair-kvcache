"""Shared test stubs: make ``v1_connector`` importable without vLLM/CUDA/pybind.

``v1_connector`` imports vLLM, the compiled ``kvcm_py_client`` and several
third-party runtime deps (torch, triton, orjson, zmq, requests) at module
level. For pure-logic unit tests we register lightweight stand-ins in
``sys.modules`` *before* the first import, then build connector instances via
``__new__`` with only the attributes the code under test reads. No production
module is modified; real modules are preferred whenever they are importable
(e.g. on a dev machine with a full vLLM venv).
"""

import importlib.util
import json
import sys
import threading
import types
from dataclasses import dataclass, field
from typing import Any, Optional
from unittest.mock import MagicMock

#: Modules this run replaced with stand-ins (empty when the real deps are
#: importable). Tests that need real behaviour (e.g. an actual torch tensor)
#: skip on membership instead of failing against MagicMocks.
STUBBED: set = set()


def _module(name: str) -> Any:
    """Return (or register) the stub module; Any because the whole point of
    this helper is dynamic attribute injection that no static type
    describes."""
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
    return mod


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _stub_third_party():
    """Register stand-ins for third-party deps missing from the environment
    (the open-source CI runs these tests without torch/triton/orjson/zmq/
    requests installed). Real modules always win."""
    # Pure-attribute deps: a MagicMock module is enough because the pure-logic
    # tests never execute tensor/socket/http work at module import time.
    for name in ("torch", "triton", "triton.language", "zmq"):
        if name not in sys.modules and not _importable(name):
            sys.modules[name] = MagicMock(__name__=name)
            STUBBED.add(name.split(".")[0])

    # requests needs real exception classes, not a MagicMock: production code
    # subclasses them (manager_client defines KvCacheManagerHTTPError(
    # requests.HTTPError, AssertionError)), and a MagicMock attribute cannot
    # serve as a base class (metaclass conflict at class-creation time). The
    # stand-in mirrors requests' own hierarchy (RequestException(IOError));
    # the functional entry points stay MagicMocks because the tests patch
    # them (requests.post / requests.Session) before any call.
    if "requests" not in sys.modules and not _importable("requests"):
        req = _module("requests")
        STUBBED.add("requests")

        class _RequestException(IOError):
            """Stand-in for requests.exceptions.RequestException."""

        class _HTTPError(_RequestException):
            pass

        class _ConnectionError(_RequestException):
            pass

        class _Timeout(_RequestException):
            pass

        req.RequestException = _RequestException
        req.HTTPError = _HTTPError
        req.ConnectTimeout = _Timeout
        req.ConnectionError = _ConnectionError
        req.Timeout = _Timeout
        req.Session = MagicMock(name="requests.Session")
        req.post = MagicMock(name="requests.post")
        req.get = MagicMock(name="requests.get")
        # manager_client's annotations reference requests.Response, which is
        # evaluated at import time even when never called.
        req.Response = MagicMock(name="requests.Response")

    # orjson is used functionally (CoordinateMsgSerializer round trips), so
    # the stand-in must actually (de)serialize; stdlib json handles the
    # dataclass payloads via __dict__.
    if "orjson" not in sys.modules and not _importable("orjson"):
        orjson = _module("orjson")
        orjson.dumps = lambda obj: json.dumps(
            obj, default=lambda o: o.__dict__
        ).encode()
        orjson.loads = json.loads


@dataclass(slots=True)
class KVConnectorTransferResults:
    finished_sending: set[str] = field(default_factory=set)
    finished_recving: set[str] = field(default_factory=set)
    failed_recving: set[str] = field(default_factory=set)


@dataclass(slots=True)
class KVConnectorOutput:
    finished_sending: Optional[set[str]] = None
    finished_recving: Optional[set[str]] = None
    invalid_block_ids: set[int] = field(default_factory=set)
    failed_recving: set[str] = field(default_factory=set)


@dataclass(frozen=True, kw_only=True)
class AttentionSpec:
    block_size: int = 16
    real_page_size_bytes: int = 128
    tokens_per_state: int = 1
    cache_role: Optional[str] = None
    kv_quant_mode: int = 0


@dataclass(frozen=True, kw_only=True)
class LayerMLAAttentionSpec(AttentionSpec):
    cache_dtype_str: Optional[str] = None


@dataclass(slots=True)
class KVCacheGroup:
    kv_cache_specs: dict[str, Any]
    block_size: int = 16
    enable_kv_transfer: bool = True
    host_resident: bool = False
    prefix_cacheable: bool = True
    sliding_window_reach: Optional[int] = None
    prefix_replay_tokens: int = 0


def _install_stubs():
    _stub_third_party()
    existing = sys.modules.get("vllm")
    if existing is not None:
        # Either our stub is already in place or the real vLLM is importable;
        # in both cases the connector import will succeed as-is.
        return

    # ---- kv_cache_manager.client.pybind (compiled extension) ----
    pybind = _module("kv_cache_manager.client.pybind")
    kvcm_py_client = MagicMock()
    kvcm_py_client.ClientErrorCode.ER_OK = 0
    pybind.kvcm_py_client = kvcm_py_client

    # ---- kv_cache_manager.py_connector.common._version_info (generated) ----
    version = _module("kv_cache_manager.py_connector.common._version_info")
    version.FULL_VERSION = "0.0.0-test"
    version.GIT_COMMIT = "test"
    version.BUILD_TIME = "test"

    # ---- vllm ----
    vllm = _module("vllm")
    vllm._kvcm_test_stub = True

    config = _module("vllm.config")
    config.VllmConfig = MagicMock
    vllm.config = config

    distributed = _module("vllm.distributed")
    distributed.get_tensor_model_parallel_rank = lambda: 0
    vllm.distributed = distributed
    _module("vllm.distributed.kv_transfer")
    _module("vllm.distributed.kv_transfer.kv_connector")
    _module("vllm.distributed.kv_transfer.kv_connector.v1")
    base = _module("vllm.distributed.kv_transfer.kv_connector.v1.base")

    class KVConnectorRole:
        SCHEDULER = 0
        WORKER = 1

    class KVConnectorMetadata:
        pass

    class KVConnectorBase_V1:
        def __init__(self, vllm_config, role, kv_cache_config=None):
            self._connector_metadata = None

        def _get_connector_metadata(self):
            return self._connector_metadata

        def get_finished(self, finished_req_ids):
            return None, None

        def get_transfer_results(self, finished_req_ids):
            sending, receiving = self.get_finished(finished_req_ids)
            return KVConnectorTransferResults(set(sending or ()), set(receiving or ()))

        def get_block_ids_with_load_errors(self):
            return set()

    class SupportsHMA:
        pass

    base.KVConnectorBase_V1 = KVConnectorBase_V1
    base.KVConnectorMetadata = KVConnectorMetadata
    base.KVConnectorWorkerMetadata = type("KVConnectorWorkerMetadata", (), {})
    base.KVConnectorRole = KVConnectorRole
    base.KVConnectorTransferResults = KVConnectorTransferResults
    base.SupportsHMA = SupportsHMA

    utils = _module("vllm.utils")
    torch_utils = _module("vllm.utils.torch_utils")
    torch_utils.get_kv_cache_torch_dtype = MagicMock()
    network_utils = _module("vllm.utils.network_utils")
    network_utils.get_ip = lambda: "127.0.0.1"
    utils.torch_utils = torch_utils
    utils.network_utils = network_utils

    v1 = _module("vllm.v1")
    kv_cache_interface = _module("vllm.v1.kv_cache_interface")

    class FullAttentionSpec:
        def __init__(self, block_size, page_size_bytes, page_size_padded=None):
            self.block_size = block_size
            self.page_size_padded = page_size_padded
            self.real_page_size_bytes = page_size_bytes
            # Mirror vLLM's AttentionSpec: page_size_bytes returns the padded
            # size when padding is set.
            self.page_size_bytes = (
                page_size_padded if page_size_padded is not None else page_size_bytes
            )

    class MLAAttentionSpec(FullAttentionSpec):
        """Mirrors the real spec's consumed contract: the MLA-only fields
        parse_groups gates on (see vllm_common._check_mla_supported)."""

        def __init__(
            self,
            block_size,
            page_size_bytes,
            page_size_padded=None,
            cache_dtype_str=None,
            compress_ratio=1,
            kv_quant_mode=0,
        ):
            super().__init__(block_size, page_size_bytes, page_size_padded)
            self.cache_dtype_str = cache_dtype_str
            self.compress_ratio = compress_ratio
            self.kv_quant_mode = kv_quant_mode

    class MambaSpec:
        def __init__(self, block_size, page_size_bytes):
            self.block_size = block_size
            self.page_size_bytes = page_size_bytes
            self.real_page_size_bytes = page_size_bytes

    kv_cache_interface.AttentionSpec = AttentionSpec
    kv_cache_interface.KVCacheGroup = KVCacheGroup
    kv_cache_interface.FullAttentionSpec = FullAttentionSpec
    kv_cache_interface.MLAAttentionSpec = MLAAttentionSpec
    kv_cache_interface.MambaSpec = MambaSpec

    _module("vllm.v1.core")
    sched = _module("vllm.v1.core.sched")
    output = _module("vllm.v1.core.sched.output")
    output.SchedulerOutput = MagicMock
    sched.output = output

    outputs = _module("vllm.v1.outputs")
    outputs.KVConnectorOutput = KVConnectorOutput
    v1.kv_cache_interface = kv_cache_interface
    v1.outputs = outputs


_install_stubs()

# Import after stubs are in place.
from kv_cache_manager.py_connector.vllm.vllm_common import (  # noqa: E402
    AttentionGroupMeta,
    StateGroupMeta,
)
from kv_cache_manager.py_connector.vllm.connector_scheduler import ConnectorScheduler  # noqa: E402
from kv_cache_manager.py_connector.vllm.connector_worker import ConnectorWorker  # noqa: E402


from kv_cache_manager.py_connector.vllm.config import TairKvCacheConnectorExtraConfig  # noqa: E402
from kv_cache_manager.py_connector.vllm.metadata import monotonic_clock_domain  # noqa: E402


def make_extra_config(**kwargs: Any) -> TairKvCacheConnectorExtraConfig:
    kwargs.setdefault("instance_id", "inst")
    return TairKvCacheConnectorExtraConfig(
        manager_uri="http://manager.invalid",
        instance_group="test",
        coordinator_base_port=12345,
        **kwargs,
    )


def _make_group_metas(num_groups: int, num_state_groups: int, block_size: int) -> list:
    """Attention groups first, then mamba-style state groups; group_idx is the
    vLLM group index (what block tables are indexed by)."""
    return [
        AttentionGroupMeta(
            group_idx=i, layer_names=[f"l{i}"], block_size=block_size, per_block_bytes=0
        )
        for i in range(num_groups)
    ] + [
        StateGroupMeta(
            group_idx=num_groups + i,
            layer_names=[f"m{i}"],
            block_size=block_size,
            per_block_bytes=0,
            page_size_bytes=0,
        )
        for i in range(num_state_groups)
    ]


def make_connector(
    manager_block_size: int = 16,
    vllm_block_size: Optional[int] = None,
    num_groups: int = 1,
    num_state_groups: int = 0,
    tp_size: int = 1,
) -> ConnectorWorker:
    """Build a bare ConnectorWorker (no __init__) with the minimal state used by
    the pure translation logic under test (block index translation, transfer
    group building).

    ``num_state_groups`` appends that many mamba-style (non-attention) groups
    after the ``num_groups`` attention groups, which is what turns on the
    hybrid-only logic (spec groups, per-block state completeness, hit
    truncation)."""
    conn = ConnectorWorker.__new__(ConnectorWorker)
    conn._manager_block_size = manager_block_size
    # Extra harness attributes the worker itself never declares.
    conn._vllm_block_size = (  # ty: ignore[unresolved-attribute]
        vllm_block_size or manager_block_size
    )
    conn._tp_size = tp_size
    conn._tp_rank = 0
    conn._closing = False
    conn._submission_lock = threading.RLock()
    conn._coordinator_client = MagicMock()
    conn._active_load_epochs = {}
    conn._aborted_loads = set()
    conn._load_errors = set()
    conn._failed_receives = set()
    conn._save_pin_ids = {}
    conn._save_deadlines = {}
    conn._clock_domain = monotonic_clock_domain()
    conn._extra_config = make_extra_config()
    conn._finished_save_pins = set()
    conn._pending_saves = {}
    conn._finish_pending = {}
    conn._peer_finished = threading.Condition()
    conn._peer_retirements = set()
    conn._peer_retirement_thread = None
    conn._peer_retirement_closed = False
    conn._peer_retirement_error = None
    conn._saves_submitted_epoch = None
    conn._saves_accounted_epoch = None
    conn._self_spec_names = {}
    conn._device = "cpu"
    conn._group_metas = _make_group_metas(
        num_groups,
        num_state_groups,
        conn._vllm_block_size,  # ty: ignore[unresolved-attribute]
    )
    conn._num_groups = len(conn._group_metas)
    conn._state_group_idxs = [  # ty: ignore[unresolved-attribute]
        m.group_idx for m in conn._group_metas if isinstance(m, StateGroupMeta)
    ]
    return conn


class FakeLocationQueries:
    """Test double for LocationQueryManager: same produce/consume contract.

    ``locations`` is the manager's answer (None = in flight). The match
    hook's clamped result (store_result) is what the allocation consumes;
    the offset recorded at get time travels with it."""

    def __init__(self, locations: Optional[list] = None) -> None:
        self.locations = locations
        self.in_flight = locations is None
        self._stored: Any = None
        self.last_computed_blocks = 0
        self.rpc_start = None

    def get_locations_for_query(self, request: Any, computed_blocks: int) -> Any:
        self.last_computed_blocks = computed_blocks
        # list(self.locations) is only reached when not in flight.
        return None if self.in_flight else list(self.locations)  # ty: ignore[invalid-argument-type]

    def exposure_start(self, req_id):
        return self.rpc_start

    def store_result(self, req_id, locations):
        self._stored = list(locations)

    def consume_locations(self, req_id):
        if self.in_flight or self._stored is None:
            return None
        result, self._stored = self._stored, None
        return result, self.last_computed_blocks, self.rpc_start

    def invalidate(self, req_id):
        self._stored = None

    def shutdown(self):
        pass


def make_connector_scheduler(
    manager_block_size: int = 16,
    vllm_block_size: Optional[int] = None,
    num_groups: int = 1,
    num_state_groups: int = 0,
    tp_size: int = 1,
    locations=None,
) -> ConnectorScheduler:
    """Build a bare ConnectorScheduler (no __init__) with the scheduler-loop state
    build_connector_meta and friends need, plus a FakeLocationQueries
    answering ``locations`` (None means "still in flight")."""
    from unittest.mock import MagicMock

    core = ConnectorScheduler.__new__(ConnectorScheduler)
    core._manager_block_size = manager_block_size
    core._clock_domain = monotonic_clock_domain()
    core._extra_config = make_extra_config()
    core._vllm_block_size = vllm_block_size or manager_block_size
    core._tp_size = tp_size
    core._group_metas = _make_group_metas(
        num_groups, num_state_groups, core._vllm_block_size
    )
    core._num_groups = len(core._group_metas)
    core._state_group_idxs = [
        m.group_idx for m in core._group_metas if isinstance(m, StateGroupMeta)
    ]
    core._epoch = 0
    core._closing = False
    core._metadata_lock = threading.Lock()
    core._drain_watcher_stop = threading.Event()
    core._workers_drained = threading.Event()
    core._drain_watcher = None
    core._ensure_drain_watcher = MagicMock()
    core._location_query_executor = MagicMock()
    core._tracked = {}
    core._load_failed = set()
    core._load_attempted = set()
    core._waiting_to_load_requests = []
    # The engine's per-request boundary -> page hand-off, filled by
    # _record_state_offers from the scheduler output. Empty until a step hands
    # one over, exactly as in __init__.
    core._kv_cache_manager = None
    core._next_save_pin_id = 0
    core._pinned_saves = {}
    core._waiting_to_save_requests_lock = threading.Lock()
    core._waiting_to_save_requests = []
    core._waiting_to_finish_requests = []
    core._canceled_save_request_ids_lock = threading.Lock()
    core._canceled_save_request_ids = []
    core._pending_write_cancellations = []
    core._http_executor = MagicMock()
    core._cancel_executor = MagicMock()
    core._cancel_executor.submit.side_effect = lambda fn, *args: fn(*args)
    core._cancel_slots = threading.BoundedSemaphore(64)
    core._cancel_deadline = None
    core._skipped_cancellations = 0
    core._manager_client = MagicMock()
    core._coordinator_client = MagicMock()
    core._coordinator_client.register_saves.side_effect = lambda events: (
        [True] * len(events)
    )
    core._location_query_manager = (  # ty: ignore[invalid-assignment]
        FakeLocationQueries(locations)
    )
    return core
