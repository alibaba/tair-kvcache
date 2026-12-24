import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from queue import Queue
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import orjson
import zmq

from kv_cache_manager.py_connector.common.logger import logger
from kv_cache_manager.py_connector.common.manager_client import WriteCleanupExpired


_LOAD_HISTORY_SIZE = 8192
_SAVE_HISTORY_SIZE = 8192
_MAX_WRITE_SESSIONS = 256
_WRITE_SETTLEMENT_WORKERS = 4
_RANK_DRAIN_GRACE_SECONDS = 3.0
_EVENT_TIMEOUT_MS = 1000
WRITE_CLEANUP_SECONDS = 2.0
_REGISTRATION_TIMEOUT_MS = 100
_DRAIN_REPLAY_SECONDS = 2 * _EVENT_TIMEOUT_MS / 1000 + 0.1
_QUERY_DRAIN = b"drained"
_EVENT_OK = b"ok"
_EVENT_REJECTED = b"rejected"
_QUERY_SAVES = b"saves:"
_ACK_SAVES = b"ack-saves:"
_UNSUPPORTED = b"?"


def _query_port(event_port: int, query_port: Optional[int]) -> int:
    port = event_port + 1 if query_port is None else query_port
    if not (1 <= event_port <= 65535 and 1 <= port <= 65535 and port != event_port):
        raise ValueError("coordinator event and query ports must be distinct TCP ports")
    return port


@dataclass
class SendBlockStartEvent:
    request_id: str
    write_session_id: str
    # Manager CacheLocation dicts, one per block to save.
    locations: List[Dict[str, Any]] = field(default_factory=list)
    type: str = "SendBlockStartEvent"


@dataclass
class RegisterSavesEvent:
    saves: List[SendBlockStartEvent]
    type: str = "RegisterSavesEvent"


@dataclass
class SendBlockFinishedEvent:
    request_id: str
    tp_rank: int
    write_session_id: str
    is_success_list: List[bool] = field(default_factory=list)
    remote_uris: List[str] = field(default_factory=list)
    type: str = "SendBlockFinishedEvent"


@dataclass
class LoadBlockFinishedEvent:
    request_id: str
    tp_rank: int
    epoch: int
    failed_block_idxs: List[int] = field(default_factory=list)
    type: str = "LoadBlockFinishedEvent"
    load_failed: bool = False


@dataclass
class RankDrainedEvent:
    tp_rank: int
    type: str = "RankDrainedEvent"


@dataclass
class RankProgressEvent:
    tp_rank: int
    type: str = "RankProgressEvent"


CoordinateEventUnion = Union[
    SendBlockFinishedEvent,
    LoadBlockFinishedEvent,
    SendBlockStartEvent,
    RankDrainedEvent,
    RankProgressEvent,
    RegisterSavesEvent,
]


@dataclass
class CoordinateMessage:
    send_time: float
    content: CoordinateEventUnion
    create_time: float = field(default_factory=time.time)


msg_type_mapping: Dict[str, type] = {
    "SendBlockStartEvent": SendBlockStartEvent,
    "SendBlockFinishedEvent": SendBlockFinishedEvent,
    "LoadBlockFinishedEvent": LoadBlockFinishedEvent,
    "RankDrainedEvent": RankDrainedEvent,
    "RankProgressEvent": RankProgressEvent,
    "RegisterSavesEvent": RegisterSavesEvent,
}


class CoordinateMsgSerializer:
    @staticmethod
    def dumps(obj: CoordinateMessage) -> bytes:
        return orjson.dumps(obj)

    @staticmethod
    def loads(input_bytes: bytes) -> CoordinateMessage:
        msg_dict = orjson.loads(input_bytes)
        msg_type_str = msg_dict["content"]["type"]
        msg_type = msg_type_mapping[msg_type_str]
        content = msg_type(**msg_dict["content"])
        if isinstance(content, RegisterSavesEvent):
            content.saves = [SendBlockStartEvent(**item) for item in content.saves]
        return CoordinateMessage(
            send_time=msg_dict["send_time"],
            create_time=msg_dict["create_time"],
            content=content,
        )


@dataclass(frozen=True)
class RunningId:
    write_session_id: str
    request_id: str


@dataclass(frozen=True)
class LoadId:
    request_id: str
    epoch: int


@dataclass
class LoadCompletion:
    load_id: LoadId
    failed_block_idxs: List[int]
    load_failed: bool = False


@dataclass
class LoadContext:
    finished_rank: Set[int] = field(default_factory=set)
    # Union of the per-rank failed vLLM block ids. A rank whose loads all
    # succeed reports an empty list, so keeping only the last-arriving
    # event's list silently dropped the other ranks' failures whenever a
    # success event arrived last -- at tp >= 2 a partially failed load was
    # then never reported to vLLM, which went on to compute on unwritten
    # KV blocks.
    failed_block_idxs: List[int] = field(default_factory=list)

    load_failed: bool = False

    def add_new_rank(self, event: LoadBlockFinishedEvent) -> None:
        if event.tp_rank in self.finished_rank:
            return
        self.finished_rank.add(event.tp_rank)
        self.failed_block_idxs.extend(event.failed_block_idxs)
        self.load_failed |= event.load_failed

    def get_size(self) -> int:
        return len(self.finished_rank)


@dataclass
class SaveContext:
    # Manager CacheLocation dicts, one per block to save.
    locations: List[Dict[str, Any]]
    result_per_rank: Dict[int, List[bool]] = field(default_factory=dict)
    cancelled: bool = False
    cleanup_deadline: Optional[Callable[[], Optional[float]]] = None

    def add_new_rank(self, tp_rank: int, is_successes: List[bool]) -> None:
        if tp_rank in self.result_per_rank:
            return
        self.result_per_rank[tp_rank] = is_successes

    def get_size(self) -> int:
        return len(self.result_per_rank)


class EventRejected(RuntimeError):
    """The coordinator explicitly declined ownership of the event."""


class EventDeliveryError(RuntimeError):
    """Event delivery could not be confirmed."""

    def __init__(self, possibly_delivered: bool) -> None:
        super().__init__("TP coordinator event delivery could not be confirmed")
        self.possibly_delivered = possibly_delivered


class TpCoordinatorServer:
    def __init__(
        self,
        host_ip: str,
        base_port: int,
        tp_world_size: int,
        on_finished_callback: Callable[[str, SaveContext], None],
        query_port: Optional[int] = None,
    ) -> None:
        self._host_ip = host_ip
        self._base_port = base_port
        self._query_port = _query_port(base_port, query_port)
        self._tp_world_size = tp_world_size

        self._finished_loading: List[LoadCompletion] = []
        self._loading_history: OrderedDict[LoadId, None] = OrderedDict()
        self._finished_loading_lock = threading.Lock()
        self._finished_saving: List[RunningId] = []
        self._settling: Set[RunningId] = set()
        self._finished_saving_lock = threading.Lock()
        self._save_notifications: Dict[int, Set[str]] = {
            rank: set() for rank in range(1, tp_world_size)
        }
        self._on_finished_callback = on_finished_callback
        self._closed = threading.Event()
        self._closing = threading.Event()
        self._rank_progress = threading.Condition()
        self._last_rank_events: Dict[int, float] = {}
        self._drained_ranks: Set[int] = set()
        self._all_ranks_drained = False
        self._cleanup_deadline: Optional[float] = None
        self._skipped_settlements = 0
        self._write_slots = threading.BoundedSemaphore(_MAX_WRITE_SESSIONS)
        self._settlement = ThreadPoolExecutor(
            max_workers=_WRITE_SETTLEMENT_WORKERS,
            thread_name_prefix="kvcm_finish_write",
        )
        self._listeners: List[threading.Thread] = []
        try:
            self._start_listener(zmq.REP, self._query_port, self._serve_queries)
            self._start_listener(zmq.REP, self._base_port, self._receive_events)
        except Exception:
            self.close()
            raise
        logger.warning("TairKvCacheConnector coordinator started")

    def _start_listener(
        self,
        socket_kind: zmq.SocketType,
        port: int,
        serve: Callable[[zmq.Socket], None],
    ) -> None:
        ready: Queue[Optional[Exception]] = Queue(maxsize=1)
        endpoint = f"tcp://{self._host_ip}:{port}"

        def listen() -> None:
            bound = False
            try:
                with zmq.Context() as context, context.socket(socket_kind) as socket:
                    socket.linger = 100
                    socket.bind(endpoint)
                    ready.put(None)
                    bound = True
                    serve(socket)
            except Exception as exc:
                if not bound:
                    ready.put(exc)
                else:
                    logger.exception("TP coordinator listener failed on %s", endpoint)
                    self._closed.set()

        thread = threading.Thread(target=listen, daemon=True)
        thread.start()
        self._listeners.append(thread)
        error = ready.get()
        if error is not None:
            raise RuntimeError(
                f"could not bind TP coordinator endpoint {endpoint}"
            ) from error

    def stop_accepting_writes(self) -> None:
        self._closing.set()

    def close_after_workers(self, io_timeout_seconds: float) -> None:
        self.stop_accepting_writes()
        started = time.monotonic()
        idle_timeout = io_timeout_seconds + _RANK_DRAIN_GRACE_SECONDS
        with self._rank_progress:
            while not self._all_ranks_drained:
                oldest = min(
                    max(started, self._last_rank_events.get(rank, started))
                    for rank in range(self._tp_world_size)
                    if rank not in self._drained_ranks
                )
                idle = time.monotonic() - oldest
                if idle >= idle_timeout:
                    break
                self._rank_progress.wait(timeout=idle_timeout - idle)
        if self._all_ranks_drained:
            # Leave both endpoints available for a lost drain ACK and the
            # scheduler's final observation of the device lifetime boundary.
            self._closed.wait(_DRAIN_REPLAY_SECONDS)
        self.close()
        if not self._all_ranks_drained:
            raise RuntimeError("TP coordinator did not receive all rank drain events")

    def close(self) -> None:
        self._closed.set()
        for listener in self._listeners:
            listener.join()
        if self._cleanup_deadline is None:
            self._cleanup_deadline = time.monotonic() + WRITE_CLEANUP_SECONDS
        self._settlement.shutdown()
        if self._skipped_settlements:
            logger.warning(
                "left %d unsettled writes to Manager expiry", self._skipped_settlements
            )

    def _write_cleanup_deadline(self) -> Optional[float]:
        return self._cleanup_deadline

    def _settle_save(self, save_id: RunningId, save_context: SaveContext) -> None:
        try:
            # Do not start another wave of HTTP calls after the drain budget.
            # An already issued Finish must complete under its original owner.
            if (
                self._cleanup_deadline is not None
                and time.monotonic() >= self._cleanup_deadline
            ):
                raise WriteCleanupExpired("TP settlement cleanup deadline reached")
            save_context.cleanup_deadline = self._write_cleanup_deadline
            self._on_finished_callback(save_id.write_session_id, save_context)
        except WriteCleanupExpired:
            with self._finished_saving_lock:
                self._skipped_settlements += 1
        except Exception:
            logger.exception(
                "could not finalize write session %s", save_id.write_session_id
            )
        finally:
            with self._finished_saving_lock:
                self._finished_saving.append(save_id)
                self._settling.remove(save_id)
                self._write_slots.release()

    def publish_finished_saving(self, request_ids: Set[str]) -> None:
        """Publish settled request retirements independently for each peer."""
        if request_ids:
            with self._finished_saving_lock:
                for pending in self._save_notifications.values():
                    pending.update(request_ids)

    def _query_reply(self, command: bytes) -> bytes:
        if command == _QUERY_DRAIN:
            with self._rank_progress:
                return b"yes" if self._all_ranks_drained else b"no"
        prefix, _, payload = command.partition(b":")
        verb = prefix + b":"
        if verb not in (_QUERY_SAVES, _ACK_SAVES):
            return _UNSUPPORTED
        try:
            rank, request_ids = orjson.loads(payload)
            pending = self._save_notifications[rank]
            request_ids = set(request_ids)
        except (ValueError, KeyError, TypeError):
            return _UNSUPPORTED
        with self._finished_saving_lock:
            if verb == _ACK_SAVES:
                pending.difference_update(request_ids)
                return b"ok"
            # A rank may have received only part of the metadata. Retain all
            # notices until the rank explicitly acknowledges the ones it saw.
            finished = pending & request_ids
        return orjson.dumps(list(finished))

    def _serve_queries(self, query: zmq.Socket) -> None:
        while not self._closed.is_set():
            if query.poll(100):
                query.send(self._query_reply(query.recv()))

    def _receive_events(self, socket: zmq.Socket) -> None:
        running_load: Dict[LoadId, LoadContext] = {}
        running_save: Dict[RunningId, SaveContext] = {}
        pending_save_finishes: Dict[RunningId, SaveContext] = {}
        save_history: OrderedDict[RunningId, None] = OrderedDict()
        drained_ranks: Set[int] = set()

        def settle(save_id: RunningId) -> None:
            save_history[save_id] = None
            if len(save_history) > _SAVE_HISTORY_SIZE:
                save_history.popitem(last=False)
            with self._finished_saving_lock:
                self._settling.add(save_id)
            self._settlement.submit(
                self._settle_save, save_id, running_save.pop(save_id)
            )

        def is_settled(save_id: RunningId) -> bool:
            if save_id in save_history:
                return True
            with self._finished_saving_lock:
                return save_id in self._settling

        def register(content: SendBlockStartEvent) -> bool:
            save_id = RunningId(content.write_session_id, content.request_id)
            if is_settled(save_id) or save_id in running_save:
                return True
            if self._closing.is_set() or not self._write_slots.acquire(blocking=False):
                return False
            context = pending_save_finishes.pop(save_id, SaveContext([]))
            context.locations = content.locations
            running_save[save_id] = context
            if context.get_size() == self._tp_world_size:
                settle(save_id)
            return True

        def receive(content: CoordinateEventUnion) -> bytes:
            if isinstance(content, RegisterSavesEvent):
                accepted = [
                    register(save) for save in content.saves[:_MAX_WRITE_SESSIONS]
                ]
                accepted.extend([False] * (len(content.saves) - len(accepted)))
                return orjson.dumps(accepted)
            if isinstance(content, SendBlockStartEvent):
                return _EVENT_OK if register(content) else _EVENT_REJECTED

            rank = content.tp_rank
            if not 0 <= rank < self._tp_world_size:
                return _EVENT_REJECTED
            if isinstance(content, RankDrainedEvent):
                self._closing.set()
                drained_ranks.add(rank)
                return _EVENT_OK
            if isinstance(content, RankProgressEvent):
                return _EVENT_OK if rank not in drained_ranks else _EVENT_REJECTED
            if rank in drained_ranks:
                return _EVENT_REJECTED

            if isinstance(content, SendBlockFinishedEvent):
                save_id = RunningId(content.write_session_id, content.request_id)
                if is_settled(save_id):
                    return _EVENT_OK
                context = running_save.get(save_id)
                if context is None:
                    if save_id not in pending_save_finishes:
                        if len(pending_save_finishes) >= _MAX_WRITE_SESSIONS:
                            return _EVENT_REJECTED
                        pending_save_finishes[save_id] = SaveContext([])
                    context = pending_save_finishes[save_id]
                context.add_new_rank(rank, content.is_success_list)
                if (
                    save_id in running_save
                    and context.get_size() == self._tp_world_size
                ):
                    settle(save_id)
                return _EVENT_OK

            load_id = LoadId(content.request_id, content.epoch)
            if load_id not in self._loading_history:
                load_ctx = running_load.setdefault(load_id, LoadContext())
                load_ctx.add_new_rank(content)
                if load_ctx.get_size() == self._tp_world_size:
                    del running_load[load_id]
                    with self._finished_loading_lock:
                        self._finished_loading.append(
                            LoadCompletion(
                                load_id,
                                load_ctx.failed_block_idxs,
                                load_ctx.load_failed,
                            )
                        )
                        self._loading_history[load_id] = None
                        if len(self._loading_history) > _LOAD_HISTORY_SIZE:
                            self._loading_history.popitem(last=False)
            return _EVENT_OK

        while not self._closed.is_set():
            if not socket.poll(100):
                continue
            raw_msg = socket.recv()
            try:
                msg = CoordinateMsgSerializer.loads(raw_msg)
            except (ValueError, KeyError, TypeError):
                logger.exception("could not decode TP coordinator event")
                socket.send(_EVENT_REJECTED)
                continue
            reply = receive(msg.content)
            if reply == _EVENT_OK and not isinstance(
                msg.content, (SendBlockStartEvent, RegisterSavesEvent)
            ):
                drained = len(drained_ranks) == self._tp_world_size
                if drained:
                    if self._cleanup_deadline is None:
                        self._cleanup_deadline = (
                            time.monotonic() + WRITE_CLEANUP_SECONDS
                        )
                    # A drain follows local I/O and every completion exchange.
                    for save_id in list(running_save):
                        running_save[save_id].cancelled = True
                        settle(save_id)
                with self._rank_progress:
                    self._all_ranks_drained = drained
                    rank = msg.content.tp_rank
                    if isinstance(msg.content, RankDrainedEvent):
                        self._drained_ranks.add(rank)
                        self._last_rank_events.pop(rank, None)
                    else:
                        self._last_rank_events[rank] = time.monotonic()
                    self._rank_progress.notify_all()
            socket.send(reply)

        if running_save:
            logger.error(
                "TP coordinator stopped with %d unresolved write leases and drained ranks %s",
                len(running_save),
                sorted(drained_ranks),
            )

    def drain_finished_tasks(self) -> Tuple[List[RunningId], List[LoadCompletion]]:
        """Drain the barrier and its failures together with their generation."""
        with self._finished_loading_lock:
            finished_loading, self._finished_loading = self._finished_loading, []
        with self._finished_saving_lock:
            finished_saving, self._finished_saving = self._finished_saving, []
        return finished_saving, finished_loading


class TpCoordinatorClient:
    def __init__(
        self, host_ip: str, port: int, query_port: Optional[int] = None
    ) -> None:
        self._host_ip = host_ip
        self._port = port
        self._query_port = _query_port(port, query_port)
        self._lock = threading.Lock()
        self._query_lock = threading.Lock()
        self._query_socket: Optional[zmq.Socket] = None

        self._zmq_context = zmq.Context()
        self._event_socket: Optional[zmq.Socket] = None
        self._completion_error: Optional[Exception] = None

    def _exchange_event(
        self, payload: bytes, timeout_ms: int = _EVENT_TIMEOUT_MS
    ) -> bytes:
        socket = self._event_socket
        sent = False
        deadline = time.monotonic() + timeout_ms / 1000
        try:
            if socket is None:
                socket = self._zmq_context.socket(zmq.REQ)
                socket.linger = 0
                socket.immediate = 1
                socket.connect(f"tcp://{self._host_ip}:{self._port}")
                self._event_socket = socket
            socket.sndtimeo = max(0, math.ceil((deadline - time.monotonic()) * 1000))
            socket.send(payload)
            sent = True
            socket.rcvtimeo = max(0, math.ceil((deadline - time.monotonic()) * 1000))
            reply = socket.recv()
        except zmq.ZMQError as exc:
            if socket is not None:
                socket.close()
            self._event_socket = None
            raise EventDeliveryError(possibly_delivered=sent) from exc
        if reply == _EVENT_REJECTED:
            raise EventRejected("TP coordinator rejected event")
        return reply

    def register_saves(self, saves: List[SendBlockStartEvent]) -> List[bool]:
        message = CoordinateMessage(time.time(), RegisterSavesEvent(saves))
        payload = CoordinateMsgSerializer.dumps(message)
        with self._lock:
            reply = self._exchange_event(payload, _REGISTRATION_TIMEOUT_MS)
        try:
            result = orjson.loads(reply)
        except ValueError as exc:
            raise EventDeliveryError(possibly_delivered=True) from exc
        if (
            not isinstance(result, list)
            or len(result) != len(saves)
            or any(type(accepted) is not bool for accepted in result)
        ):
            raise EventDeliveryError(possibly_delivered=True)
        return result

    def _send_event(self, payload: bytes) -> None:
        if self._exchange_event(payload) != _EVENT_OK:
            raise EventDeliveryError(possibly_delivered=True)

    def send(self, payload: bytes, *, completion: bool = False) -> None:
        with self._lock:
            try:
                try:
                    self._send_event(payload)
                except EventDeliveryError:
                    if not completion:
                        raise
                    # Completion verdicts are idempotent per rank; write
                    # ownership transfer has a different retry contract.
                    self._send_event(payload)
            except (EventDeliveryError, EventRejected) as exc:
                if completion and self._completion_error is None:
                    self._completion_error = exc
                    logger.exception("could not deliver TP completion")
                raise

    def raise_if_completion_failed(self) -> None:
        error = self._completion_error
        if error is not None:
            raise RuntimeError("TP completion delivery failed") from error

    def rank_drained(self, rank: int) -> None:
        message = CoordinateMessage(time.time(), RankDrainedEvent(rank))
        self.send(CoordinateMsgSerializer.dumps(message), completion=True)

    def rank_progress(self, rank: int) -> None:
        message = CoordinateMessage(time.time(), RankProgressEvent(rank))
        self.send(CoordinateMsgSerializer.dumps(message))

    def ranks_drained(self, timeout_ms: int = 100) -> bool:
        return self._ask(_QUERY_DRAIN, timeout_ms) == b"yes"

    def _ask(self, command: bytes, timeout_ms: int) -> Optional[bytes]:
        with self._query_lock:
            socket = self._query_socket
            if socket is None:
                socket = self._zmq_context.socket(zmq.REQ)
                socket.linger = 0
                socket.connect(f"tcp://{self._host_ip}:{self._query_port}")
                self._query_socket = socket
            socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
            socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
            try:
                socket.send(command)
                return socket.recv()
            except zmq.Again:
                # A timed-out REQ socket still owes a reply.
                socket.close()
                self._query_socket = None
                return None

    def finished_saves(
        self, rank: int, request_ids: Set[str], timeout_ms: int = 1000
    ) -> Optional[Set[str]]:
        """Read settled requests. None indicates the endpoint did not reply."""
        reply = self._ask(
            _QUERY_SAVES + orjson.dumps([rank, list(request_ids)]), timeout_ms
        )
        if reply is None:
            return None
        if reply == _UNSUPPORTED:
            raise RuntimeError("TP coordinator does not support retirement queries")
        return set(orjson.loads(reply))

    def acknowledge_finished_saves(
        self, rank: int, request_ids: Set[str], timeout_ms: int = 1000
    ) -> bool:
        reply = self._ask(
            _ACK_SAVES + orjson.dumps([rank, list(request_ids)]), timeout_ms
        )
        if reply is None:
            return False
        if reply != b"ok":
            raise RuntimeError(
                "TP coordinator did not accept retirement acknowledgment"
            )
        return True

    def close(self) -> None:
        with self._lock, self._query_lock:
            if self._query_socket is not None:
                self._query_socket.close()
            if self._event_socket is not None:
                self._event_socket.close()
            self._zmq_context.term()
