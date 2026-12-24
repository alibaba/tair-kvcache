import orjson
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Queue
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import zmq

from kv_cache_manager.py_connector.common.logger import logger


_LOAD_HISTORY_SIZE = 8192
_QUERY_SAVES = b"saves:"
_ACK_SAVES = b"ack-saves:"
_UNSUPPORTED = b"?"
_RETRY = b"retry"


def resolve_query_port(event_port: int, query_port: Optional[int]) -> int:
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


CoordinateEventUnion = Union[
    SendBlockFinishedEvent, LoadBlockFinishedEvent, SendBlockStartEvent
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
    success_mask: List[bool] = field(default_factory=list)

    def add_new_rank(self, tp_rank: int, is_successes: List[bool]) -> None:
        if tp_rank in self.result_per_rank:
            return
        self.result_per_rank[tp_rank] = is_successes

    def get_size(self) -> int:
        return len(self.result_per_rank)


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
        self._query_port = resolve_query_port(base_port, query_port)
        self._tp_world_size = tp_world_size

        self._finished_loading: List[LoadCompletion] = []
        self._loading_history: OrderedDict[LoadId, None] = OrderedDict()
        self._finished_loading_lock = threading.Lock()
        self._finished_saving: List[RunningId] = []
        self._finished_saving_lock = threading.Lock()
        self._save_notifications: Dict[int, Set[str]] = {
            rank: set() for rank in range(1, tp_world_size)
        }
        self._on_finished_callback = on_finished_callback
        self._closed = threading.Event()
        self._listeners: List[threading.Thread] = []
        try:
            self._start_listener(zmq.REP, self._query_port, self._serve_queries)
            self._start_listener(zmq.PULL, self._base_port, self._receive_events)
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
                    socket.linger = 0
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

    def close(self) -> None:
        self._closed.set()
        for listener in self._listeners:
            listener.join()

    def publish_finished_saving(self, request_ids: Set[str]) -> None:
        """Publish settled request retirements independently for each peer."""
        if request_ids:
            with self._finished_saving_lock:
                for pending in self._save_notifications.values():
                    pending.update(request_ids)

    def _query_reply(self, command: bytes) -> bytes:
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
                command = query.recv()
                try:
                    reply = self._query_reply(command)
                except Exception:
                    # REP owes a reply even when one handler fails. Keep both
                    # listeners alive and let the peer retry without retiring IDs.
                    logger.exception("TP coordinator could not handle query")
                    reply = _RETRY
                query.send(reply)

    def _receive_events(self, socket: zmq.Socket) -> None:
        running_load: Dict[LoadId, LoadContext] = {}
        running_save: Dict[RunningId, SaveContext] = {}
        # Buffer for SendBlockFinishedEvent that arrives before SendBlockStartEvent
        pending_save_finishes: Dict[RunningId, List[SendBlockFinishedEvent]] = {}

        def complete_save_if_ready(
            save_id: RunningId,
        ) -> None:
            save_context = running_save.get(save_id)
            if save_context is None:
                return
            if save_context.get_size() != self._tp_world_size:
                return
            save_context = running_save.pop(save_id)
            try:
                self._on_finished_callback(save_id.write_session_id, save_context)
            except Exception:
                logger.exception(
                    "could not finalize write session %s", save_id.write_session_id
                )
            with self._finished_saving_lock:
                self._finished_saving.append(save_id)

        while not self._closed.is_set():
            if not socket.poll(100):
                continue
            raw_msg = socket.recv()
            # logger.warning("[coordinator] received msg: %s", raw_msg)
            try:
                msg = CoordinateMsgSerializer.loads(raw_msg)
            except Exception as e:
                logger.warning(
                    "[coordinator] received msg load failed: %s, error: %s", raw_msg, e
                )
                continue

            if isinstance(msg.content, SendBlockStartEvent):
                content: SendBlockStartEvent = msg.content
                save_id = RunningId(content.write_session_id, content.request_id)
                if save_id not in running_save:
                    running_save[save_id] = SaveContext(content.locations)

                # Merge any buffered finish events that arrived before this start
                if save_id in pending_save_finishes:
                    for finish_event in pending_save_finishes.pop(save_id):
                        running_save[save_id].add_new_rank(
                            finish_event.tp_rank, finish_event.is_success_list
                        )

                complete_save_if_ready(save_id)

            elif isinstance(msg.content, SendBlockFinishedEvent):
                content: SendBlockFinishedEvent = msg.content
                save_id = RunningId(content.write_session_id, content.request_id)

                if save_id not in running_save:
                    # Start event hasn't arrived yet, buffer this finish
                    if save_id not in pending_save_finishes:
                        pending_save_finishes[save_id] = []
                    pending_save_finishes[save_id].append(content)
                else:
                    running_save[save_id].add_new_rank(
                        content.tp_rank, content.is_success_list
                    )
                    complete_save_if_ready(save_id)
            elif isinstance(msg.content, LoadBlockFinishedEvent):
                content: LoadBlockFinishedEvent = msg.content
                load_id = LoadId(content.request_id, content.epoch)
                if load_id in self._loading_history:
                    continue
                if load_id not in running_load:
                    running_load[load_id] = LoadContext()
                load_ctx = running_load[load_id]
                load_ctx.add_new_rank(content)
                if load_ctx.get_size() == self._tp_world_size:
                    running_load.pop(load_id)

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
            else:
                logger.warning("[coordinator] received wrong msg: %s", msg)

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
        self._query_port = resolve_query_port(port, query_port)
        self._lock = threading.Lock()
        self._query_lock = threading.Lock()
        self._query_socket: Optional[zmq.Socket] = None

        self._zmq_context = zmq.Context()
        # all rank need report finishing (include rank0)
        socket = self._zmq_context.socket(zmq.PUSH)
        socket.sndtimeo = 1000
        socket.connect("tcp://%s:%d" % (self._host_ip, self._port))
        self._socket = socket

    def send(self, param: bytes) -> None:
        with self._lock:
            self._socket.send(param)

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
                reply = socket.recv()
                return None if reply == _RETRY else reply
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
        if self._query_socket is not None:
            self._query_socket.close()
        self._socket.close(linger=0)
        self._zmq_context.term()
