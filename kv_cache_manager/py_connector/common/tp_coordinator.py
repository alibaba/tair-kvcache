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
    ) -> None:
        self._tp_world_size = tp_world_size

        self._finished_loading: List[LoadCompletion] = []
        self._loading_history: OrderedDict[LoadId, None] = OrderedDict()
        self._finished_loading_lock = threading.Lock()
        self._finished_saving: List[RunningId] = []
        self._finished_saving_lock = threading.Lock()
        self._on_finished_callback = on_finished_callback
        self._closed = threading.Event()
        ready: Queue[Optional[Exception]] = Queue(maxsize=1)
        endpoint = f"tcp://{host_ip}:{base_port}"

        def listen() -> None:
            bound = False
            try:
                with zmq.Context() as context, context.socket(zmq.PULL) as socket:
                    socket.linger = 0
                    socket.bind(endpoint)
                    ready.put(None)
                    bound = True
                    self._receive_events(socket)
            except Exception as exc:
                if not bound:
                    ready.put(exc)
                else:
                    logger.exception("TP coordinator listener failed on %s", endpoint)
                    self._closed.set()

        self._listener = threading.Thread(target=listen, daemon=True)
        self._listener.start()
        error = ready.get()
        if error is not None:
            self._listener.join()
            raise RuntimeError(
                f"could not bind TP coordinator endpoint {endpoint}"
            ) from error

        logger.warning("TairKvCacheConnector coordinator started")

    def close(self) -> None:
        self._closed.set()
        self._listener.join()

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
    def __init__(self, host_ip: str, port: int) -> None:
        self._lock = threading.Lock()
        self._zmq_context = zmq.Context()
        socket = self._zmq_context.socket(zmq.PUSH)
        socket.sndtimeo = 1000
        socket.connect(f"tcp://{host_ip}:{port}")
        self._socket = socket

    def send(self, param: bytes) -> None:
        with self._lock:
            self._socket.send(param)

    def close(self) -> None:
        self._socket.close(linger=0)
        self._zmq_context.term()
