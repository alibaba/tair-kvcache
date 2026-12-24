import orjson
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import zmq

import os

from kv_cache_manager.py_connector.common.logger import logger

_TRACE = os.environ.get("KVCM_TRACE") == "1"

#: How many completed load ids the query socket keeps. Long enough for a rank
#: that polls a few steps late, short enough that a leak cannot grow.
_HISTORY = 8192
#: The query socket lives next to the PUSH/PULL one. Both ends derive it.
_QUERY_PORT_OFFSET = 1
#: The commands the query socket answers, and the marker that keeps the two
#: answers apart from a server that does not know a command: a reply that does
#: not start with ``_ROSTER_MARK`` is not a roster.
_QUERY_LOADS = b"loads"
_QUERY_LOAD_IDS = b"load-ids"
_QUERY_ROSTER = b"roster"
_QUERY_SAVES = b"saves:"
_ROSTER_MARK = b"roster:"
_UNSUPPORTED = b"?"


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


@dataclass
class LoadRequestFinishedEvent:
    request_id: str
    tp_rank: int
    epoch: int
    failed: bool
    type: str = "LoadRequestFinishedEvent"


@dataclass
class StorageConfigsEvent:
    """One instance's storage roster: the ``storage_configs`` string of the
    ``registerInstance`` reply, unparsed. Only the registrant (the scheduler) sees
    that reply and every worker needs it, so it travels here.

    Sent once per instance: the manager freezes the layout at the first
    registration, so the array cannot change afterwards.
    """

    storage_configs: str
    type: str = "StorageConfigsEvent"


CoordinateEventUnion = Union[
    SendBlockFinishedEvent,
    LoadBlockFinishedEvent,
    LoadRequestFinishedEvent,
    SendBlockStartEvent,
    StorageConfigsEvent,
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
    "LoadRequestFinishedEvent": LoadRequestFinishedEvent,
    "StorageConfigsEvent": StorageConfigsEvent,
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


@dataclass()
class LoadContext:
    finished_rank: Set[int] = field(default_factory=set)
    # Union of the per-rank failed vLLM block ids. A rank whose loads all
    # succeed reports an empty list, so keeping only the last-arriving
    # event's list silently dropped the other ranks' failures whenever a
    # success event arrived last -- at tp >= 2 a partially failed load was
    # then never reported to vLLM, which went on to compute on unwritten
    # KV blocks.
    failed_block_idxs: List[int] = field(default_factory=list)

    failed: bool = False

    def add_new_rank(
        self, tp_rank: int, failed_block_idxs: List[int], *, failed: bool = False
    ) -> None:
        if tp_rank in self.finished_rank:
            return
        self.finished_rank.add(tp_rank)
        self.failed_block_idxs.extend(failed_block_idxs)
        self.failed |= failed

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
        self._host_ip = host_ip
        self._base_port = base_port
        self._tp_world_size = tp_world_size

        self._coordinator_running = True
        self._coordinator_thread = threading.Thread(
            target=self.coordinator_routine, daemon=True
        )
        self._finished_loading = []
        self._failed_loading_requests: Set[str] = set()
        # A completion a rank may *ask* for, instead of only being told once.
        # The worker whose output the engine consumes is not known to this
        # process (vLLM takes `output[0]` from the executor, and under pipeline
        # parallelism that need not be global rank 0), so a single consumable
        # list would deliver the barrier to a rank whose report is dropped.
        # Bounded: a stale entry costs a lookup, not a leak.
        self._loading_history: List[str] = []
        self._loading_id_history: List[RunningId] = []
        self._loading_history_lock = threading.Lock()
        # The storage roster of the instance, exactly as the manager published it
        # in the scheduler's `registerInstance` reply; empty until that reply has
        # been handed over. Every other process of the deployment reads it here,
        # because the registration response reaches only the registrant.
        self._storage_configs: str = ""
        self._storage_configs_lock = threading.Lock()
        self._failed_loading_block_idxs = []
        self._finished_loading_lock = threading.Lock()
        self._finished_saving = []
        self._finished_saving_lock = threading.Lock()
        # Rank 0 publishes a request only after its own ledger has retired every
        # save session and seen FinishRequest. Each other rank consumes its own
        # queue once; unlike the load history, these are not broadcast forever.
        self._finished_saving_by_rank: Dict[int, List[str]] = {
            rank: [] for rank in range(tp_world_size)
        }
        self._on_finished_callback = on_finished_callback
        self._coordinator_thread.start()

    def publish_finished_saving(self, request_ids: Set[str]) -> None:
        """Queues rank-0 request retirements for every other worker to consume."""
        with self._finished_saving_lock:
            for rank in range(1, self._tp_world_size):
                self._finished_saving_by_rank[rank].extend(request_ids)

    def coordinator_routine(self) -> None:
        context = zmq.Context()
        socket = context.socket(zmq.PULL)
        port = self._base_port
        socket.bind("tcp://%s:%d" % (self._host_ip, port))
        query = context.socket(zmq.REP)
        query.bind("tcp://%s:%d" % (self._host_ip, port + _QUERY_PORT_OFFSET))
        logger.warning("TairKvCacheConnector coordinator started")

        def serve_queries() -> None:
            """Answers "which loads are complete?" and "what roster?" for every rank.

            A PULL socket hands each message to exactly one consumer, so a
            completion consumed there can never be re-read by another rank. This
            socket is how a rank that was not the one the engine listens to still
            learns the barrier fired, and how every rank learns the storage
            roster. The roster answer carries `_ROSTER_MARK` (empty until the
            scheduler has registered) so a caller can tell it from the load
            history an older server would answer with.
            """
            while True:
                try:
                    command = query.recv()
                    if command == _QUERY_ROSTER:
                        with self._storage_configs_lock:
                            payload = _ROSTER_MARK + self._storage_configs.encode()
                    elif command.startswith(_QUERY_SAVES):
                        try:
                            rank = int(command[len(_QUERY_SAVES) :])
                            queue = self._finished_saving_by_rank[rank]
                        except (ValueError, KeyError):
                            payload = _UNSUPPORTED
                        else:
                            with self._finished_saving_lock:
                                payload = "\n".join(queue).encode()
                                queue.clear()
                    elif command == _QUERY_LOAD_IDS:
                        with self._loading_history_lock:
                            payload = orjson.dumps(
                                [
                                    [item.request_id, item.write_session_id]
                                    for item in self._loading_id_history
                                ]
                            )
                    elif command == _QUERY_LOADS:
                        with self._loading_history_lock:
                            payload = "\n".join(self._loading_history).encode()
                    else:
                        logger.warning(
                            "[coordinator] query socket got an unknown command %r; "
                            "answering %r",
                            command[:32],
                            _UNSUPPORTED,
                        )
                        payload = _UNSUPPORTED
                    query.send(payload)
                except Exception as exc:  # noqa: BLE001 - a dead query socket is logged
                    logger.error(
                        "[coordinator] query socket failed (%s); it is closed for "
                        "good: load barriers and storage-roster queries stop here",
                        exc,
                    )
                    return

        threading.Thread(target=serve_queries, daemon=True).start()

        running_load: Dict[RunningId, LoadContext] = {}
        running_save: Dict[RunningId, SaveContext] = {}
        # Completed generations are tombstoned for as long as their completion
        # history can be queried. A late duplicate must not recreate a context,
        # emit a second completion, or sit forever in the out-of-order buffer.
        completed_loads: OrderedDict[RunningId, None] = OrderedDict()
        completed_saves: OrderedDict[RunningId, None] = OrderedDict()

        def remember_completed(
            completed: OrderedDict[RunningId, None], running_id: RunningId
        ) -> None:
            completed[running_id] = None
            while len(completed) > _HISTORY:
                completed.popitem(last=False)

        # Buffer for SendBlockFinishedEvent that arrives before SendBlockStartEvent
        pending_save_finishes: Dict[RunningId, List[SendBlockFinishedEvent]] = {}

        def complete_save_if_ready(
            save_id: RunningId, write_session_id: str, request_id: str
        ) -> None:
            save_context = running_save.get(save_id)
            if save_context is None:
                return
            if save_context.get_size() != self._tp_world_size:
                return
            save_context = running_save.pop(save_id)
            remember_completed(completed_saves, save_id)
            self._on_finished_callback(write_session_id, save_context)
            with self._finished_saving_lock:
                self._finished_saving.append(request_id)

        while self._coordinator_running:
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
                if save_id in completed_saves:
                    continue
                if save_id not in running_save:
                    running_save[save_id] = SaveContext(content.locations)

                # Merge any buffered finish events that arrived before this start
                if save_id in pending_save_finishes:
                    for finish_event in pending_save_finishes.pop(save_id):
                        running_save[save_id].add_new_rank(
                            finish_event.tp_rank, finish_event.is_success_list
                        )

                complete_save_if_ready(
                    save_id, content.write_session_id, content.request_id
                )

            elif isinstance(msg.content, SendBlockFinishedEvent):
                content: SendBlockFinishedEvent = msg.content
                save_id = RunningId(content.write_session_id, content.request_id)
                if save_id in completed_saves:
                    continue

                if save_id not in running_save:
                    # Start event hasn't arrived yet, buffer this finish
                    if save_id not in pending_save_finishes:
                        pending_save_finishes[save_id] = []
                    pending_save_finishes[save_id].append(content)
                else:
                    running_save[save_id].add_new_rank(
                        content.tp_rank, content.is_success_list
                    )
                    complete_save_if_ready(
                        save_id, content.write_session_id, content.request_id
                    )
            elif isinstance(
                msg.content, (LoadBlockFinishedEvent, LoadRequestFinishedEvent)
            ):
                content: Union[LoadBlockFinishedEvent, LoadRequestFinishedEvent] = (
                    msg.content
                )
                load_id = RunningId(str(content.epoch), content.request_id)
                if load_id in completed_loads:
                    continue
                if load_id not in running_load:
                    running_load[load_id] = LoadContext()
                    if _TRACE:
                        logger.info(
                            "[coordinator] load %s first rank %d of %d",
                            load_id,
                            content.tp_rank,
                            self._tp_world_size,
                        )
                load_ctx = running_load[load_id]
                # Union the per-rank failures (upstream cbfdb265): keeping only
                # the last event's list dropped a failed rank's blocks whenever
                # a success arrived last -- at 32 ranks that is ~31/32 of
                # asymmetric failures silently reported as clean.
                if isinstance(content, LoadRequestFinishedEvent):
                    load_ctx.add_new_rank(content.tp_rank, [], failed=content.failed)
                else:
                    load_ctx.add_new_rank(content.tp_rank, content.failed_block_idxs)
                if _TRACE:
                    logger.info(
                        "[coordinator] load %s ranks %d/%d (new %d, epoch %s)",
                        load_id,
                        load_ctx.get_size(),
                        self._tp_world_size,
                        content.tp_rank,
                        content.epoch,
                    )
                if load_ctx.get_size() == self._tp_world_size:
                    running_load.pop(load_id)
                    remember_completed(completed_loads, load_id)

                    with self._finished_loading_lock:
                        if load_ctx.failed:
                            self._failed_loading_requests.add(content.request_id)
                        self._failed_loading_block_idxs.extend(
                            load_ctx.failed_block_idxs
                        )
                        self._finished_loading.append(load_id)
                    with self._loading_history_lock:
                        self._loading_history.append(content.request_id)
                        del self._loading_history[:-_HISTORY]
                        self._loading_id_history.append(load_id)
                        del self._loading_id_history[:-_HISTORY]
                    # logger.warning("[coordinator] all rank finished load_blocks_finished %s", load_id)
            elif isinstance(msg.content, StorageConfigsEvent):
                content: StorageConfigsEvent = msg.content
                self._store_storage_configs(content.storage_configs)
            else:
                logger.warning("[coordinator] received wrong msg: %s", msg)

    def _store_storage_configs(self, storage_configs: str) -> None:
        """Keeps the roster the scheduler registered this instance with (first wins).

        The manager freezes an instance's layout at its first registration, so a
        later registration answers the same array; a different one would make the
        workers build their client against storage the manager does not allocate
        from, so it is ignored rather than allowed to overwrite.
        """
        with self._storage_configs_lock:
            known_len = len(self._storage_configs)
            if not known_len:
                self._storage_configs = storage_configs
        if not known_len:
            logger.info(
                "[coordinator] storage roster received: %d bytes",
                len(storage_configs),
            )
        elif self._storage_configs != storage_configs:
            logger.warning(
                "[coordinator] ignored a storage roster that differs from the one "
                "this instance was registered with (%d vs %d bytes): the layout is "
                "frozen at the first registration",
                known_len,
                len(storage_configs),
            )

    def get_finished_tasks_with_failures(
        self,
    ) -> Tuple[List[str], List[RunningId], Set[str]]:
        """Drain completions and request-level failures in the same snapshot."""
        with self._finished_loading_lock:
            finished_loading, self._finished_loading = self._finished_loading, []
            failures, self._failed_loading_requests = (
                self._failed_loading_requests,
                set(),
            )
        with self._finished_saving_lock:
            finished_saving, self._finished_saving = self._finished_saving, []
        return finished_saving, finished_loading, failures

    def get_finished_tasks_with_ids(self) -> Tuple[List[str], List[RunningId]]:
        """Drain completions without dropping the load generation."""
        finished_saving, finished_loading, _ = self.get_finished_tasks_with_failures()
        return finished_saving, finished_loading

    def get_finished_tasks(self) -> Tuple[List[str], List[str]]:
        """Legacy shape for backends that do not track load generations."""
        finished_saving, finished_loading = self.get_finished_tasks_with_ids()
        return finished_saving, [item.request_id for item in finished_loading]

    def get_failed_loading_block_idxs(self) -> Set[int]:
        if len(self._failed_loading_block_idxs) == 0:
            return set()
        self._finished_loading_lock.acquire()
        failed_loading_block_idxs = self._failed_loading_block_idxs.copy()
        self._failed_loading_block_idxs = []
        self._finished_loading_lock.release()
        return set(failed_loading_block_idxs)


class TpCoordinatorClient:
    def __init__(self, host_ip: str, port: int) -> None:
        self._host_ip = host_ip
        self._port = port
        self._lock = threading.Lock()
        #: Reuse the query socket instead of creating a connection per rank and step.
        #: query_count records actual load queries rather than scheduler steps.
        self._query_lock = threading.Lock()
        self._query_socket: Optional[zmq.Socket] = None
        self.query_count = 0

        self._zmq_context = zmq.Context()
        # all rank need report finishing (include rank0)
        socket = self._zmq_context.socket(zmq.PUSH)
        socket.connect("tcp://%s:%d" % (self._host_ip, self._port))
        self._socket = socket

    def send(self, param: bytes) -> None:
        with self._lock:
            self._socket.send(param)

    def _query_connection(self, timeout_ms: int) -> "zmq.Socket":
        """The one query socket this rank keeps open."""
        if self._query_socket is None:
            socket = self._zmq_context.socket(zmq.REQ)
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
            socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
            socket.connect(
                "tcp://%s:%d" % (self._host_ip, self._port + _QUERY_PORT_OFFSET)
            )
            self._query_socket = socket
        return self._query_socket

    def _ask(self, command: bytes, timeout_ms: int) -> Optional[bytes]:
        """One question over the coordinator's query socket, or None for no answer.

        `None` is "the coordinator did not answer" (unreachable, timed out), which
        is a different fact from an empty reply and the callers say which.
        """
        with self._query_lock:
            socket = self._query_connection(timeout_ms)
            try:
                # Per call, not only when the socket was created: the socket is
                # reused for the process's life and the callers ask for different
                # waits (a roster query wants a second, a load poll a fifth of it).
                socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
                socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
                socket.send(command)
                self.query_count += 1
                return socket.recv()
            except Exception:  # noqa: BLE001 - no answer is not an error
                # A REQ socket that timed out still owes a reply, so it cannot be
                # reused; drop it and let the next call reconnect.
                socket.close(linger=0)
                self._query_socket = None
                return None

    def finished_load_ids(self, timeout_ms: int = 1000) -> Set[RunningId]:
        """The completion history with its generation intact."""
        payload = self._ask(_QUERY_LOAD_IDS, timeout_ms)
        if payload is None:
            return set()
        if payload == _UNSUPPORTED:
            raise RuntimeError("coordinator lacks epoch-aware load completion")
        return {
            RunningId(str(epoch), request_id)
            for request_id, epoch in orjson.loads(payload)
        }

    def finished_loads(self, timeout_ms: int = 1000) -> Set[str]:
        """The loads the coordinator has folded completely, or an empty set.

        Called by the worker's load poller, never from a step. One socket is
        reused for the process's life: a fresh REQ socket per call means a fresh
        TCP connection per call, and thirty-two ranks doing that every step is
        the fan-in that stalled the engine.
        """
        payload = self._ask(_QUERY_LOADS, timeout_ms)
        if payload is None:
            return set()
        return {line for line in payload.decode().split("\n") if line}

    def finished_saves(self, rank: int, timeout_ms: int = 1000) -> Set[str]:
        """Consumes the request retirements queued for this rank only."""
        payload = self._ask(_QUERY_SAVES + str(rank).encode(), timeout_ms)
        if payload is None or payload == _UNSUPPORTED:
            return set()
        return {line for line in payload.decode().split("\n") if line}

    def roster(self, timeout_ms: int = 1000) -> Optional[str]:
        """The instance's storage roster: the ``registerInstance`` reply's
        ``storage_configs`` string, byte for byte.

        * ``""`` -- the coordinator answered, this instance has not been
          registered yet (a state to ask again in);
        * ``None`` -- no answer within `timeout_ms`, or a coordinator that does
          not know this command (it predates it), which is a version to fix, not
          a roster to wait for.
        """
        payload = self._ask(_QUERY_ROSTER, timeout_ms)
        if payload is None:
            return None
        if not payload.startswith(_ROSTER_MARK):
            logger.warning(
                "[coordinator] roster query answered with %r, which is not a "
                "roster reply: this coordinator predates the command, so rank 0 "
                "and the rest of the deployment are on different builds",
                payload[:64],
            )
            return None
        return payload[len(_ROSTER_MARK) :].decode()
