"""Unit tests for TpCoordinatorServer race condition tolerance."""

import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from unittest.mock import MagicMock, patch
import socket as socket_module

from kv_cache_manager.py_connector.test.vllm_stubs import STUBBED, make_connector

import zmq


from kv_cache_manager.py_connector.common import tp_coordinator
from kv_cache_manager.py_connector.common.tp_coordinator import (
    CoordinateMessage,
    CoordinateMsgSerializer,
    EventDeliveryError,
    EventRejected,
    LoadBlockFinishedEvent,
    LoadId,
    RankDrainedEvent,
    RankProgressEvent,
    RegisterSavesEvent,
    RunningId,
    SendBlockFinishedEvent,
    SendBlockStartEvent,
    TpCoordinatorClient,
    TpCoordinatorServer,
)
from kv_cache_manager.py_connector.vllm.data_transfer import DataTransferManager
from kv_cache_manager.py_connector.vllm.metadata import (
    FinishRequest,
    TairKvCacheConnectorMetadata,
)


def _find_free_port():
    """Find a free TCP port."""
    for _ in range(20):
        with socket_module.socket() as event, socket_module.socket() as query:
            event.bind(("127.0.0.1", 0))
            port = event.getsockname()[1]
            try:
                query.bind(("127.0.0.1", port + 1))
            except OSError:
                continue
            return port
    raise RuntimeError("could not find adjacent coordinator ports")


def _wait_for_server(port, timeout=5.0):
    """Poll until server is ready to accept connections."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket_module.create_connection(("127.0.0.1", port), timeout=0.1):
                time.sleep(0.05)  # Extra time for coordinator to enter recv loop
                return True
        except (ConnectionRefusedError, socket_module.timeout):
            time.sleep(0.01)
    raise TimeoutError(f"Server did not start within {timeout}s")


@unittest.skipIf("zmq" in STUBBED, "requires loopback ZMQ")
class TestTpCoordinatorNormalOrder(unittest.TestCase):
    """Test normal message ordering: start before finish."""

    def setUp(self):
        self.port = _find_free_port()
        self.callback_results = []
        self.callback_event = threading.Event()

        def on_finished(write_session_id, save_context):
            self.callback_results.append((write_session_id, save_context))
            self.callback_event.set()

        self.server = TpCoordinatorServer("127.0.0.1", self.port, 2, on_finished)
        _wait_for_server(self.port)
        self.client = TpCoordinatorClient("127.0.0.1", self.port)

    def test_normal_order_callback_triggered(self):
        """Start event arrives before all finish events — normal flow."""
        # Send start
        start_msg = CoordinateMessage(
            time.time(),
            SendBlockStartEvent(
                request_id="req-1",
                write_session_id="session-1",
                locations=[{"location_specs": []}],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(start_msg))

        # Send finish from rank 0
        finish_msg_0 = CoordinateMessage(
            time.time(),
            SendBlockFinishedEvent(
                request_id="req-1",
                tp_rank=0,
                write_session_id="session-1",
                is_success_list=[True, True],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(finish_msg_0))

        # Send finish from rank 1
        finish_msg_1 = CoordinateMessage(
            time.time(),
            SendBlockFinishedEvent(
                request_id="req-1",
                tp_rank=1,
                write_session_id="session-1",
                is_success_list=[True, True],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(finish_msg_1))

        # Wait for callback
        self.assertTrue(self.callback_event.wait(timeout=5), "Callback not triggered")
        self.assertEqual(len(self.callback_results), 1)
        session_id, save_context = self.callback_results[0]
        self.assertEqual(session_id, "session-1")
        self.assertEqual(save_context.get_size(), 2)

    def tearDown(self):
        self.client.close()
        self.server.close()


@unittest.skipIf("zmq" in STUBBED, "requires loopback ZMQ")
class TestTpCoordinatorOutOfOrder(unittest.TestCase):
    """Test out-of-order messages: finish before start."""

    def setUp(self):
        self.port = _find_free_port()
        self.callback_results = []
        self.callback_event = threading.Event()

        def on_finished(write_session_id, save_context):
            self.callback_results.append((write_session_id, save_context))
            self.callback_event.set()

        self.server = TpCoordinatorServer("127.0.0.1", self.port, 2, on_finished)
        _wait_for_server(self.port)
        self.client = TpCoordinatorClient("127.0.0.1", self.port)

    def test_finish_before_start_no_crash(self):
        """Finish events arrive before start — should not crash."""
        # Send finish from rank 0 BEFORE start
        finish_msg_0 = CoordinateMessage(
            time.time(),
            SendBlockFinishedEvent(
                request_id="req-1",
                tp_rank=0,
                write_session_id="session-1",
                is_success_list=[True],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(finish_msg_0))

        # Send finish from rank 1 BEFORE start
        finish_msg_1 = CoordinateMessage(
            time.time(),
            SendBlockFinishedEvent(
                request_id="req-1",
                tp_rank=1,
                write_session_id="session-1",
                is_success_list=[True],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(finish_msg_1))

        # Now send start — should merge buffered finishes and trigger callback
        start_msg = CoordinateMessage(
            time.time(),
            SendBlockStartEvent(
                request_id="req-1",
                write_session_id="session-1",
                locations=[{"location_specs": []}],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(start_msg))

        self.assertTrue(
            self.callback_event.wait(timeout=5), "Callback not triggered after start"
        )
        self.assertEqual(len(self.callback_results), 1)
        session_id, save_context = self.callback_results[0]
        self.assertEqual(session_id, "session-1")
        self.assertEqual(save_context.get_size(), 2)

    def test_mixed_order_multiple_ranks(self):
        """Some ranks finish before start, some after."""
        # Rank 0 finishes before start
        finish_msg_0 = CoordinateMessage(
            time.time(),
            SendBlockFinishedEvent(
                request_id="req-2",
                tp_rank=0,
                write_session_id="session-2",
                is_success_list=[True],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(finish_msg_0))

        # Send start
        start_msg = CoordinateMessage(
            time.time(),
            SendBlockStartEvent(
                request_id="req-2",
                write_session_id="session-2",
                locations=[],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(start_msg))

        # Rank 1 finishes after start
        finish_msg_1 = CoordinateMessage(
            time.time(),
            SendBlockFinishedEvent(
                request_id="req-2",
                tp_rank=1,
                write_session_id="session-2",
                is_success_list=[True],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(finish_msg_1))

        self.assertTrue(self.callback_event.wait(timeout=5), "Callback not triggered")
        self.assertEqual(len(self.callback_results), 1)
        _, save_context = self.callback_results[0]
        self.assertEqual(save_context.get_size(), 2)

    def tearDown(self):
        self.client.close()
        self.server.close()


@unittest.skipIf("zmq" in STUBBED, "requires loopback ZMQ")
class TestTpCoordinatorIdempotent(unittest.TestCase):
    """Test duplicate finish messages are handled gracefully."""

    def setUp(self):
        self.port = _find_free_port()
        self.callback_results = []
        self.callback_event = threading.Event()

        def on_finished(write_session_id, save_context):
            self.callback_results.append((write_session_id, save_context))
            self.callback_event.set()

        self.server = TpCoordinatorServer("127.0.0.1", self.port, 2, on_finished)
        _wait_for_server(self.port)
        self.client = TpCoordinatorClient("127.0.0.1", self.port)

    def test_duplicate_finish_ignored(self):
        """Duplicate finish from same rank should be ignored (idempotent)."""
        # Send start
        start_msg = CoordinateMessage(
            time.time(),
            SendBlockStartEvent(
                request_id="req-3",
                write_session_id="session-3",
                locations=[],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(start_msg))

        # Send finish from rank 0 twice
        finish_msg = CoordinateMessage(
            time.time(),
            SendBlockFinishedEvent(
                request_id="req-3",
                tp_rank=0,
                write_session_id="session-3",
                is_success_list=[True],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(finish_msg))
        self.client.send(CoordinateMsgSerializer.dumps(finish_msg))

        # Send finish from rank 1
        finish_msg_1 = CoordinateMessage(
            time.time(),
            SendBlockFinishedEvent(
                request_id="req-3",
                tp_rank=1,
                write_session_id="session-3",
                is_success_list=[True],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(finish_msg_1))

        self.assertTrue(self.callback_event.wait(timeout=5), "Callback not triggered")
        self.assertEqual(len(self.callback_results), 1)
        _, save_context = self.callback_results[0]
        # Should be 2, not 3 (duplicate rank 0 ignored)
        self.assertEqual(save_context.get_size(), 2)

    def test_duplicate_finish_in_pending_buffer(self):
        """Duplicate finish events buffered before start should be deduplicated."""
        # Send finish from rank 0 twice BEFORE start (both go to pending buffer)
        finish_msg = CoordinateMessage(
            time.time(),
            SendBlockFinishedEvent(
                request_id="req-4",
                tp_rank=0,
                write_session_id="session-4",
                is_success_list=[True],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(finish_msg))
        self.client.send(CoordinateMsgSerializer.dumps(finish_msg))

        # Send finish from rank 1 BEFORE start
        finish_msg_1 = CoordinateMessage(
            time.time(),
            SendBlockFinishedEvent(
                request_id="req-4",
                tp_rank=1,
                write_session_id="session-4",
                is_success_list=[True],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(finish_msg_1))

        # Now send start — should merge and deduplicate
        start_msg = CoordinateMessage(
            time.time(),
            SendBlockStartEvent(
                request_id="req-4",
                write_session_id="session-4",
                locations=[],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(start_msg))

        self.assertTrue(self.callback_event.wait(timeout=5), "Callback not triggered")
        self.assertEqual(len(self.callback_results), 1)
        _, save_context = self.callback_results[0]
        # Should be 2, not 3 (duplicate rank 0 deduplicated by add_new_rank)
        self.assertEqual(save_context.get_size(), 2)

    def tearDown(self):
        self.client.close()
        self.server.close()


@unittest.skipIf("zmq" in STUBBED, "requires loopback ZMQ")
class TestLoadFailureAggregation(unittest.TestCase):
    """The load-finish aggregation must UNION the per-rank failed block ids.

    Rank asymmetry is the production case: one rank's storage reads fail
    (e.g. evicted files) while the other rank's succeed, and a block is only
    usable when every rank loaded it. Before the fix the coordinator kept
    only the last-arriving event's list, so a success event arriving last
    erased the other rank's failures and vLLM was never told about the
    invalid blocks."""

    def setUp(self):
        self.port = _find_free_port()
        self.server = TpCoordinatorServer("127.0.0.1", self.port, 2, lambda *a: None)
        _wait_for_server(self.port)
        self.client = TpCoordinatorClient("127.0.0.1", self.port)

    def _send(self, tp_rank, failed, epoch=7, load_failed=False):
        msg = CoordinateMessage(
            time.time(),
            LoadBlockFinishedEvent(
                request_id="req-load",
                tp_rank=tp_rank,
                epoch=epoch,
                failed_block_idxs=failed,
                load_failed=load_failed,
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(msg))

    def _poll_load(self):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            _, loads = self.server.drain_finished_tasks()
            if loads:
                self.assertEqual(len(loads), 1)
                return loads[0]
            time.sleep(0.01)
        self.fail("load barrier did not complete")

    def _poll_failed(self):
        return set(self._poll_load().failed_block_idxs)

    def test_failures_survive_later_success_event(self):
        # rank 0 fails blocks 3 and 5, then rank 1's all-success event
        # completes the set -- the failures must still be reported.
        self._send(0, [3, 5])
        self._send(1, [])
        self.assertEqual(self._poll_failed(), {3, 5})

    def test_failures_from_both_ranks_are_unioned(self):
        self._send(0, [2])
        self._send(1, [4])
        self.assertEqual(self._poll_failed(), {2, 4})

    def test_request_failure_is_rank_global(self):
        self._send(0, [], load_failed=True)
        self._send(1, [])
        completed = self._poll_load()
        self.assertTrue(completed.load_failed)
        self.assertEqual(completed.failed_block_idxs, [])

    def test_failures_reported_when_success_arrives_first(self):
        # Arrival order must not matter.
        self._send(1, [])
        self._send(0, [9])
        self.assertEqual(self._poll_failed(), {9})

    def test_drain_keeps_the_load_epoch(self):
        self._send(0, [])
        self._send(1, [4])
        completed = self._poll_load()
        expected = LoadId("req-load", 7)
        self.assertEqual(completed.load_id, expected)
        self.assertEqual(completed.failed_block_idxs, [4])

    def test_reused_request_id_does_not_mix_epochs(self):
        self._send(0, [1], epoch=7)
        self._send(1, [2], epoch=8)
        self._send(0, [], epoch=8)
        self._send(1, [], epoch=7)
        deadline = time.monotonic() + 5
        completed = []
        while len(completed) < 2 and time.monotonic() < deadline:
            _, loads = self.server.drain_finished_tasks()
            completed.extend(loads)
            time.sleep(0.01)
        self.assertEqual(
            [(load.load_id.epoch, load.failed_block_idxs) for load in completed],
            [(8, [2]), (7, [1])],
        )

    def tearDown(self):
        self.client.close()
        self.server.close()


@unittest.skipIf("zmq" in STUBBED, "requires loopback ZMQ")
class TestRequestRetirementFanout(unittest.TestCase):
    def test_acknowledgment_is_independent_and_unconfirmed_replies_are_replayed(self):
        port = _find_free_port()
        server = TpCoordinatorServer("127.0.0.1", port, 3, lambda *a: None)
        self.addCleanup(server.close)
        first = TpCoordinatorClient("127.0.0.1", port)
        second = TpCoordinatorClient("127.0.0.1", port)
        self.addCleanup(first.close)
        self.addCleanup(second.close)

        server.publish_finished_saving({"r0", "r1"})
        self.assertEqual(first.finished_saves(1, {"r0"}), {"r0"})
        # The first reply was abandoned. A reconnect/retry can read it again.
        self.assertEqual(first.finished_saves(1, {"r0"}), {"r0"})
        self.assertTrue(first.acknowledge_finished_saves(1, {"r0"}))
        self.assertTrue(first.acknowledge_finished_saves(1, {"r0"}))
        self.assertEqual(first.finished_saves(1, {"r0", "r1"}), {"r1"})
        self.assertEqual(second.finished_saves(2, {"r0", "r1"}), {"r0", "r1"})

    def test_in_use_event_port_rolls_back_query_listener(self):
        port = _find_free_port()
        with zmq.Context() as context, context.socket(zmq.PULL) as blocker:
            blocker.linger = 0
            blocker.bind(f"tcp://127.0.0.1:{port}")
            with self.assertRaisesRegex(RuntimeError, rf":{port}$"):
                TpCoordinatorServer("127.0.0.1", port, 2, lambda *a: None)
            with context.socket(zmq.REP) as available:
                available.linger = 0
                available.bind(f"tcp://127.0.0.1:{port + 1}")

    def test_in_use_query_port_fails_startup(self):
        port = _find_free_port()
        with zmq.Context() as context, context.socket(zmq.REP) as blocker:
            blocker.linger = 0
            blocker.bind(f"tcp://127.0.0.1:{port + 1}")
            with self.assertRaisesRegex(RuntimeError, rf":{port + 1}$"):
                TpCoordinatorServer("127.0.0.1", port, 2, lambda *a: None)

    def test_client_reconnects_and_distinguishes_timeout_from_empty(self):
        port = _find_free_port()
        peer = TpCoordinatorClient("127.0.0.1", port)
        self.addCleanup(peer.close)
        self.assertIsNone(peer.finished_saves(1, {"r"}, timeout_ms=20))
        server = TpCoordinatorServer("127.0.0.1", port, 2, lambda *a: None)
        self.addCleanup(server.close)
        self.assertEqual(peer.finished_saves(1, {"r"}), set())
        server.publish_finished_saving({"r"})
        self.assertEqual(peer.finished_saves(1, {"r"}), {"r"})


class TestWriteSettlement(unittest.TestCase):
    def setUp(self):
        replay = patch.object(tp_coordinator, "_DRAIN_REPLAY_SECONDS", 0.05)
        replay.start()
        self.addCleanup(replay.stop)

    def _make_server(self, finish, tp_size=2):
        events = Queue()
        replies = Queue()

        class EventSocket:
            def poll(self, timeout_ms):
                try:
                    self.message = events.get(timeout=timeout_ms / 1000)
                except Empty:
                    return False
                return True

            def recv(self):
                return self.message

            def send(self, reply):
                replies.put(reply)

        with patch.object(TpCoordinatorServer, "_start_listener"):
            server = TpCoordinatorServer("127.0.0.1", 10010, tp_size, finish)
        receiver = threading.Thread(
            target=server._receive_events, args=(EventSocket(),)
        )
        server._listeners.append(receiver)
        receiver.start()
        self.addCleanup(server.close)

        def send(content):
            events.put(
                CoordinateMsgSerializer.dumps(CoordinateMessage(time.time(), content))
            )
            return replies.get(timeout=1)

        return server, send

    def test_slow_finish_does_not_hold_another_requests_load_barrier(self):
        entered = threading.Event()
        release = threading.Event()
        fast = threading.Event()

        def finish(session, context):
            if session == "slow":
                entered.set()
                release.wait(timeout=5)
            else:
                fast.set()

        server, send = self._make_server(finish)
        self.addCleanup(release.set)
        worker = make_connector(tp_size=2)
        worker._coordinator_server = server
        worker._active_load_epochs.update({"load": 1, "abort": 1})

        send(SendBlockStartEvent("save", "slow", [{}]))
        for rank in range(2):
            send(SendBlockFinishedEvent("save", rank, "slow", [True]))
        self.assertTrue(entered.wait(timeout=2))
        send(SendBlockStartEvent("unrelated", "fast", [{}]))
        for rank in range(2):
            send(LoadBlockFinishedEvent("load", rank, 1))
            send(LoadBlockFinishedEvent("abort", rank, 1, [8]))
            send(SendBlockFinishedEvent("unrelated", rank, "fast", [True]))
        self.assertTrue(fast.wait(timeout=2))
        meta = TairKvCacheConnectorMetadata(epoch=2)
        meta.add_finish_request(FinishRequest("abort", True))
        meta.add_finish_request(FinishRequest("idle"))
        self.assertEqual(
            worker.get_finished({"abort"}, meta), ({"idle"}, {"load", "abort"})
        )
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())
        query = b'saves:[1,["idle"]]'
        self.assertEqual(
            tp_coordinator.orjson.loads(server._query_reply(query)), ["idle"]
        )
        self.assertEqual(server._query_reply(b'ack-saves:[1,["idle"]]'), b"ok")
        self.assertEqual(tp_coordinator.orjson.loads(server._query_reply(query)), [])
        self.assertFalse(release.is_set())

    def test_write_capacity_does_not_block_loads_or_retirement_queries(self):
        release = threading.Event()
        four_running = threading.Semaphore(0)

        def finish(*_):
            four_running.release()
            release.wait(timeout=5)

        with patch.object(tp_coordinator, "_MAX_WRITE_SESSIONS", 6):
            server, send = self._make_server(finish)
        self.addCleanup(release.set)
        for idx in range(6):
            self.assertEqual(
                send(SendBlockStartEvent(str(idx), f"s{idx}", [{}])), b"ok"
            )
        for idx in range(5):
            for rank in range(2):
                send(SendBlockFinishedEvent(str(idx), rank, f"s{idx}", [True]))
        for _ in range(4):
            self.assertTrue(four_running.acquire(timeout=1))
        self.assertFalse(four_running.acquire(blocking=False))
        self.assertEqual(
            send(SendBlockStartEvent("blocked", "extra", [{}])), b"rejected"
        )
        for rank in range(2):
            self.assertEqual(send(LoadBlockFinishedEvent("load", rank, 3)), b"ok")
        saves, loads = server.drain_finished_tasks()
        self.assertEqual(saves, [])
        self.assertEqual([load.load_id for load in loads], [LoadId("load", 3)])
        server.publish_finished_saving({"retired"})
        self.assertEqual(
            tp_coordinator.orjson.loads(server._query_reply(b'saves:[1,["retired"]]')),
            ["retired"],
        )
        self.assertEqual(server._query_reply(b'ack-saves:[1,["retired"]]'), b"ok")
        send(RankDrainedEvent(0))
        send(RankDrainedEvent(1))
        release.set()
        server.close_after_workers(0.1)

    def test_manager_failure_releases_capacity_without_repeating_finish(self):
        attempted = threading.Event()

        def finish(*_):
            attempted.set()
            raise RuntimeError("manager did not respond")

        callback = MagicMock(side_effect=finish)
        with patch.object(tp_coordinator, "_MAX_WRITE_SESSIONS", 1):
            server, send = self._make_server(callback, tp_size=1)
        first = SendBlockStartEvent("first", "s1", [{}])
        completion = SendBlockFinishedEvent("first", 0, "s1", [True])
        self.assertEqual(send(first), b"ok")
        send(completion)
        self.assertTrue(attempted.wait(timeout=1))
        deadline = time.monotonic() + 1
        while not server.drain_finished_tasks()[0]:
            if time.monotonic() >= deadline:
                self.fail("failing settlement did not return its completion")
            threading.Event().wait(timeout=0.01)
        send(first)
        send(completion)
        self.assertEqual(send(SendBlockStartEvent("following", "s2", [{}])), b"ok")
        send(SendBlockFinishedEvent("following", 0, "s2", [True]))
        send(RankDrainedEvent(0))
        server.close_after_workers(0.1)
        self.assertCountEqual(
            [call.args[0] for call in callback.call_args_list], ["s1", "s2"]
        )

    def test_shutdown_accepts_late_ranks_and_cancels_incomplete_save_once(self):
        finished = {}

        def finish(session, context):
            finished.setdefault(session, []).append(
                (context.cancelled, set(context.result_per_rank))
            )

        server, send = self._make_server(finish, tp_size=3)
        send(SendBlockStartEvent("all", "complete", [{}]))
        send(SendBlockStartEvent("partial", "cancel", [{}]))
        send(SendBlockFinishedEvent("partial", 0, "cancel", [True]))
        send(SendBlockFinishedEvent("all", 0, "complete", [True]))
        server.stop_accepting_writes()
        with ThreadPoolExecutor(max_workers=1) as executor:
            closing = executor.submit(server.close_after_workers, 0.5)
            send(RankDrainedEvent(0))
            self.assertEqual(
                send(SendBlockStartEvent("late", "rejected", [{}])), b"rejected"
            )
            self.assertEqual(finished, {})
            send(SendBlockFinishedEvent("all", 2, "complete", [True]))
            send(RankDrainedEvent(2))
            self.assertFalse(closing.done())
            self.assertEqual(finished, {})
            last = SendBlockFinishedEvent("all", 1, "complete", [True])
            send(last)
            send(last)
            send(SendBlockStartEvent("all", "complete", [{}]))
            send(RankDrainedEvent(1))
            closing.result(timeout=2)
        self.assertEqual(
            finished, {"complete": [(False, {0, 1, 2})], "cancel": [(True, {0})]}
        )
        saves, _ = server.drain_finished_tasks()
        self.assertCountEqual(
            saves, [RunningId("complete", "all"), RunningId("cancel", "partial")]
        )
        self.assertEqual(server.drain_finished_tasks(), ([], []))

    def test_registration_batch_replies_with_per_lease_ownership(self):
        with patch.object(tp_coordinator, "_MAX_WRITE_SESSIONS", 2):
            _, send = self._make_server(MagicMock())
            response = send(
                RegisterSavesEvent(
                    [
                        SendBlockStartEvent("first", "one", [{}]),
                        SendBlockStartEvent("second", "two", [{}]),
                        SendBlockStartEvent("third", "three", [{}]),
                    ]
                )
            )
        self.assertEqual(tp_coordinator.orjson.loads(response), [True, True, False])

    def test_shutdown_replays_last_rank_drain_ack_and_exposes_proof(self):
        finish = MagicMock()
        server, send = self._make_server(finish)
        send(SendBlockStartEvent("partial", "cancel", [{}]))
        send(RankDrainedEvent(0))
        client = TpCoordinatorClient.__new__(TpCoordinatorClient)
        client._lock = threading.Lock()
        client._completion_error = None
        attempts = []

        def exchange(payload):
            content = CoordinateMsgSerializer.loads(payload).content
            attempts.append(send(content))
            if len(attempts) == 1:
                raise EventDeliveryError(possibly_delivered=True)
            return attempts[-1]

        with patch.object(client, "_exchange_event", side_effect=exchange):
            with ThreadPoolExecutor(max_workers=1) as executor:
                closing = executor.submit(server.close_after_workers, 0.5)
                client.rank_drained(1)
                self.assertEqual(server._query_reply(b"drained"), b"yes")
                closing.result(timeout=1)
        self.assertEqual(attempts, [b"ok", b"ok"])
        finish.assert_called_once()
        self.assertTrue(finish.call_args.args[1].cancelled)

    def test_rank_progress_extends_idle_drain_deadline(self):
        server, send = self._make_server(MagicMock())
        send(RankDrainedEvent(0))
        started = threading.Event()
        original_wait = server._rank_progress.wait

        def wait(*args, **kwargs):
            started.set()
            return original_wait(*args, **kwargs)

        with (
            patch.object(tp_coordinator, "_RANK_DRAIN_GRACE_SECONDS", 0),
            patch.object(server._rank_progress, "wait", side_effect=wait),
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            closing = executor.submit(server.close_after_workers, 0.4)
            self.assertTrue(started.wait(timeout=1))
            for idx in range(4):
                self.assertEqual(send(RankProgressEvent(1)), b"ok")
                self.assertFalse(closing.done())
                if idx < 3:
                    threading.Event().wait(timeout=0.15)
            self.assertEqual(send(RankDrainedEvent(1)), b"ok")
            closing.result(timeout=1)

    def test_heartbeat_cannot_extend_another_ranks_drain_timeout(self):
        finish = MagicMock()
        server, send = self._make_server(finish, tp_size=3)
        send(SendBlockStartEvent("request", "unresolved", [{}]))
        send(RankDrainedEvent(0))
        waiting = Queue()
        wait = server._rank_progress.wait

        def observe_wait(*args, **kwargs):
            waiting.put(None)
            return wait(*args, **kwargs)

        with (
            patch.object(tp_coordinator, "time", wraps=time) as clock,
            patch.object(tp_coordinator, "_RANK_DRAIN_GRACE_SECONDS", 0),
            patch.object(server._rank_progress, "wait", side_effect=observe_wait),
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            clock.monotonic.return_value = 100.0
            closing = executor.submit(server.close_after_workers, 10.0)
            try:
                waiting.get(timeout=1)
                clock.monotonic.return_value = 109.0
                self.assertEqual(send(RankProgressEvent(1)), b"ok")
                waiting.get(timeout=1)
                self.assertFalse(closing.done())
                clock.monotonic.return_value = 110.0
                send(RankProgressEvent(1))
                with self.assertRaisesRegex(
                    RuntimeError, "did not receive all rank drain"
                ):
                    closing.result(timeout=1)
            finally:
                if not server._closed.is_set():
                    send(RankDrainedEvent(1))
                    send(RankDrainedEvent(2))
        self.assertEqual(server._query_reply(b"drained"), b"no")
        finish.assert_not_called()

    def test_shutdown_skips_queued_http_after_cleanup_deadline(self):
        http_started = threading.Event()
        release_http = threading.Event()
        http_completed = threading.Event()
        executor_shutdown_started = threading.Event()
        worker = make_connector(tp_size=2)
        seen_deadlines = []

        def finish_write_cache(request, *, deadline, cleanup_deadline):
            if request["write_session_id"] == "inflight":
                seen_deadlines.append(cleanup_deadline())
                http_started.set()
                if release_http.wait(timeout=5):
                    seen_deadlines.append(cleanup_deadline())
                    http_completed.set()

        manager = MagicMock()
        manager.finish_write_cache.side_effect = finish_write_cache
        worker._manager_client = manager
        with (
            patch.object(tp_coordinator, "_WRITE_SETTLEMENT_WORKERS", 1),
            patch.object(tp_coordinator, "_MAX_WRITE_SESSIONS", 3),
        ):
            server, send = self._make_server(worker.on_save_finished)
        shutdown = server._settlement.shutdown

        def observe_shutdown():
            executor_shutdown_started.set()
            shutdown()

        with (
            patch.object(tp_coordinator, "time", wraps=time) as clock,
            patch.object(server._settlement, "shutdown", side_effect=observe_shutdown),
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            try:
                clock.monotonic.return_value = 100.0
                for session in ("inflight", "queued", "partial"):
                    self.assertEqual(
                        send(SendBlockStartEvent(session, session, [{}])), b"ok"
                    )
                for rank in range(2):
                    send(SendBlockFinishedEvent("inflight", rank, "inflight", [True]))
                self.assertTrue(http_started.wait(timeout=1))
                for rank in range(2):
                    send(SendBlockFinishedEvent("queued", rank, "queued", [True]))
                send(SendBlockFinishedEvent("partial", 0, "partial", [True]))
                self.assertEqual(send(RankDrainedEvent(0)), b"ok")
                self.assertIsNone(server._cleanup_deadline)
                self.assertEqual(server._query_reply(b"drained"), b"no")

                clock.monotonic.return_value = 101.0
                self.assertEqual(send(RankDrainedEvent(1)), b"ok")
                cleanup_deadline = 101.0 + tp_coordinator.WRITE_CLEANUP_SECONDS
                self.assertEqual(server._cleanup_deadline, cleanup_deadline)
                self.assertEqual(server._query_reply(b"drained"), b"yes")
                clock.monotonic.return_value = cleanup_deadline - 0.5
                self.assertEqual(send(RankDrainedEvent(1)), b"ok")
                self.assertEqual(server._cleanup_deadline, cleanup_deadline)

                closing = executor.submit(server.close_after_workers, 0.5)
                self.assertTrue(executor_shutdown_started.wait(timeout=1))
                clock.monotonic.return_value = cleanup_deadline + 0.5
                with self.assertRaises(TimeoutError):
                    closing.result(timeout=0.05)
                manager.finish_write_cache.assert_called_once()
                self.assertEqual(server.drain_finished_tasks(), ([], []))
            finally:
                release_http.set()
            closing.result(timeout=1)

        self.assertTrue(http_completed.is_set())
        self.assertEqual(seen_deadlines, [None, cleanup_deadline])
        manager.finish_write_cache.assert_called_once()
        request = manager.finish_write_cache.call_args.args[0]
        self.assertEqual(request["write_session_id"], "inflight")
        self.assertEqual(request["success_blocks"], {"bool_masks": {"values": [True]}})
        self.assertEqual(server._skipped_settlements, 2)
        self.assertCountEqual(
            server.drain_finished_tasks()[0],
            [
                RunningId(session, session)
                for session in ("inflight", "queued", "partial")
            ],
        )
        self.assertEqual(server.drain_finished_tasks(), ([], []))
        self.assertEqual(server._query_reply(b"drained"), b"yes")
        for _ in range(3):
            self.assertTrue(server._write_slots.acquire(blocking=False))
            self.addCleanup(server._write_slots.release)
        self.assertFalse(server._write_slots.acquire(blocking=False))

    def test_missing_rank_preserves_partial_lease_and_drains_ready_work(self):
        finish = MagicMock()
        server, send = self._make_server(finish)
        send(SendBlockStartEvent("r", "partial", [{}]))
        send(SendBlockFinishedEvent("r", 0, "partial", [True]))
        send(SendBlockStartEvent("other", "ready", [{}]))
        send(SendBlockFinishedEvent("other", 0, "ready", [True]))
        send(SendBlockFinishedEvent("other", 1, "ready", [True]))
        send(RankDrainedEvent(0))
        with (
            patch(
                "kv_cache_manager.py_connector.common.tp_coordinator._RANK_DRAIN_GRACE_SECONDS",
                0.01,
            ),
            self.assertRaisesRegex(RuntimeError, "did not receive all rank drain"),
        ):
            server.close_after_workers(0)
        finish.assert_called_once()
        self.assertEqual(finish.call_args.args[0], "ready")


class TestConfirmedEvents(unittest.TestCase):
    def test_completion_ack_timeout_is_visible_to_worker(self):
        class SocketError(Exception):
            pass

        context = MagicMock()
        socket = context.socket.return_value
        socket.recv.side_effect = SocketError("missing ACK")
        with (
            patch.object(zmq, "Context", return_value=context),
            patch.object(zmq, "ZMQError", SocketError),
        ):
            client = TpCoordinatorClient("127.0.0.1", 10010)
            self.addCleanup(client.close)
            worker = make_connector()
            worker._coordinator_client = client
            transfer = DataTransferManager.__new__(DataTransferManager)
            transfer._coordinator_client = client
            complete = transfer.create_load_done_callback("load", 0, 1, [23], 1)
            with ThreadPoolExecutor(max_workers=1) as executor:
                result = executor.submit(complete, [True])
                with self.assertRaises(EventDeliveryError) as delivery:
                    result.result(timeout=1)
            self.assertTrue(delivery.exception.possibly_delivered)
            self.assertEqual(socket.send.call_count, 2)
            self.assertEqual(
                socket.send.call_args_list[0], socket.send.call_args_list[1]
            )
            self.assertEqual(socket.close.call_count, 2)
            with self.assertRaisesRegex(
                RuntimeError, "TP completion delivery failed"
            ) as reported:
                worker.get_finished(set(), TairKvCacheConnectorMetadata(1))
            self.assertIs(reported.exception.__cause__, delivery.exception)

    def test_completion_retry_can_recover_a_lost_ack(self):
        context = MagicMock()
        with patch.object(zmq, "Context", return_value=context):
            client = TpCoordinatorClient("127.0.0.1", 10010)
        self.addCleanup(client.close)
        with patch.object(
            client, "_exchange_event", side_effect=[EventDeliveryError(True), b"ok"]
        ) as exchange:
            client.send(b"completion", completion=True)
        self.assertEqual(
            [call.args for call in exchange.call_args_list], [(b"completion",)] * 2
        )
        client.raise_if_completion_failed()

    def test_registration_distinguishes_rejection_from_missing_ack(self):
        context = MagicMock()
        socket = context.socket.return_value
        socket.recv.return_value = b"rejected"
        with patch.object(zmq, "Context", return_value=context):
            client = TpCoordinatorClient("127.0.0.1", 10010)
            self.addCleanup(client.close)
            with self.assertRaises(EventRejected):
                client.send(b"start")
            client.raise_if_completion_failed()

    def test_batch_registration_uses_one_exchange_with_short_deadline(self):
        context = MagicMock()
        with patch.object(zmq, "Context", return_value=context):
            client = TpCoordinatorClient("127.0.0.1", 10010)
        self.addCleanup(client.close)
        socket = context.socket.return_value
        socket.recv.return_value = b"[true,false]"
        with patch.object(tp_coordinator, "time", wraps=time) as clock:
            clock.monotonic.return_value = 100.0

            def connect(_):
                clock.monotonic.return_value = 100.03125

            def send(_):
                clock.monotonic.return_value = 100.0625

            socket.connect.side_effect = connect
            socket.send.side_effect = send
            result = client.register_saves(
                [
                    SendBlockStartEvent("first", "one", [{}]),
                    SendBlockStartEvent("second", "two", [{}]),
                ]
            )
        self.assertEqual(result, [True, False])
        socket.connect.assert_called_once()
        socket.send.assert_called_once()
        socket.recv.assert_called_once()
        self.assertEqual(socket.sndtimeo, 69)
        self.assertEqual(socket.rcvtimeo, 38)


if __name__ == "__main__":
    unittest.main()
