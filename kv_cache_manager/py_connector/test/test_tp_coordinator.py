"""Unit tests for TpCoordinatorServer race condition tolerance."""

import threading
import time
import unittest
from unittest.mock import patch

import zmq
import socket as socket_module


from kv_cache_manager.py_connector.common.tp_coordinator import (
    CoordinateMessage,
    CoordinateMsgSerializer,
    LoadBlockFinishedEvent,
    LoadId,
    SendBlockFinishedEvent,
    SendBlockStartEvent,
    TpCoordinatorClient,
    TpCoordinatorServer,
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

    def test_query_failure_preserves_both_listeners(self):
        self.server.publish_finished_saving({"saved"})
        with patch.object(
            self.server, "_query_reply", side_effect=ValueError("bad query")
        ):
            self.assertIsNone(self.client.finished_saves(1, {"saved"}))
        self.assertEqual(self.client.finished_saves(1, {"saved"}), {"saved"})
        self._send(0, [3])
        self._send(1, [])
        self.assertEqual(self._poll_failed(), {3})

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


if __name__ == "__main__":
    unittest.main()
