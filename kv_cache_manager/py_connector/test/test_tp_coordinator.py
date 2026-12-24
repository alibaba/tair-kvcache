"""Unit tests for TpCoordinatorServer race condition tolerance."""

import threading
import time
import unittest
import socket as socket_module


from typing import get_args

import zmq

from kv_cache_manager.py_connector.common.tp_coordinator import (
    CoordinateEventUnion,
    CoordinateMessage,
    CoordinateMsgSerializer,
    LoadBlockFinishedEvent,
    LoadRequestFinishedEvent,
    RunningId,
    SendBlockFinishedEvent,
    SendBlockStartEvent,
    StorageConfigsEvent,
    TpCoordinatorClient,
    TpCoordinatorServer,
    msg_type_mapping,
)


def _find_free_port():
    """Find a base port whose (port, port + 1) pair is free.

    The coordinator binds the query socket at `base_port + 1`, so a free base
    port alone is not enough: if the neighbour is taken, the bind raises inside
    the coordinator thread and takes the PULL socket with it.
    """
    while True:
        with socket_module.socket(
            socket_module.AF_INET, socket_module.SOCK_STREAM
        ) as s:
            s.bind(("", 0))
            base = s.getsockname()[1]
        try:
            with (
                socket_module.socket(
                    socket_module.AF_INET, socket_module.SOCK_STREAM
                ) as a,
                socket_module.socket(
                    socket_module.AF_INET, socket_module.SOCK_STREAM
                ) as b,
            ):
                a.bind(("127.0.0.1", base))
                b.bind(("127.0.0.1", base + 1))
        except OSError:
            continue
        return base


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
        self.server._coordinator_running = False
        # Don't join - thread is blocked on recv() and will be cleaned up as daemon
        self.client._socket.close()
        self.client._zmq_context.term()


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
        self.server._coordinator_running = False
        # Don't join - thread is blocked on recv() and will be cleaned up as daemon
        self.client._socket.close()
        self.client._zmq_context.term()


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

    def test_late_duplicate_after_completion_is_not_a_new_session(self):
        start = CoordinateMessage(
            time.time(),
            SendBlockStartEvent(
                request_id="req-late",
                write_session_id="session-late",
                locations=[],
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(start))
        for rank in (0, 1):
            self.client.send(
                CoordinateMsgSerializer.dumps(
                    CoordinateMessage(
                        time.time(),
                        SendBlockFinishedEvent(
                            request_id="req-late",
                            tp_rank=rank,
                            write_session_id="session-late",
                            is_success_list=[],
                        ),
                    )
                )
            )
        self.assertTrue(self.callback_event.wait(timeout=5))
        deadline = time.time() + 5
        while time.time() < deadline:
            saving, _ = self.server.get_finished_tasks()
            if saving == ["req-late"]:
                break
            time.sleep(0.01)
        self.assertEqual(saving, ["req-late"])

        # Both a repeated verdict and a repeated start arrive after the fold.
        self.client.send(
            CoordinateMsgSerializer.dumps(
                CoordinateMessage(
                    time.time(),
                    SendBlockFinishedEvent(
                        request_id="req-late",
                        tp_rank=1,
                        write_session_id="session-late",
                        is_success_list=[],
                    ),
                )
            )
        )
        self.client.send(CoordinateMsgSerializer.dumps(start))
        time.sleep(0.2)

        self.assertEqual(len(self.callback_results), 1)
        self.assertEqual(self.server.get_finished_tasks(), ([], []))

    def tearDown(self):
        self.server._coordinator_running = False
        # Don't join - thread is blocked on recv() and will be cleaned up as daemon
        self.client._socket.close()
        self.client._zmq_context.term()


ROSTER = (
    '[{"type": "file", "is_available": true, '
    '"global_unique_name": "nfs_01", "storage_spec": {"root_path": "/kv/"}}]'
)


def _wait_for_roster(client, expected, timeout_s=5.0):
    """Polls until the published roster is visible, or returns the last answer.

    A PUSH/PULL pair has no back-pressure: the event is queued and the query
    socket may be answered before the coordinator thread has consumed it.
    """
    deadline = time.monotonic() + timeout_s
    answer = None
    while time.monotonic() < deadline:
        answer = client.roster(timeout_ms=500)
        if answer == expected:
            return answer
        time.sleep(0.01)
    return answer


def _shutdown(client):
    """Closes both of the client's sockets, then its context.

    `Context.term()` blocks on a socket that is still open, and the query socket
    is created lazily by the first question -- so a test that only closes the
    PUSH one hangs instead of failing.
    """
    for open_socket in (client._socket, client._query_socket):
        if open_socket is not None:
            open_socket.close(linger=0)
    client._zmq_context.term()


class TestTpCoordinatorRosterChannel(unittest.TestCase):
    """The storage roster travels scheduler -> coordinator -> every worker.

    Only the registrant sees the `registerInstance` reply, and the engine's
    workers are in other processes and other pods, so the array reaches them
    through the coordinator. Two things have to hold for that to be safe: the
    string arrives byte for byte (the SDK parses it with its own schema), and a
    worker that asks before the registration lands gets an answer it can retry
    in instead of a wrong one.
    """

    def setUp(self):
        self.port = _find_free_port()
        self.server = TpCoordinatorServer("127.0.0.1", self.port, 1, lambda *a: None)
        _wait_for_server(self.port)
        self.client = TpCoordinatorClient("127.0.0.1", self.port)

    def tearDown(self):
        self.server._coordinator_running = False
        _shutdown(self.client)

    def _publish(self, roster):
        self.client.send(
            CoordinateMsgSerializer.dumps(
                CoordinateMessage(time.time(), StorageConfigsEvent(roster))
            )
        )

    def test_a_published_roster_comes_back_unchanged(self):
        self._publish(ROSTER)
        # Byte for byte: whitespace, key order and the fields no connector code
        # reads all have to survive, because the client parses this string.
        self.assertEqual(_wait_for_roster(self.client, ROSTER), ROSTER)

    def test_a_worker_that_asks_before_the_registration_is_told_so(self):
        # Empty, not None: the coordinator answered, the roster is simply not
        # there yet, and that is a state to retry in rather than a broken channel.
        self.assertEqual(self.client.roster(timeout_ms=500), "")

    def test_an_unreachable_coordinator_is_not_an_empty_roster(self):
        """`None` and `""` are different facts: one retries, one investigates."""
        port = _find_free_port()
        absent = TpCoordinatorClient("127.0.0.1", port)
        try:
            self.assertIsNone(absent.roster(timeout_ms=200))
        finally:
            _shutdown(absent)

    def test_a_second_roster_cannot_replace_the_frozen_one(self):
        self._publish(ROSTER)
        self.assertEqual(_wait_for_roster(self.client, ROSTER), ROSTER)

        # The layout is frozen at the first registration, so a different array
        # means something is wrong upstream of this channel. Keeping the first
        # one keeps every worker writing to the storage the manager allocates
        # from; taking the second one would silently move the writes.
        second = ROSTER.replace("nfs_01", "nfs_02")
        self._publish(second)
        # Give the coordinator a moment to (wrongly) take it, then look again.
        _wait_for_roster(self.client, second, timeout_s=0.3)
        self.assertEqual(self.client.roster(timeout_ms=500), ROSTER)

    def test_the_load_history_answer_is_unchanged(self):
        """The second command shares the socket with the first: neither breaks."""
        self._publish(ROSTER)
        self.assertEqual(self.client.finished_loads(timeout_ms=500), set())
        self.assertEqual(_wait_for_roster(self.client, ROSTER), ROSTER)

    def test_an_unknown_command_is_not_answered_as_a_roster(self):
        """A server that does not know a command must not look like it does.

        The marker is what keeps a future command's answer (or a load history
        from a server built before this one) from being parsed as an array.
        """
        with self.client._zmq_context.socket(zmq.REQ) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.RCVTIMEO, 1000)
            socket.connect("tcp://127.0.0.1:%d" % (self.port + 1))
            socket.send(b"no-such-command")
            self.assertEqual(socket.recv(), b"?")

    def test_a_reply_that_predates_the_command_is_not_taken_for_a_roster(self):
        """An older coordinator answers `roster` with its load history.

        That answer has no marker, so it is `None` -- "the build is wrong" -- not
        a roster, and not an empty one either (which would say "wait").
        """
        stale = TpCoordinatorClient("127.0.0.1", self.port + 1)  # query port + 2
        try:
            with self.client._zmq_context.socket(zmq.REP) as socket:
                socket.setsockopt(zmq.LINGER, 0)
                socket.bind("tcp://127.0.0.1:%d" % (self.port + 2))
                answers = {}

                def ask():
                    answers["roster"] = stale.roster(timeout_ms=2000)

                asking = threading.Thread(target=ask)
                asking.start()
                socket.recv()
                socket.send(b"req-abc")  # what a pre-roster server does
                asking.join(timeout=5)
            self.assertIsNone(answers.get("roster"))
        finally:
            _shutdown(stale)


class TestTpCoordinatorSaveRetirementChannel(unittest.TestCase):
    """A request-level retirement is a consumable item for every other rank."""

    def setUp(self):
        self.port = _find_free_port()
        self.server = TpCoordinatorServer("127.0.0.1", self.port, 32, lambda *a: None)
        _wait_for_server(self.port)
        self.client = TpCoordinatorClient("127.0.0.1", self.port)

    def tearDown(self):
        self.server._coordinator_running = False
        _shutdown(self.client)

    def test_every_rank_consumes_every_retirement_exactly_once(self):
        self.server.publish_finished_saving({"req-a"})
        self.server.publish_finished_saving({"req-b"})

        for rank in range(1, 32):
            self.assertEqual(
                self.client.finished_saves(rank, timeout_ms=500),
                {"req-a", "req-b"},
            )

        for rank in range(1, 32):
            self.assertEqual(self.client.finished_saves(rank, timeout_ms=500), set())

        # A new completion is queued after the old ones were consumed; the old
        # history must not be broadcast again, and the new item must not be lost.
        self.server.publish_finished_saving({"req-c"})
        self.assertEqual(self.client.finished_saves(7, timeout_ms=500), {"req-c"})
        self.assertEqual(self.client.finished_saves(7, timeout_ms=500), set())
        self.assertEqual(self.client.finished_saves(0, timeout_ms=500), set())


class TestTpCoordinatorEventRegistry(unittest.TestCase):
    def test_every_event_type_is_in_the_serializer_mapping(self):
        """A type missing from the mapping is dropped in silence.

        `CoordinateMsgSerializer.loads` looks the event up by its `type` string
        and the PULL loop catches the `KeyError`, so an event whose type was not
        registered simply never arrives.
        """
        for event in get_args(CoordinateEventUnion):
            declared = event.__dataclass_fields__["type"].default
            self.assertIn(declared, msg_type_mapping)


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

    def _send(self, tp_rank, failed, epoch=7):
        msg = CoordinateMessage(
            time.time(),
            LoadBlockFinishedEvent(
                request_id="req-load",
                tp_rank=tp_rank,
                epoch=epoch,
                failed_block_idxs=failed,
            ),
        )
        self.client.send(CoordinateMsgSerializer.dumps(msg))

    def _poll_failed(self, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            failed = self.server.get_failed_loading_block_idxs()
            if failed:
                return failed
            time.sleep(0.01)
        return set()

    def test_request_failure_drains_with_last_rank_completion(self):
        for rank, failed in [(1, True), (0, False)]:
            event = LoadRequestFinishedEvent("req-load", rank, 7, failed)
            self.client.send(
                CoordinateMsgSerializer.dumps(CoordinateMessage(time.time(), event))
            )
        expected = RunningId("7", "req-load")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            _, loading, failed = self.server.get_finished_tasks_with_failures()
            if loading:
                break
            self.assertFalse(failed)
            time.sleep(0.01)
        self.assertEqual(loading, [expected])
        self.assertEqual(failed, {"req-load"})
        self.assertEqual(self.server.get_failed_loading_block_idxs(), set())
        self.assertEqual(
            self.server.get_finished_tasks_with_failures(), ([], [], set())
        )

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

    def test_failures_reported_when_success_arrives_first(self):
        # Arrival order must not matter.
        self._send(1, [])
        self._send(0, [9])
        self.assertEqual(self._poll_failed(), {9})

    def test_completion_history_and_drain_keep_the_load_epoch(self):
        self._send(0, [])
        self._send(1, [4])
        self.assertEqual(self._poll_failed(), {4})
        expected = RunningId("7", "req-load")

        self.assertEqual(self.client.finished_load_ids(timeout_ms=500), {expected})
        _, loading = self.server.get_finished_tasks_with_ids()
        self.assertEqual(loading, [expected])

    def test_late_duplicate_does_not_complete_the_same_epoch_twice(self):
        self._send(0, [4])
        self._send(1, [])
        self.assertEqual(self._poll_failed(), {4})
        expected = RunningId("7", "req-load")
        deadline = time.time() + 5
        while time.time() < deadline:
            _, loading = self.server.get_finished_tasks_with_ids()
            if loading == [expected]:
                break
            time.sleep(0.01)
        self.assertEqual(loading, [expected])

        self._send(0, [])
        self._send(1, [9])
        time.sleep(0.2)

        self.assertEqual(self.server.get_finished_tasks_with_ids(), ([], []))
        self.assertEqual(self.server.get_failed_loading_block_idxs(), set())
        self.assertEqual(self.server._loading_id_history.count(expected), 1)

    def test_same_request_has_an_independent_completion_per_epoch(self):
        self._send(0, [], epoch=7)
        self._send(1, [], epoch=7)
        self._send(0, [], epoch=8)
        self._send(1, [], epoch=8)

        expected = {RunningId("7", "req-load"), RunningId("8", "req-load")}
        deadline = time.time() + 5
        loading = []
        while time.time() < deadline:
            _, loading = self.server.get_finished_tasks_with_ids()
            if set(loading) == expected:
                break
            time.sleep(0.01)
        self.assertEqual(set(loading), expected)
        self.assertEqual(self.client.finished_load_ids(timeout_ms=500), expected)

    def tearDown(self):
        self.server._coordinator_running = False
        _shutdown(self.client)


if __name__ == "__main__":
    unittest.main()
