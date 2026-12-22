#!/usr/bin/env python3
"""Deterministic readiness regressions for the native RocksDB Client test."""

import unittest
from unittest import mock

import rocksdb_client_restart_test as restart_test


def response(code, message=""):
    return {"header": {"status": {"code": code, "message": message}}}


class RestartReadinessTest(unittest.TestCase):
    def setUp(self):
        self.case = restart_test.RestartCase.__new__(restart_test.RestartCase)
        self.case.process = mock.Mock()
        self.case.process.poll.return_value = None
        self.case.term = 2
        self.case.request = mock.Mock()

    def test_waits_for_meta_gate_after_positive_election_health(self):
        gate_codes = iter(("SERVICE_NOT_READY", "SERVER_NOT_LEADER", "INSTANCE_NOT_EXIST"))
        current_code = [next(gate_codes)]
        queried_instances = set()

        def request(path, payload):
            if path == "/api/checkHealth":
                return dict(response("OK"), is_health=True, is_leader=True)
            if path == "/api/getCacheLocation":
                # A missing collector returns this even while admission is closed.
                return response("INSTANCE_NOT_EXIST")
            self.assertEqual("/api/getInstanceInfo", path)
            queried_instances.add(payload["instance_id"])
            return response(current_code[0])

        def advance_gate(_seconds):
            current_code[0] = next(gate_codes)

        self.case.request.side_effect = request
        with mock.patch.object(restart_test.time, "sleep", side_effect=advance_gate) as sleep:
            self.case.wait_ready(allow_missing=True)

        self.assertEqual(2, sleep.call_count)
        self.assertEqual({"restart-instance-a", "restart-instance-b"}, queried_instances)

    def test_waits_for_each_instances_query_endpoint(self):
        calls = {"restart-instance-a": 0, "restart-instance-b": 0}

        def request(path, payload):
            instance = payload["instance_id"]
            if path == "/api/getInstanceInfo":
                return response("OK")
            self.assertEqual("/api/getCacheLocation", path)
            self.assertTrue(payload["block_keys"])
            self.assertEqual("QT_PREFIX_MATCH", payload["query_type"])
            calls[instance] += 1
            if instance == "restart-instance-b" and calls[instance] < 3:
                return response("SERVICE_NOT_READY")
            return response("OK")

        self.case.request.side_effect = request
        with mock.patch.object(restart_test.time, "sleep") as sleep:
            self.case.wait_ready(allow_missing=False)

        self.assertGreaterEqual(calls["restart-instance-a"], 1)
        self.assertEqual(3, calls["restart-instance-b"])
        self.assertEqual(2, sleep.call_count)

    def test_missing_instance_after_restart_fails_immediately(self):
        self.case.request.return_value = response("INSTANCE_NOT_EXIST")
        with mock.patch.object(restart_test.time, "sleep") as sleep:
            with self.assertRaisesRegex(AssertionError, "INSTANCE_NOT_EXIST"):
                self.case.wait_ready(allow_missing=False)
        sleep.assert_not_called()

    def test_backend_errors_fail_immediately(self):
        for code, message in (("INTERNAL_ERROR", "unexpected metadata failure"), ("IO_ERROR", "storage failure")):
            with self.subTest(code=code):
                self.case.request.return_value = response(code, message)
                with mock.patch.object(restart_test.time, "sleep") as sleep:
                    with self.assertRaisesRegex(AssertionError, code):
                        self.case.wait_ready()
                sleep.assert_not_called()

    def test_timeout_preserves_last_gate_response(self):
        now = [0.0]
        self.case.request.return_value = response("SERVICE_NOT_READY", "request gate is closed")

        def advance_clock(_seconds):
            now[0] += 1.0

        with mock.patch.object(restart_test.time, "monotonic", side_effect=lambda: now[0]):
            with mock.patch.object(restart_test.time, "sleep", side_effect=advance_clock):
                with self.assertRaises(AssertionError) as raised:
                    self.case.wait_ready(timeout=0.5)

        diagnostic = str(raised.exception)
        self.assertIn("Master readiness timed out", diagnostic)
        self.assertIn("SERVICE_NOT_READY", diagnostic)
        self.assertIn("request gate is closed", diagnostic)

    def test_process_exit_is_not_retried_as_readiness(self):
        self.case.process.poll.return_value = 7
        with mock.patch.object(restart_test.time, "sleep") as sleep:
            with self.assertRaisesRegex(AssertionError, "Master exited"):
                self.case.wait_ready()
        self.case.request.assert_not_called()
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
