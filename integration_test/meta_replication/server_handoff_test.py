"""Planned leader handoff through the Admin API with real metadata processes."""

from concurrent.futures import ThreadPoolExecutor
import os
import signal
import sys
import unittest
from urllib.parse import urlsplit

from integration_test.meta_replication import server_failover_test as failover
from integration_test.meta_replication.server_replication_test import ServerReplicationTestBase
from integration_test.meta_replication.tcp_relay import TcpRelay


class ServerHandoffTest(ServerReplicationTestBase):
    lease_ms = 2000
    loop_interval_ms = 50
    _boot_pair = failover.ServerFailoverTest._boot_pair
    _query = failover.ServerFailoverTest._query
    _write = failover.ServerFailoverTest._write

    def _memory_caught_up(self, minimum=2):
        values = self._replication_values()
        published = values.get("published_records", 0)
        return published >= minimum and published == values.get("replica_memory_records")

    def _expect_locations(self, node, key, expected):
        response = self._query(node, key)
        self.assertEqual("OK", self._status(response), response)
        self.assertEqual(expected, response["locations"])

    def test_planned_handoff_waits_for_hot_memory_with_no_standby_disk(self):
        self._boot_pair(missing_standby_disk=True)
        self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        before = self._replication_values()
        self.assertEqual(0, before.get("replica_durable_records"), before)
        self.assertEqual(5, before.get("backup_quality"), before)

        standby = self.processes[0]
        with ThreadPoolExecutor(max_workers=1) as pool:
            standby.send_signal(signal.SIGSTOP)
            try:
                def stopped():
                    pid, status = os.waitpid(standby.pid, os.WUNTRACED | os.WNOHANG)
                    if pid:
                        self.assertTrue(os.WIFSTOPPED(status), status)
                    return pid != 0

                self._wait(stopped)
                expected = self._write(1, self.KEY + 1)
                operation = pool.submit(self._post, 1, "leaderDemote")
                self._wait(lambda: operation.done()
                           or self._status(self._query(1, self.KEY + 1)) == "SERVER_NOT_LEADER")
                self.assertFalse(operation.done(), "handoff returned before the standby could apply the write")
            finally:
                if standby.poll() is None:
                    standby.send_signal(signal.SIGCONT)
            result = operation.result(timeout=4)
        self.assertEqual("OK", self._status(result), result)
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(1, self.KEY + 1)))
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY + 1, expected)
        self._write(0, self.KEY + 2)
        self.assertTrue((self.root / "replica-0").is_file())
        self.assertEqual({"": 1}, self._event_counts(1, "handoff_attempts"))
        self.assertEqual({"busy": 0, "not_ready": 0, "not_leader": 0, "release_unconfirmed": 0, "internal": 0},
                         self._event_counts(1, "handoff_failures"))
        self.assertEqual({"manual": 1, "worker_stall": 0, "lease_lost": 0, "shutdown": 0},
                         self._event_counts(1, "leader_demotions"))
        self.assertGreater(self._node_values(1)["last_handoff_duration_ms"], 0)
        self.assertEqual({"": 1}, self._event_counts(0, "leader_activations"))

    def test_handoff_timeout_keeps_current_primary_and_reopens_requests(self):
        relay = TcpRelay(("127.0.0.1", self.ports[0][0]))
        self.addCleanup(relay.stop)
        self._start(1, {"kvcm.meta_replication.peer_endpoint": relay.endpoint,
                        "kvcm.meta_replication.handoff_timeout_ms": 750})
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._start(0)
        self._wait(lambda: self._replication_values(1).get("state") == 2)
        self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        before = self._replication_values()["replica_memory_records"]
        relay.disconnect()
        expected = self._write(1, self.KEY + 1)

        def published_while_isolated():
            values = self._replication_values()
            self.assertEqual(before, values.get("replica_memory_records"), values)
            return values.get("published_records", 0) > before

        self._wait(published_while_isolated)
        result = self._post(1, "leaderDemote")
        self.assertEqual("SERVICE_NOT_READY", self._status(result), result)
        self._expect_locations(1, self.KEY + 1, expected)
        self.assertEqual("OK", self._status(self._post(1, "listStorage")))
        self._wait_readable_standby(0)
        stale = self._query(0, self.KEY + 1)
        self.assertEqual("OK", self._status(stale), stale)
        self.assertFalse(stale.get("locations"), stale)
        self._write(1, self.KEY + 2)
        relay.reconnect()
        self._wait(lambda: self._memory_caught_up(minimum=before + 4))
        self._expect_locations(0, self.KEY + 1, expected)
        self.assertEqual({"": 1}, self._event_counts(1, "handoff_attempts"))
        self.assertEqual(1, self._event_counts(1, "handoff_failures")["not_ready"])
        self.assertEqual(0, sum(self._event_counts(1, "leader_demotions").values()))
        self.assertGreater(self._node_values(1)["last_handoff_duration_ms"], 0)
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._post(0, "leaderDemote")))
        self.assertEqual(1, self._event_counts(0, "handoff_failures")["not_leader"])
        self.assertEqual({"": 1}, self._event_counts(0, "handoff_attempts"))

    def test_caught_up_standby_without_coordination_cannot_receive_handoff(self):
        redis = urlsplit(self.uri)
        relay = TcpRelay((redis.hostname, redis.port))
        self.addCleanup(relay.stop)
        self._start(1, {"kvcm.meta_replication.handoff_timeout_ms": 750})
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._start(0, {"kvcm.coordination.uri": redis._replace(netloc=relay.endpoint).geturl()})
        expected = self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        before = self._replication_values()["replica_memory_records"]

        relay.disconnect()
        self._wait(lambda: relay.rejected_connections > 0)
        self.assertTrue(self._memory_caught_up())
        result = self._post(1, "leaderDemote")
        self.assertEqual("SERVICE_NOT_READY", self._status(result), result)
        self._expect_locations(1, self.KEY, expected)
        self._wait(lambda: not self._post(0, "checkHealth")["read_ready"])
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(0, self.KEY)))
        self._write(1, self.KEY + 1)
        relay.reconnect()
        self._wait(lambda: self._memory_caught_up(minimum=before + 2))


if __name__ == "__main__":
    ServerReplicationTestBase.master_binary = os.path.abspath(sys.argv.pop(1))
    unittest.main()
