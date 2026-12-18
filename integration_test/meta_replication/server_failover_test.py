"""Hot standby takeover and stale-primary isolation using actual metadata processes."""

import json
import os
import signal
import sys
import time
import unittest

from integration_test.meta_replication.server_replication_test import ServerReplicationTestBase


class ServerFailoverTest(ServerReplicationTestBase):
    lease_ms = 2000
    loop_interval_ms = 50

    def setUp(self):
        super().setUp()
        self.paused = set()
        self.addCleanup(self._resume_all)

    def _pause(self, process):
        process.send_signal(signal.SIGSTOP)
        self.paused.add(process)

    def _resume(self, process):
        if process.poll() is None:
            process.send_signal(signal.SIGCONT)
        self.paused.discard(process)

    def _resume_all(self):
        for process in tuple(self.paused):
            self._resume(process)

    def _boot_pair(self, missing_standby_disk=False):
        if missing_standby_disk:
            (self.root / "replica-0").write_text("not a directory")
        self._start(1)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._start(0)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "SERVER_NOT_LEADER")
        self._wait(lambda: self._replication_values(1).get("state") == 2)

    def _query(self, node, key):
        return self._post(node, "getCacheLocation", {
            "instance_id": self.INSTANCE, "block_keys": [key], "query_type": "QT_PREFIX_MATCH"
        }, meta=True)

    def _write(self, node, key):
        start = self._post(node, "startWriteCache", {
            "instance_id": self.INSTANCE, "block_keys": [key], "write_timeout_seconds": 30
        }, meta=True)
        self.assertEqual("OK", self._status(start), start)
        finish = self._post(node, "finishWriteCache", {
            "instance_id": self.INSTANCE,
            "write_session_id": start["write_session_id"],
            "success_blocks": {"bool_masks": {"values": [True]}}
        }, meta=True)
        self.assertEqual("OK", self._status(finish), finish)
        found = self._query(node, key)
        self.assertEqual("OK", self._status(found), found)
        self.assertEqual(start["locations"], found["locations"])
        return found["locations"]

    def _memory_caught_up(self):
        values = self._replication_values()
        published = values.get("published_records", 0)
        # Wait for both WRITING and SERVING, not only the first published update.
        return published >= 2 and published == values.get("replica_memory_records")

    def _takeover(self, expected_locations):
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        found = self._query(0, self.KEY)
        self.assertEqual("OK", self._status(found), found)
        self.assertEqual(expected_locations, found["locations"])
        return self._write(0, self.KEY + 1)

    def _kill_primary(self):
        process = self.processes.pop(1)
        process.kill()
        process.wait(timeout=5)

    def test_paused_primary_cannot_serve_after_hot_takeover(self):
        self._boot_pair()
        self._wait(lambda: self._node_values(1).get("accepting_requests") == 1 and
                   self._node_values(0).get("accepting_requests") == 0)
        self.assertEqual({"": 1}, self._event_counts(1, "leader_activations"))
        self.assertEqual({"": 0}, self._event_counts(0, "leader_activations"))
        original = self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        primary = self.processes[1]
        self._pause(primary)
        new_locations = self._takeover(original)
        self._resume(primary)
        rejected = self._query(1, self.KEY)
        self.assertEqual("SERVER_NOT_LEADER", self._status(rejected), rejected)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "SERVER_NOT_LEADER")
        found = self._query(0, self.KEY + 1)
        self.assertEqual("OK", self._status(found), found)
        self.assertEqual(new_locations, found["locations"])
        self._wait(lambda: self._event_counts(1, "leader_demotions").get("lease_lost") == 1)
        self._wait(lambda: self._node_values(1).get("accepting_requests") == 0 and
                   self._node_values(0).get("accepting_requests") == 1)
        self._wait(lambda: self._replication_values(1).get("state") == 0 and
                   "published_records" not in self._replication_values(1))
        self.assertEqual({"manual": 0, "worker_stall": 0, "lease_lost": 1, "shutdown": 0},
                         self._event_counts(1, "leader_demotions"))
        self.assertEqual({"": 1}, self._event_counts(1, "leader_activations"))
        self.assertEqual({"": 1}, self._event_counts(0, "leader_activations"))
        self.assertEqual({"": 0}, self._event_counts(0, "leader_activation_failures"))
        self.assertGreater(self._node_values(0)["last_promotion_duration_ms"], 0)

    def test_failed_promotion_is_not_a_demotion(self):
        # A valid, fresh directory passes election checks, but RocksDB rejects
        # the invalid batch size when the lease holder opens the index.
        table = "kvcache_registry:replication-it:instance_group"
        group = json.loads(self.redis.command("HGET", table, self.GROUP))
        backend = group["cache_config"]["meta_indexer_config"]["meta_storage_backend_config"]
        backend["storage_uri"] += "&async_max_batch=0"
        self.redis.command("HSET", table, self.GROUP, json.dumps(group))
        self._start(1)
        self._wait(lambda: self._node_values(1).get("leader_activation_failures_total") == 1)
        self.assertEqual({"": 0}, self._event_counts(1, "leader_activations"))
        self.assertEqual(0, sum(self._event_counts(1, "leader_demotions").values()))
        self.assertGreater(self._node_values(1)["last_promotion_duration_ms"], 0)

    def test_restarted_primary_only_reads_after_rejoining_as_standby(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        self._kill_primary()
        new_locations = self._takeover(original)
        self._start(1)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "SERVER_NOT_LEADER")
        self._wait_readable_standby(1)
        deadline = time.monotonic() + self.lease_ms / 1000 + 0.5
        while time.monotonic() < deadline:
            self._assert_write_rejected(1, self.KEY + 2)
            for node in (0, 1):
                found = self._query(node, self.KEY + 1)
                self.assertEqual("OK", self._status(found), found)
                self.assertEqual(new_locations, found["locations"])
            time.sleep(0.1)
        self._write(0, self.KEY + 2)

    def test_unavailable_standby_disk_does_not_prevent_hot_takeover(self):
        self._boot_pair(missing_standby_disk=True)
        original = self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        values = self._replication_values()
        self.assertEqual(0, values.get("replica_durable_records"), values)
        self.assertEqual(5, values.get("backup_quality"), values)
        self._wait_readable_standby(0)
        self.assertEqual(original, self._query(0, self.KEY)["locations"])
        self._kill_primary()
        self._takeover(original)
        self.assertTrue((self.root / "replica-0").is_file())

    def test_redis_pause_expires_primary_admission_without_request_redis_calls(self):
        self._boot_pair()
        self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        self._pause(self.redis.process)
        time.sleep(self.lease_ms / 1000 + 0.3)
        for node in (1, 0):
            response = self._query(node, self.KEY)
            self.assertEqual("SERVER_NOT_LEADER", self._status(response), response)


if __name__ == "__main__":
    ServerReplicationTestBase.master_binary, ServerReplicationTestBase.probe_binary = [
        os.path.abspath(sys.argv.pop(1)) for _ in range(2)]
    unittest.main()
