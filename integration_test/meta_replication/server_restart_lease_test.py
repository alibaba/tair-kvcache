"""Early lease release and standby takeover using real processes and Redis."""

import os
import signal
import sys
import time
import unittest

from integration_test.meta_replication import server_failover_test as failover
from integration_test.meta_replication.server_replication_test import (
    MultiStandbyReplicationTestBase, ServerReplicationTestBase,
)


class ServerRestartLeaseTest(ServerReplicationTestBase):
    lease_ms = 20000
    loop_interval_ms = 50
    _boot_pair = failover.ServerFailoverTest._boot_pair
    _kill_primary = failover.ServerFailoverTest._kill_primary
    _memory_caught_up = failover.ServerFailoverTest._memory_caught_up
    _query = failover.ServerFailoverTest._query
    _write = failover.ServerFailoverTest._write

    def setUp(self):
        super().setUp()
        self.lease_dir = self.root / "leases"
        self.lease_dir.mkdir(mode=0o700)

    def _lease_file(self, node):
        return self.lease_dir / f"node-{node}.lease"

    def _lock_key(self):
        return "kvcm_replication-it_lock:_TAIR_KVCM_LEADER_KEY/column-0"

    def _lock_owner(self):
        return self.redis.command("GET", self._lock_key())

    def _start(self, node, extra_settings=None):
        settings = {"kvcm.meta_replication.restart_lease_file": self._lease_file(node)}
        settings.update(extra_settings or {})
        super()._start(node, settings)

    def test_restarted_primary_releases_its_previous_lease_before_expiry(self):
        self._boot_pair()
        expected = self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        pending = self._post(1, "startWriteCache", {
            "instance_id": self.INSTANCE, "block_keys": [self.KEY + 2], "write_timeout_seconds": 120
        }, meta=True)
        self.assertEqual("OK", self._status(pending), pending)
        old_owner = self._lock_owner()
        self.assertTrue(old_owner)
        self._kill_primary()

        self.assertEqual(old_owner, self._lock_owner())
        sampled_at = time.monotonic()
        remaining_ms = self.redis.command("PTTL", self._lock_key())
        self.assertGreater(remaining_ms, self.lease_ms // 2)

        unavailable = self._post(0, "startWriteCache", {
            "instance_id": self.INSTANCE, "block_keys": [self.KEY + 3], "write_timeout_seconds": 30
        }, meta=True)
        self.assertEqual("SERVER_NOT_LEADER", self._status(unavailable), unavailable)
        self.assertFalse(unavailable.get("write_session_id"), unavailable)

        self._start(1)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        deadline = sampled_at + remaining_ms / 1000
        self.assertLess(time.monotonic(), deadline, "standby became ready only after the old lease could expire")
        standby_owner = self._post(0, "getManagerClusterInfo")["self_node_id"]
        self.assertNotEqual(old_owner, standby_owner)
        self.assertEqual(standby_owner, self._lock_owner())

        self._wait(lambda: self._status(self._post(1, "listStorage")) == "SERVER_NOT_LEADER")
        found = self._query(0, self.KEY)
        self.assertEqual("OK", self._status(found), found)
        self.assertEqual(expected, found["locations"])

        # The standby replicates index changes, but does not inherit active write sessions.
        rejected = self._post(0, "finishWriteCache", {
            "instance_id": self.INSTANCE,
            "write_session_id": pending["write_session_id"],
            "success_blocks": {"bool_masks": {"values": [True]}}
        }, meta=True)
        self.assertEqual("INTERNAL_ERROR", self._status(rejected), rejected)
        self.assertIn("write_session_id has been deleted", rejected["header"]["status"]["message"])
        self._write(0, self.KEY + 1)

    def test_missing_restart_record_falls_back_to_lease_expiry(self):
        self._check_unusable_restart_record("missing")

    def test_truncated_restart_record_falls_back_to_lease_expiry(self):
        self._check_unusable_restart_record("truncated")

    def test_different_boot_id_falls_back_to_lease_expiry(self):
        self._check_unusable_restart_record("different_boot")

    def _check_unusable_restart_record(self, fault):
        self.lease_ms = 3000
        self._boot_pair()
        expected = self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        old_owner = self._lock_owner()
        self.assertTrue(old_owner)
        self._kill_primary()
        record = self._lease_file(1)
        content = record.read_bytes()
        self.assertTrue(content)
        if fault == "missing":
            record.unlink()
        elif fault == "truncated":
            record.write_bytes(content[:-1])
        else:
            boot_id = content.split(b":", 2)[1]
            self.assertEqual(36, len(boot_id))
            record.write_bytes(content.replace(boot_id, b"00000000-0000-0000-0000-000000000000", 1))

        # Keep the old disk offline so only the hot standby is eligible after expiry.
        (self.root / "source").rename(self.root / "source-offline")
        observed = time.monotonic()
        remaining_ms = self.redis.command("PTTL", self._lock_key())
        self.assertGreater(remaining_ms, self.lease_ms // 2)
        self._start(1, {"kvcm.meta_recovery.retry_interval_ms": 100})
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "SERVER_NOT_LEADER")
        self.assertEqual(old_owner, self._lock_owner())
        self._assert_write_rejected(0, self.KEY + 3)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self.assertGreaterEqual((time.monotonic() - observed) * 1000, remaining_ms - 2)
        self.assertNotEqual(old_owner, self._lock_owner())
        self.assertEqual(expected, self._query(0, self.KEY)["locations"])
        # Check live replication after the old primary rejoins. Its recovery checkpoint can miss earlier writes.
        self._wait_readable_standby(1)
        fresh = self._write(0, self.KEY + 1)
        self._wait(lambda: self._query(1, self.KEY + 1).get("locations") == fresh)

    def test_paused_primary_keeps_lease_when_another_process_uses_its_guard_file(self):
        self._start(1)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        token_file = self._lease_file(1)
        self.assertTrue(token_file.read_bytes())
        old_owner = self._lock_owner()
        self.assertTrue(old_owner)
        primary = self.processes[1]

        def stopped():
            pid, status = os.waitpid(primary.pid, os.WUNTRACED | os.WNOHANG)
            if not pid:
                return False
            self.assertTrue(os.WIFSTOPPED(status), status)
            return True

        primary.send_signal(signal.SIGSTOP)
        try:
            self._wait(stopped)
            self._start(0, {"kvcm.meta_replication.restart_lease_file": token_file})
            self._wait(lambda: self._status(self._post(0, "checkHealth")) == "OK")
            self.assertEqual(old_owner, self._lock_owner())
            self.assertGreater(self.redis.command("PTTL", self._lock_key()), 0)
        finally:
            if primary.poll() is None:
                primary.send_signal(signal.SIGCONT)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._post(0, "listStorage")))

    def test_stale_restart_record_cannot_release_the_new_primary_lease(self):
        self._boot_pair()
        self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        token_file = self._lease_file(1)
        stale_record = token_file.read_bytes()
        self.assertTrue(stale_record)
        old_owner = self._lock_owner()

        result = self._post(1, "leaderDemote")
        self.assertEqual("OK", self._status(result), result)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        new_owner = self._lock_owner()
        self.assertTrue(new_owner)
        self.assertNotEqual(old_owner, new_owner)
        self._stop(1, require_clean=True)

        # Keep the original inode and restore an opaque record from A's previous term.
        token_file.write_bytes(stale_record)
        self._start(1)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "SERVER_NOT_LEADER")
        self.assertEqual(new_owner, self._lock_owner())
        self._write(0, self.KEY + 1)


class MultiStandbyRestartLeaseTest(MultiStandbyReplicationTestBase):
    node_count = 4
    lease_ms = 3000

    def test_restart_at_previous_ready_endpoint_recovers_from_new_primary(self):
        record = self.root / "primary.lease"
        settings = {"kvcm.meta_replication.restart_lease_file": record,
                    "kvcm.meta_recovery.retry_interval_ms": 100}
        self._start_member(0, settings)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        for node in range(1, self.node_count):
            self._start_member(node)
            self._wait_readable_standby(node)
        expected = self._write_replicated(0, self.KEY)

        primary = self.processes.pop(0)
        primary.kill()
        primary.wait(timeout=5)
        record.unlink()
        self._start_member(0, settings)
        leader = self._wait_leader()
        self.assertNotEqual(0, leader)
        self._verify_group(leader, self.KEY, expected)


if __name__ == "__main__":
    ServerReplicationTestBase.master_binary = os.path.abspath(sys.argv.pop(1))
    unittest.main()
