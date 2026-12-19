"""Local and replacement-node recovery using actual KVS-Meta processes."""

import os
import shutil
import re
import signal
import urllib.request
import socket
import sys
import unittest

from integration_test.meta_replication import server_failover_test as failover
from integration_test.meta_replication.server_replication_test import ServerReplicationTestBase


class ServerRecoveryTest(ServerReplicationTestBase):
    lease_ms = 2000
    loop_interval_ms = 50
    _query = failover.ServerFailoverTest._query
    _write = failover.ServerFailoverTest._write
    _boot_pair = failover.ServerFailoverTest._boot_pair

    def setUp(self):
        super().setUp()
        extra = []
        for _ in range(3):
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            self.listeners.append(listener)
            extra.append(listener.getsockname()[1])
        self.ports.append(extra)
        self.replica_uris.append(self._rocks_uri(self.root / "replica-2"))
        self.replication_peer_indices = {0: 1, 1: 0, 2: 0}

    def _caught_up(self, source=1, minimum=2):
        values = self._replication_values(source)
        return (values.get("state") == 2 and values.get("published_records", 0) >= minimum
                and values.get("published_records") == values.get("replica_memory_records"))

    def _recovery_complete(self, node):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.ports[node][2]}/metrics", timeout=3) as response:
            text = response.read().decode()
        match = re.search(r"\w*meta_replication_recovery_state\{[^}]*\}\s+(\S+)", text)
        return match is not None and float(match[1]) == 2

    def _kill(self, node):
        process = self.processes.pop(node)
        process.kill()
        process.wait(timeout=5)

    def _expect_locations(self, node, key, expected):
        found = self._query(node, key)
        self.assertEqual("OK", self._status(found), found)
        self.assertEqual(expected, found["locations"])

    def test_restarted_standby_recovers_local_disk_and_can_take_over(self):
        self._check_standby_restart(crash=False)

    def test_sigkilled_standby_recovers_local_disk_and_can_take_over(self):
        self._check_standby_restart(crash=True)

    def test_empty_standby_restarts_before_first_write(self):
        self._boot_pair()
        for _ in range(2):
            self._kill(0)
            shutil.rmtree(self.root / "replica-0")
            self._wait(lambda: self._replication_values().get("state") != 2)
            self._start(0)
            self._wait(lambda: self._recovery_complete(0) and self._caught_up(minimum=0))
        first = self._write(1, self.KEY)
        self._wait(self._caught_up)
        self._kill(1)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY, first)

    def _check_standby_restart(self, *, crash):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        if crash:
            self._kill(0)
        else:
            self._stop(0, require_clean=True)
        offline = self._write(1, self.KEY + 1)
        self._wait(lambda: self._replication_values().get("buffered_records", 0) >= 2)
        self._start(0)
        self._wait(lambda: self._recovery_complete(0) and self._caught_up(minimum=4))
        self._wait_readable_standby(0)
        self._expect_locations(0, self.KEY, original)
        self._expect_locations(0, self.KEY + 1, offline)
        fresh = self._write(1, self.KEY + 2)
        self._wait(lambda: self._caught_up(minimum=6))
        self._kill(1)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY, original)
        self._expect_locations(0, self.KEY + 1, offline)
        self._expect_locations(0, self.KEY + 2, fresh)
        self._write(0, self.KEY + 3)

    def test_old_primary_rejoins_new_history_before_second_failover(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self._kill(1)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._start(1)
        self._wait(lambda: self._recovery_complete(1) and self._caught_up(0, minimum=0))
        self._wait_readable_standby(1)
        self._expect_locations(1, self.KEY, original)
        fresh = self._write(0, self.KEY + 1)
        self._wait(lambda: self._caught_up(0))
        self._kill(0)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._expect_locations(1, self.KEY, original)
        self._expect_locations(1, self.KEY + 1, fresh)

    def test_replacement_machine_registers_new_endpoint_and_becomes_standby(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self._kill(1)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._start(2)
        self._wait(lambda: self._recovery_complete(2) and self._caught_up(0, minimum=0))
        self._wait_readable_standby(2)
        self._expect_locations(2, self.KEY, original)
        fresh = self._write(0, self.KEY + 1)
        self._wait(lambda: self._caught_up(0))
        self._kill(0)
        self._wait(lambda: self._status(self._post(2, "listStorage")) == "OK")
        self._expect_locations(2, self.KEY, original)
        self._expect_locations(2, self.KEY + 1, fresh)

    def test_lost_standby_disk_uses_checkpoint_instead_of_empty_baseline(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self._stop(0, require_clean=True)
        shutil.rmtree(self.root / "replica-0")
        offline = self._write(1, self.KEY + 9)
        self._start(0)
        self._wait(lambda: self._recovery_complete(0) and self._caught_up(minimum=4))
        fresh = self._write(1, self.KEY + 1)
        self._wait(lambda: self._caught_up(minimum=6))
        self._kill(1)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY, original)
        self._expect_locations(0, self.KEY + 9, offline)
        self._expect_locations(0, self.KEY + 1, fresh)

    def test_paused_old_primary_recovers_in_the_same_process_and_can_take_over_again(self):
        self._boot_pair()
        self._write(1, self.KEY)
        self._wait(self._progress)
        old_primary = self.processes[1]
        old_primary.send_signal(signal.SIGSTOP)
        self.addCleanup(lambda: old_primary.send_signal(signal.SIGCONT) if old_primary.poll() is None else None)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        old_primary.send_signal(signal.SIGCONT)
        self._wait(lambda: self._recovery_complete(1) and self._caught_up(0, minimum=0))
        self.assertIs(self.processes[1], old_primary)
        fresh = self._write(0, self.KEY + 1)
        self._wait(lambda: self._caught_up(0))
        self._kill(0)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._expect_locations(1, self.KEY + 1, fresh)

    def test_both_nodes_start_together_and_only_one_serves(self):
        self._boot_pair()
        self._write(1, self.KEY)
        self._wait(self._progress)
        self._stop(0, require_clean=True)
        self._stop(1, require_clean=True)
        self._start(0)
        self._start(1)

        def unique_primary():
            statuses = [self._status(self._post(node, "listStorage")) for node in (0, 1)]
            return statuses.count("OK") == 1 and statuses.count("SERVER_NOT_LEADER") == 1
        self._wait(unique_primary)
        source = next(node for node in (0, 1) if self._status(self._post(node, "listStorage")) == "OK")
        standby = 1 - source
        self._wait(lambda: self._recovery_complete(standby) and self._caught_up(source, minimum=0))
        fresh = self._write(source, self.KEY + 1)
        self._wait(lambda: self._caught_up(source))
        self._kill(source)
        self._wait(lambda: self._status(self._post(standby, "listStorage")) == "OK")
        self._expect_locations(standby, self.KEY + 1, fresh)

    def test_both_processes_restart_from_identifiable_local_backup(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self._stop(0, require_clean=True)
        self._stop(1, require_clean=True)
        self._start(0)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY, original)
        self._write(0, self.KEY + 1)
        self._start(1)
        self._wait(lambda: self._caught_up(0))
        fresh = self._write(0, self.KEY + 2)
        self._wait(lambda: self._caught_up(0, minimum=4))
        self._kill(0)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._expect_locations(1, self.KEY + 2, fresh)


if __name__ == "__main__":
    ServerReplicationTestBase.master_binary, ServerReplicationTestBase.probe_binary = [
        os.path.abspath(sys.argv.pop(1)) for _ in range(2)]
    unittest.main()
