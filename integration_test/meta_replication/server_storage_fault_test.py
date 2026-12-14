"""Process-local storage limits and interrupted KVS-Meta recovery."""

import contextlib
import functools
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import unittest
from unittest import mock

from integration_test.meta_replication.server_recovery_fault_test import ServerRecoveryFaultTestBase


class ServerStorageFaultTest(ServerRecoveryFaultTestBase):
    def _start(self, node, extra_settings=None):
        # Preserve Python's ignored SIGXFSZ so the child sees EFBIG on write
        # instead of being killed by a file limit.
        launch = functools.partial(subprocess.Popen, restore_signals=False)
        with mock.patch.object(subprocess, "Popen", launch):
            super()._start(node, extra_settings)

    @contextlib.contextmanager
    def _limit_file_size(self, node, limit):
        if not hasattr(resource, "prlimit"):
            self.skipTest("requires Linux per-process resource limits")
        self.assertEqual(signal.SIG_IGN, signal.getsignal(signal.SIGXFSZ))
        process = self.processes[node]
        old = resource.prlimit(process.pid, resource.RLIMIT_FSIZE)
        resource.prlimit(process.pid, resource.RLIMIT_FSIZE, (limit, old[1]))
        try:
            yield
        finally:
            if process.poll() is None:
                resource.prlimit(process.pid, resource.RLIMIT_FSIZE, old)

    def _expect_takeover(self, node, key, expected):
        self._kill(1)
        self._wait(lambda: self._status(self._post(node, "listStorage")) == "OK")
        self._expect_locations(node, key, expected)
        self._write(node, key + 1)

    def _fail_wal(self, node):
        self._boot_pair()
        self._write(1, self.KEY)
        self._wait(self._progress)
        directory = self.root / ("source" if node == 1 else "replica-0")
        wal = self._wait(lambda: next((p for p in directory.glob("instance-*/*.log") if p.stat().st_size), None))
        limit = wal.stat().st_size + 1
        with self._limit_file_size(node, limit):
            self._write(1, self.KEY + 1)
            self._wait(lambda: wal.stat().st_size == limit)
            latest = self._write(1, self.KEY + 2)
            self._wait(lambda: self._caught_up(minimum=6))
            self.assertEqual(limit, wal.stat().st_size)
            if node == 0:
                self._wait(lambda: self._replication_values().get("backup_failed_batches", 0) > 0)
                values = self._replication_values()
                self.assertEqual(4, values["backup_quality"], values)
                self.assertLess(values["replica_durable_records"], values["replica_memory_records"], values)
            else:
                self._wait(lambda: self._progress() >= 6)
        self._expect_takeover(0, self.KEY + 2, latest)

    def test_primary_wal_failure_keeps_memory_and_hot_replication(self):
        self._fail_wal(1)

    def test_standby_wal_failure_keeps_memory_eligible_for_takeover(self):
        self._fail_wal(0)

    def _prepare_replacement(self):
        self._boot_pair()
        self._seed_download_fixture(count=128)
        self._kill(0)

    def _assert_failed_download(self, partial):
        self._wait(lambda: self._node_values(2).get("recovery_state") == 3)
        values = self._node_values(2)
        self.assertEqual(0, values["campaign_eligible"], values)
        self.assertEqual(0, values["serving_epoch"], values)
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(2, self.KEY)))
        self._wait(lambda: not partial.exists())
        self._write(1, self.KEY + 500)

    def _verify_recovered_peer(self):
        self._wait(lambda: self._recovery_complete(2) and self._caught_up(minimum=0))
        before = self._replication_values()["published_records"]
        latest = self._write(1, self.KEY + 600)
        self._wait(lambda: self._caught_up(minimum=before + 2))
        self._expect_takeover(2, self.KEY + 600, latest)

    def test_download_timeout_keeps_source_available_until_retry(self):
        self._prepare_replacement()
        self._start(2, {"kvcm.meta_recovery.chunk_bytes": 4096, "kvcm.meta_recovery.bytes_per_second": 16384,
                        "kvcm.meta_recovery.timeout_ms": 3000, "kvcm.meta_recovery.retry_interval_ms": 5000})
        path = Path(self._wait(lambda: self._partial_checkpoint(1, 2))[0])
        self._assert_failed_download(path)
        self._stop(2, require_clean=True)
        self._start(2)
        self._verify_recovered_peer()

    def test_recovery_inbox_overflow_refuses_partial_state_until_retry(self):
        self._prepare_replacement()
        self._start(2, {"kvcm.meta_recovery.chunk_bytes": 4096, "kvcm.meta_recovery.bytes_per_second": 65536,
                        "kvcm.meta_recovery.inbox_bytes": 1, "kvcm.meta_recovery.retry_interval_ms": 3000})
        path = Path(self._wait(lambda: self._partial_checkpoint(1, 2))[0])
        self._write(1, self.KEY + 499)
        self._assert_failed_download(path)
        self._stop(2, require_clean=True)
        self._start(2)
        self._verify_recovered_peer()

    def test_live_writes_during_checkpoint_download_are_replayed_before_takeover(self):
        self._prepare_replacement()
        self._start(2, {"kvcm.meta_recovery.chunk_bytes": 4096, "kvcm.meta_recovery.bytes_per_second": 65536})
        self._wait(lambda: self._partial_checkpoint(1, 2))
        during = self._write(1, self.KEY + 499)
        self.assertEqual(1, self._node_values(2)["recovery_state"])
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(2, self.KEY + 499)))
        self._verify_recovered_peer()
        self._expect_locations(2, self.KEY + 499, during)

    def test_unavailable_export_path_does_not_interrupt_serving_primary(self):
        self._prepare_replacement()
        export, = (self.root / "tmp-1").glob("metadata-bootstrap-*")
        export.rmdir()
        export.write_text("unavailable")
        try:
            self._start(2, {"kvcm.meta_recovery.timeout_ms": 2000, "kvcm.meta_recovery.retry_interval_ms": 4000})
            self._wait(lambda: self._node_values(2).get("recovery_state") == 3)
            self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(2, self.KEY)))
            self.assertEqual(0, self._node_values(2)["campaign_eligible"])
            self._write(1, self.KEY + 500)
        finally:
            export.unlink()
            export.mkdir()
        self._verify_recovered_peer()

    def test_receiver_write_limit_discards_partial_download_then_recovers(self):
        self._prepare_replacement()
        self._start(2, {"kvcm.meta_recovery.chunk_bytes": 4096, "kvcm.meta_recovery.bytes_per_second": 65536,
                        "kvcm.meta_recovery.retry_interval_ms": 10000})
        path = Path(self._pause_download(1, 2)[0])
        with self._limit_file_size(2, path.stat().st_size):
            self.processes[2].send_signal(signal.SIGCONT)
            self._assert_failed_download(path)
        self._verify_recovered_peer()

    def test_corrupted_download_is_discarded_before_retry(self):
        self._prepare_replacement()
        # Retry time is measured from the start of the transfer. Leave time to observe rejection.
        self._start(2, {"kvcm.meta_recovery.chunk_bytes": 4096, "kvcm.meta_recovery.bytes_per_second": 65536,
                        "kvcm.meta_recovery.retry_interval_ms": 10000})
        path = Path(self._pause_download(1, 2)[0])
        with path.open("r+b") as partial:
            first = partial.read(1)
            partial.seek(0)
            partial.write(bytes([first[0] ^ 1]))
        self.processes[2].send_signal(signal.SIGCONT)
        self._assert_failed_download(path)
        self._verify_recovered_peer()

    def test_repeated_receiver_crashes_during_download_do_not_block_source(self):
        self._prepare_replacement()
        temporary = self.root / "tmp-2"

        def downloads():
            return set(temporary.glob("metadata-bootstrap-*/receive-*"))

        for offset in range(3):
            previous = downloads()
            self._start(2, {"kvcm.meta_recovery.chunk_bytes": 4096, "kvcm.meta_recovery.bytes_per_second": 16384})
            self._wait(lambda: self._node_values(2).get("recovery_state") == 1 and
                       any(p.is_file() and p.stat().st_size >= 4096
                           for folder in downloads() - previous for p in folder.rglob("*")))
            self._wait(lambda: not (previous & downloads()))
            self.assertEqual(0, self._node_values(2)["campaign_eligible"])
            self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(2, self.KEY)))
            self._kill(2)
            self.assertEqual(1, len(downloads()))
            self._write(1, self.KEY + 500 + offset)
        self._start(2)
        self._verify_recovered_peer()
        self._wait(lambda: not downloads())


if __name__ == "__main__":
    ServerStorageFaultTest.master_binary = os.path.abspath(sys.argv.pop(1))
    unittest.main()
