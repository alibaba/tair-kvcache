"""Process-local storage limits and interrupted KVS-Meta recovery."""

import contextlib
import functools
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import time
import unittest
import urllib.request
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

    def _storage_metrics(self, node, area=None):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.ports[node][2]}/metrics", timeout=3) as response:
            lines = response.read().decode().splitlines()
        prefix = "kvcm_meta_replication_disk_" if area else "kvcm_meta_rocksdb_"
        values = {}
        for line in lines:
            if not line.startswith(prefix) or 'replication_group="column-0"' not in line:
                continue
            if area and f'area="{area}"' not in line:
                continue
            if (not area or area == "database") and f'instance_id="{self.INSTANCE}"' not in line:
                continue
            match = re.fullmatch(r"(\w+)\{[^}]*\}\s+(\S+)", line[len(prefix):])
            self.assertIsNotNone(match, line)
            values[match[1]] = float(match[2])
        return values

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
            self._wait(lambda: self._storage_metrics(node).get("persistent_failure") == 1)
            self.assertEqual(0, self._storage_metrics(1 - node)["persistent_failure"])
            if node == 0:
                self._wait(lambda: self._replication_values().get("backup_failed_batches", 0) > 0)
                values = self._replication_values()
                self.assertEqual(4, values["backup_quality"], values)
                self.assertLess(values["replica_durable_records"], values["replica_memory_records"], values)
            else:
                self._wait(lambda: self._progress() >= 6)
        self._wait_readable_standby(0)
        self._expect_locations(0, self.KEY + 2, latest)
        self._expect_takeover(0, self.KEY + 2, latest)

    def test_both_nodes_report_database_and_volume_metrics_across_takeover(self):
        self._boot_pair()
        expected = self._write(1, self.KEY)
        self._wait(self._progress)
        for node in (0, 1):
            self._wait(lambda: self._storage_metrics(node).get("stats_available") == 1)
            values = self._storage_metrics(node)
            self.assertEqual(0, values["persistent_failure"])
            self.assertGreaterEqual(values["max_background_jobs"], 2)
            for name in ("total_sst_bytes", "live_sst_bytes", "estimate_live_data_bytes", "level0_files",
                         "running_compactions", "compaction_pending", "pending_compaction_bytes", "background_errors",
                         "delayed_write_rate", "write_stopped"):
                self.assertGreaterEqual(values[name], 0)
            for area in ("database", "replica", "recovery"):
                disk = self._storage_metrics(node, area)
                self.assertEqual(1, disk["probe_ok"], disk)
                self.assertGreater(disk["available_bytes"], 0)
                self.assertAlmostEqual(1 - disk["available_bytes"] / disk["total_bytes"], disk["usage_ratio"], places=4)
        self._expect_takeover(0, self.KEY, expected)
        self._wait(lambda: self._node_values(0).get("node_phase") == 3 and
                   self._storage_metrics(0).get("stats_available") == 1)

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

    def test_reserve_refuses_snapshot_before_download_and_allows_retry(self):
        self._prepare_replacement()
        self._start(2, {"kvcm.meta_recovery.min_free_bytes": (1 << 64) - 1})
        self._wait(lambda: self._node_values(2).get("recovery_consecutive_failures", 0) >= 2)
        values = self._node_values(2)
        self.assertEqual(4, values["recovery_last_failure"], values)
        self.assertGreaterEqual(values["recovery_attempts_total"], values["recovery_failures_total"])
        self.assertGreaterEqual(values["recovery_failures_total"], 2)
        self.assertEqual(0, values["recovery_downloaded_bytes"])
        self.assertEqual(0, values["recovery_last_success_timestamp_seconds"])
        self.assertEqual(0, values["campaign_eligible"])
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(2, self.KEY)))
        self._write(1, self.KEY + 500)
        self._stop(2, require_clean=True)
        self._start(2)
        self._verify_recovered_peer()
        values = self._node_values(2)
        self.assertEqual(0, values["recovery_consecutive_failures"])
        self.assertEqual(0, values["recovery_last_failure"])
        self.assertGreater(values["recovery_last_success_timestamp_seconds"], 0)
        self.assertGreater(values["recovery_duration_seconds"], 0)
        self.assertGreater(values["recovery_downloaded_bytes"], 0)
        self.assertEqual(values["recovery_total_bytes"], values["recovery_downloaded_bytes"])

    def test_slow_download_outlives_idle_timeout_without_retry(self):
        self._prepare_replacement()
        self._start(2, {"kvcm.meta_recovery.chunk_bytes": 4096, "kvcm.meta_recovery.bytes_per_second": 16384,
                        "kvcm.meta_recovery.timeout_ms": 2000})
        self._wait(lambda: self._partial_checkpoint(1, 2))
        start = time.monotonic()
        attempt = self._node_values(2)
        self._write(1, self.KEY + 500)
        self._wait(lambda: self._recovery_complete(2))
        self.assertGreater(time.monotonic() - start, 2)
        finished = self._node_values(2)
        self.assertEqual(attempt["recovery_attempts_total"], finished["recovery_attempts_total"], (attempt, finished))
        self.assertEqual(attempt["recovery_failures_total"], finished["recovery_failures_total"])
        self._verify_recovered_peer()

    def test_stalled_download_keeps_source_available_until_retry(self):
        self._prepare_replacement()
        self._start(2, {"kvcm.meta_recovery.chunk_bytes": 4096, "kvcm.meta_recovery.bytes_per_second": 16384,
                        "kvcm.meta_recovery.timeout_ms": 2000, "kvcm.meta_recovery.retry_interval_ms": 10000})
        path = Path(self._pause_download(1, 2)[0])
        self._write(1, self.KEY + 499)
        time.sleep(2.5)
        self.processes[2].send_signal(signal.SIGCONT)
        self._assert_failed_download(path)
        self.assertEqual(8, self._node_values(2)["recovery_last_failure"])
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
        self.assertFalse(self._post(2, "checkHealth")["read_ready"])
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
