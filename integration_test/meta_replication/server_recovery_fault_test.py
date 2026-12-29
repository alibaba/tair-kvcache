"""Recovery fault cases using real processes and bounded, observable fixtures."""

import base64
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import unittest
from unittest import mock

from integration_test.meta_replication import server_failover_test as failover
from integration_test.meta_replication import server_recovery_test as recovery
from integration_test.meta_replication import server_replication_test as replication


class ServerRecoveryFaultTestBase(replication.ServerReplicationTestBase):
    node_count = 3
    lease_ms = 2000
    loop_interval_ms = 50
    _query = failover.ServerFailoverTest._query
    _write = failover.ServerFailoverTest._write
    _boot_pair = failover.ServerFailoverTest._boot_pair
    _caught_up = recovery.ServerRecoveryTest._caught_up
    _recovery_complete = recovery.ServerRecoveryTest._recovery_complete
    _kill = recovery.ServerRecoveryTest._kill
    _expect_locations = recovery.ServerRecoveryTest._expect_locations

    @staticmethod
    def _rocks_uri(path):
        # The download fixture needs predictable space per shard, independent
        # of production defaults and the small inherited fixture capacity.
        return (f"rocksdb://{path}?persistent_type=rocksdb&cache_type=local&capacity=64"
                "&num_shard_bits=2&num_item_mutex_shard_bits=2&async_queue_count=4&rocksdb_async=true")

    def setUp(self):
        super().setUp()
        self.replication_peer_indices = {0: 1, 1: 0, 2: 0}

    def _start(self, node, extra_settings=None):
        temporary = self.root / f"tmp-{node}"
        temporary.mkdir(exist_ok=True)
        # C++ temp_directory_path honors TMPDIR. Isolate the receiver's
        # staging files so the download fault is gated on actual byte progress.
        with mock.patch.dict(os.environ, {"TMPDIR": str(temporary)}):
            super()._start(node, extra_settings)

    def _kill_together(self, *nodes):
        processes = [self.processes.pop(node) for node in nodes]
        for process in processes:
            self.assertIsNone(process.poll())
            process.send_signal(signal.SIGKILL)
        for process in processes:
            process.wait(timeout=5)

    def _remove_backups(self, *names):
        for name in names:
            path = self.root / name
            shutil.rmtree(path, ignore_errors=True)
            self.assertFalse(path.exists(), f"backup was not removed: {path}")

    def _seed_download_fixture(self, count=256, *, leader=1, peer_slots=(None,)):
        for begin in range(0, count, 32):
            keys = [self.KEY + i for i in range(begin, min(begin + 32, count))]
            # Keep a checkpoint file larger than a chunk without allocating
            # large cache payloads. An unflushed checkpoint can contain WALs.
            metadata = [base64.b64encode(os.urandom(256)).decode() for _ in keys]
            start = self._post(leader, "startWriteCache", {
                "instance_id": self.INSTANCE, "block_keys": keys,
                "write_timeout_seconds": 30, "cache_key_metas": metadata
            }, meta=True)
            self.assertEqual("OK", self._status(start), start)
            finish = self._post(leader, "finishWriteCache", {
                "instance_id": self.INSTANCE, "write_session_id": start["write_session_id"],
                "success_blocks": {"bool_masks": {"values": [True] * len(keys)}}
            }, meta=True)
            self.assertEqual("OK", self._status(finish), finish)
        for slot in peer_slots:
            self._wait(lambda: self._progress(leader, peer_slot=slot) >= 2 * count)

    def _partial_checkpoint(self, source, receiver):
        if self._node_values(receiver).get("recovery_state") != 1:
            return None
        exported = {}
        for directory in (self.root / f"tmp-{source}").glob("metadata-bootstrap-*/export-*"):
            for path in directory.rglob("*"):
                if path.is_file():
                    exported[path.name] = max(exported.get(path.name, 0), path.stat().st_size)
        for directory in (self.root / f"tmp-{receiver}").glob("metadata-bootstrap-*/receive-*"):
            for path in directory.rglob("*"):
                if not path.is_file():
                    continue
                size = path.stat().st_size
                total = exported.get(path.name, 0)
                if 0 < size < total:
                    return str(path), size, total
        return None

    def _pause_process(self, node):
        process = self.processes[node]
        process.send_signal(signal.SIGSTOP)
        self.addCleanup(lambda: process.send_signal(signal.SIGCONT) if process.poll() is None else None)

        def stopped():
            pid, status = os.waitpid(process.pid, os.WUNTRACED | os.WNOHANG)
            if pid == 0:
                return False
            self.assertTrue(os.WIFSTOPPED(status), f"receiver exited before download fault: {status}")
            return True

        self._wait(stopped)

    def _pause_download(self, source, receiver):
        partial = self._wait(lambda: self._partial_checkpoint(source, receiver))
        self._pause_process(receiver)
        size = Path(partial[0]).stat().st_size
        self.assertGreater(size, 0)
        self.assertLess(size, partial[2], partial)
        return partial


class ConsecutiveFailoverTest(ServerRecoveryFaultTestBase, replication.MultiStandbyReplicationTestBase):
    def test_second_primary_dies_before_recovery(self):
        self._exercise_second_failure("before")

    def test_second_primary_dies_during_checkpoint_download(self):
        self._exercise_second_failure("during")

    def test_second_primary_dies_after_registering_the_new_copy(self):
        self._exercise_second_failure("after")

    def _start_member(self, node, extra_settings=None):
        if node == 2:
            extra_settings = {"kvcm.meta_recovery.chunk_bytes": 4096,
                              "kvcm.meta_recovery.bytes_per_second": 32 * 1024, **(extra_settings or {})}
        super()._start_member(node, extra_settings)

    def _exercise_second_failure(self, phase):
        self._boot_group()
        if phase == "during":
            self._seed_download_fixture(count=96, leader=0, peer_slots=(1, 2))
        key = self.KEY + 1000
        expected = self._write_replicated(0, key)
        ready_key, = self.redis.keys("kvcm_epoch:*:kvcm_replication-it_lock:*.ready")
        initial = self.redis.hgetall(ready_key)
        self.assertTrue(initial["slot:2"])

        # Hold C until B has published a new Ready, so C cannot win the first election.
        standby = self.processes[2]
        self._pause_process(2)
        self._kill(0)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        second = self.redis.hgetall(ready_key)
        self.assertEqual("1", second["primary_slot"])
        self.assertGreater(int(second["epoch"]), int(initial["epoch"]))
        self._expect_locations(1, key, expected)
        if phase == "during":
            standby.send_signal(signal.SIGCONT)
            self._pause_download(1, 2)
        elif phase == "after":
            standby.send_signal(signal.SIGCONT)
            self._wait(lambda: self.redis.hgetall(ready_key).get("slot:2"))
            self._wait_readable_standby(2)
            key += 1
            expected = self._write_replicated(1, key)
        self.assertEqual(phase == "after", bool(self.redis.hgetall(ready_key).get("slot:2")))
        self._kill(1)
        if phase != "after":
            standby.send_signal(signal.SIGCONT)

        self._wait(lambda: self._status(self._post(2, "listStorage")) == "OK")
        third = self.redis.hgetall(ready_key)
        self.assertEqual("2", third["primary_slot"])
        self.assertGreater(int(third["epoch"]), int(second["epoch"]))
        self.assertIs(standby, self.processes[2])
        self._expect_locations(2, key, expected)
        self._write(2, key + 1)


class FreshClusterTest(ServerRecoveryFaultTestBase):
    bootstrap_from_startup = True

    def test_empty_registry_bootstraps_one_primary_and_hot_standby(self):
        self.assertFalse(self.redis.keys("kvcache_registry:*"))
        for node in (0, 1):
            self._start(node, {"kvcm.meta_recovery.enabled": "false"})

        def primary():
            statuses = [self._status(self._post(node, "listStorage")) for node in (0, 1)]
            return statuses if sorted(statuses) == ["OK", "SERVER_NOT_LEADER"] else None

        source = self._wait(primary).index("OK")
        standby = 1 - source
        self.assertEqual({self.INSTANCE: self.INSTANCE}, self.redis.hgetall("kvcache_registry:replication-it:instance"))
        # Without automatic recovery an empty peer can join only before the first change.
        self._wait(lambda: self._caught_up(source, minimum=0))
        locations = self._write(source, self.KEY)
        self._wait(lambda: self._caught_up(source))
        self._wait(lambda: self._node_values(standby).get("campaign_eligible") == 1)
        self._kill(source)
        self._wait(lambda: self._status(self._post(standby, "listStorage")) == "OK")
        self._expect_locations(standby, self.KEY, locations)

    def test_late_standby_recovers_writes_made_before_joining(self):
        self._start(1)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        original = self._write(1, self.KEY)
        self._wait(lambda: self._replication_values().get("published_records", 0) >= 2)
        self._start(0)
        self._wait(lambda: self._recovery_complete(0) and self._caught_up())
        fresh = self._write(1, self.KEY + 1)
        self._wait(lambda: self._caught_up(minimum=4))
        self._kill(1)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY, original)
        self._expect_locations(0, self.KEY + 1, fresh)

    def test_invalid_seed_or_nonempty_directory_does_not_claim_baseline(self):
        invalid = json.loads(self.startup.read_text())
        invalid["bootstrap_instance"]["instance_group_name"] = "another-group"
        bad_config = self.root / "invalid.json"
        bad_config.write_text(json.dumps(invalid))
        self._start(0, {"kvcm.startup_config": bad_config})
        self._assert_unavailable(0)
        self._stop(0)
        directory = self.root / "source"
        directory.mkdir()
        (directory / "old-history").touch()
        self._start(1)
        self._assert_unavailable(1)
        self.assertFalse(self.redis.keys("kvcache_registry:*"))
        self.assertFalse(self.redis.keys("kvcm_epoch:*:kvcm_replication-it_lock:*.bootstrap*"))


class ServerRecoveryFaultTest(ServerRecoveryFaultTestBase):
    def test_corrupt_standby_rocks_manifest_is_replaced_after_sigkill(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self._kill(0)
        current, = (self.root / "replica-0").glob("*/CURRENT")
        current.write_text("MANIFEST-999999\n")
        self.assertFalse((current.parent / "MANIFEST-999999").exists())
        self._write(1, self.KEY + 1)
        self._start(0)
        self._wait(lambda: self._recovery_complete(0) and self._caught_up(minimum=4))
        self.assertTrue((current.parent / current.read_text().strip()).is_file())
        fresh = self._write(1, self.KEY + 2)
        self._wait(lambda: self._caught_up(minimum=6))
        self._kill(1)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY, original)
        self._expect_locations(0, self.KEY + 2, fresh)

    def test_two_distinct_stale_disk_histories_cannot_replace_latest_activation(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self._kill(1)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._start(2)
        self._wait(lambda: self._recovery_complete(2) and self._caught_up(0, minimum=0))
        self._write(0, self.KEY + 1)
        self._wait(lambda: self._caught_up(0))
        self._kill(0)
        self._wait(lambda: self._status(self._post(2, "listStorage")) == "OK")
        self._expect_locations(2, self.KEY, original)
        self._write(2, self.KEY + 2)
        self._stop(2, require_clean=True)

        # A and B have distinct, previously activated histories. Only C has the latest one.
        for name in ("source", "replica-0", "replica-2"):
            self.assertTrue(list((self.root / name).glob("*/CURRENT")))
        self._start(0)
        self._start(1)
        self._assert_unavailable(0, 1)
        self._stop(1, require_clean=True)
        self._start(2)
        self._wait(lambda: self._status(self._post(2, "listStorage")) == "OK")
        self._expect_locations(2, self.KEY, original)
        self._wait(lambda: self._recovery_complete(0) and self._caught_up(2, minimum=0))
        fresh = self._write(2, self.KEY + 3)
        self._wait(lambda: self._caught_up(2))
        self._kill(2)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY + 3, fresh)

    def test_preseeded_registry_is_not_overwritten_by_stale_startup_config(self):
        key = "kvcache_registry:replication-it:storage"
        registered = self.redis.hgetall(key)
        self.assertIn("files", registered)
        stale = json.loads(self.startup.read_text())
        stale["storage_config"]["storage_spec"]["root_path"] = str(self.root / "stale") + "/"
        self.startup.write_text(json.dumps(stale))
        self._boot_pair()
        self.assertEqual(registered, self.redis.hgetall(key))
        self._write(1, self.KEY)
        self._wait(self._caught_up)

    def test_double_sigkill_preserves_both_disks_and_elects_one_primary(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        first_epoch = self._wait(lambda: self._node_values(1).get("serving_epoch", 0))
        self._kill_together(0, 1)
        for name in ("source", "replica-0"):
            self.assertTrue(list((self.root / name).glob("*/CURRENT")))
        self._start(0)
        self._start(1)

        def elected():
            statuses = [self._status(self._post(node, "listStorage")) for node in (0, 1)]
            self.assertLessEqual(statuses.count("OK"), 1, statuses)
            return sorted(statuses) == ["OK", "SERVER_NOT_LEADER"]

        self._wait(elected)
        source = next(n for n in (0, 1) if self._status(self._post(n, "listStorage")) == "OK")
        standby = 1 - source
        self._wait(lambda: self._node_values(source).get("serving_epoch", 0) > first_epoch)
        self._expect_locations(source, self.KEY, original)
        self._wait(lambda: self._recovery_complete(standby) and self._caught_up(source, minimum=0))
        fresh = self._write(source, self.KEY + 1)
        self._wait(lambda: self._caught_up(source))
        self._kill(source)
        self._wait(lambda: self._status(self._post(standby, "listStorage")) == "OK")
        self._expect_locations(standby, self.KEY + 1, fresh)

    def test_new_primary_dies_before_rejoin_old_history_cannot_serve(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self._kill(1)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY, original)
        self._write(0, self.KEY + 1)
        self._kill(0)

        # Only the old primary can see its disk. It must not claim the new term.
        self._start(1)
        self._assert_unavailable(1)
        self._start(0)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY, original)
        self._wait(lambda: self._recovery_complete(1) and self._caught_up(0, minimum=0))
        fresh = self._write(0, self.KEY + 2)
        self._wait(lambda: self._caught_up(0))
        self._kill(0)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._expect_locations(1, self.KEY + 2, fresh)

    def test_missing_one_registered_instance_blocks_cold_recovery(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self._kill_together(0, 1)
        catalog = "kvcache_registry:replication-it:"
        extra = self.INSTANCE + "-missing"
        record = json.loads(self.redis.hgetall(catalog + self.INSTANCE)[self.INSTANCE])
        record["instance_id"] = extra
        self.redis.command("HSET", catalog + extra, extra, json.dumps(record))
        self.redis.command("HSET", catalog + "instance", extra, extra)
        self._start(0)
        self._start(1)
        self._assert_unavailable(0, 1)
        self._stop(0, require_clean=True)
        self._stop(1, require_clean=True)
        self.redis.command("HDEL", catalog + "instance", extra)
        self.redis.command("DEL", catalog + extra)
        self._start(0)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY, original)

    def test_double_sigkill_recovers_with_only_one_identifiable_backup(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        # This fences one known sample for the test, not all acknowledged
        # requests or a general recoverable persistent prefix.
        self._wait(self._progress)
        self._kill_together(0, 1)
        self._remove_backups("source", "replica-1")

        self._start(0)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY, original)
        self._wait(lambda: self._node_values(0).get("serving_epoch", 0) > 0)
        self._write(0, self.KEY + 1)
        self._start(1)
        self._wait(lambda: self._recovery_complete(1) and self._caught_up(0, minimum=0))
        fresh = self._write(0, self.KEY + 2)
        self._wait(lambda: self._caught_up(0, minimum=4))
        self._kill(0)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._expect_locations(1, self.KEY + 2, fresh)

    def test_losing_all_backups_requires_an_isolated_empty_rebootstrap(self):
        self._boot_pair()
        self._write(1, self.KEY)
        self._wait(self._progress)
        self._kill_together(0, 1)
        self._remove_backups("source", "replica-0", "replica-1")
        # Redis remains alive with the previous activation/bootstrap identity.
        # Fresh directories alone must not authorize another empty baseline.
        self._start(0)
        self._start(1)
        self._assert_unavailable(0, 1)
        for node in (0, 1):
            self._wait(lambda: self._node_values(node).get("recovery_failures_total", 0) > 0)
            self.assertEqual(1, self._node_values(node)["recovery_last_failure"])

        old_bootstrap = {
            key: self.redis.hgetall(key)
            for key in self.redis.keys("kvcm_epoch:*:kvcm_replication-it_lock:*.bootstrap/*")
        }
        self.assertTrue(old_bootstrap)
        self._stop(0, require_clean=True)
        self._stop(1, require_clean=True)

        # Deliberately replace the empty cache deployment after retiring both
        # old members. Its Redis keys and files belong to a new namespace.
        cluster_name = "replication-it-reset"
        reset_root = self.root / "reset"
        reset_root.mkdir()
        self.uri = self.redis.uri + f"?cluster_name={cluster_name}&timeout_ms=500"
        self.replica_uris[:2] = [self._rocks_uri(reset_root / f"replica-{i}") for i in (0, 1)]
        self._seed_registry(cluster_name, reset_root)
        settings = {"kvcm.meta_replication.baseline_id": "reset-v1"}

        self._start(1, settings)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        missing = self._query(1, self.KEY)
        self.assertEqual("OK", self._status(missing), missing)
        self.assertFalse(missing.get("locations"), missing)
        self._start(0, settings)
        self._wait(lambda: self._replication_values(1).get("state") == 2)
        fresh = self._write(1, self.KEY + 1)
        self._wait(self._caught_up)
        self._kill(1)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._expect_locations(0, self.KEY + 1, fresh)
        self.assertEqual(old_bootstrap, {key: self.redis.hgetall(key) for key in old_bootstrap})

    def test_instance_registration_invalidates_source_without_stopping_primary(self):
        self._start(1, {"kvcm.meta_replication.handoff_timeout_ms": 500})
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._start(0, {"kvcm.meta_recovery.enabled": "false"})
        self._wait(lambda: self._replication_values(1).get("state") == 2)
        self._write(1, self.KEY)
        self._wait(self._caught_up)
        self._wait(lambda: self._node_values(0).get("campaign_eligible") == 1)

        registered = self._post(1, "registerInstance", {
            "instance_group": self.GROUP, "instance_id": self.INSTANCE + "-added", "block_size": 128,
            "location_spec_infos": [{"name": "tp0", "size": 1024}],
            "model_deployment": {
                "model_name": "test-model", "dtype": "FP8", "tp_size": 1, "pp_size": 1, "dp_size": 1,
            },
        })
        self.assertEqual("OK", self._status(registered), registered)
        self._wait(lambda: self._replication_values(1).get("state") == 3)
        self._wait(lambda: self._node_values(0).get("campaign_eligible") == 0)

        handoff = self._post(1, "leaderDemote")
        self.assertEqual("SERVICE_NOT_READY", self._status(handoff), handoff)
        self._write(1, self.KEY + 1)
        self._kill(1)
        deadline = time.monotonic() + self.lease_ms / 1000 + 0.5
        while time.monotonic() < deadline:
            self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(0, self.KEY)))
            self.assertEqual(0, self._node_values(0).get("serving_epoch"))
            time.sleep(0.1)

    def test_replacement_killed_during_download_restarts_without_installing_partial_checkpoint(self):
        self._boot_pair()
        self._seed_download_fixture()
        self._kill(0)
        self._start(2, {"kvcm.meta_recovery.chunk_bytes": 4096,
                        "kvcm.meta_recovery.bytes_per_second": 16 * 1024})
        self._wait(lambda: self._status(self._query(2, self.KEY)) == "SERVER_NOT_LEADER")
        self._pause_download(1, 2)
        # Source service remains live while C is doing file I/O.
        self._write(1, self.KEY + 1000)
        self._kill(2)
        self.assertEqual("OK", self._status(self._post(1, "listStorage")))

        self._start(2, {"kvcm.meta_recovery.bytes_per_second": 1024 * 1024})
        self._wait(lambda: self._recovery_complete(2) and self._caught_up(1, minimum=0))
        self._wait_readable_standby(2)
        # Assert a known live update after recovery, rather than claiming the
        # best-effort checkpoint contains every earlier acknowledged write.
        fresh = self._write(1, self.KEY + 1001)
        self._wait(lambda: self._caught_up(1, minimum=2 * 256 + 4))
        self._expect_locations(2, self.KEY + 1001, fresh)
        self._kill(1)
        self._wait(lambda: self._status(self._post(2, "listStorage")) == "OK")
        self._expect_locations(2, self.KEY + 1001, fresh)
        self._write(2, self.KEY + 1002)

    def test_source_loss_during_download_retries_new_history_before_takeover(self):
        self._boot_pair()
        self._seed_download_fixture()
        old_epoch = self._wait(lambda: self._node_values(1).get("serving_epoch", 0))
        self._kill(0)
        self._start(2, {"kvcm.meta_recovery.chunk_bytes": 4096,
                        "kvcm.meta_recovery.bytes_per_second": 64 * 1024})
        replacement = self.processes[2]
        self.addCleanup(lambda: replacement.send_signal(signal.SIGCONT) if replacement.poll() is None else None)
        partial = self._pause_download(1, 2)
        self.assertLess(partial[1], partial[2], partial)
        self._kill(1)
        # Processes share a test host. Hide A's volume so C cannot recover
        # from that valid disk instead of rejecting its incomplete download.
        (self.root / "source").rename(self.root / "source-offline")
        replacement.send_signal(signal.SIGCONT)

        def failed_without_admission():
            response = self._query(2, self.KEY)
            self.assertEqual("SERVER_NOT_LEADER", self._status(response), response)
            values = self._node_values(2)
            self.assertEqual(0, values.get("campaign_eligible"), values)
            self.assertEqual(0, values.get("serving_epoch"), values)
            return values.get("recovery_state") == 3

        self._wait(failed_without_admission)
        deadline = time.monotonic() + self.lease_ms / 1000 + 0.5
        while time.monotonic() < deadline:
            failed_without_admission()
            time.sleep(0.1)

        # B's known sample reached its backup before it exited. This new
        # activation changes history without restarting the recovering C.
        self.replication_peer_indices[0] = 2
        self._start(0)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._wait(lambda: self._node_values(0).get("serving_epoch", 0) > old_epoch)
        self._wait(lambda: self._recovery_complete(2) and self._caught_up(0, minimum=0))
        self.assertIs(self.processes[2], replacement)
        self._wait_readable_standby(2)
        fresh = self._write(0, self.KEY + 1001)
        self._wait(lambda: self._caught_up(0, minimum=2))
        self._expect_locations(2, self.KEY + 1001, fresh)
        self._kill(0)
        self._wait(lambda: self._status(self._post(2, "listStorage")) == "OK")
        self._expect_locations(2, self.KEY + 1001, fresh)
        self._write(2, self.KEY + 1002)


if __name__ == "__main__":
    replication.ServerReplicationTestBase.master_binary, replication.ServerReplicationTestBase.probe_binary = [
        os.path.abspath(sys.argv.pop(1)) for _ in range(2)]
    unittest.main()
