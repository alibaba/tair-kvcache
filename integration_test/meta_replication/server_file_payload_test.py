"""Verify native-client file payloads across a local RocksDB-backed hot takeover."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from urllib.parse import urlsplit

from integration_test.meta_replication import server_failover_test as failover
from integration_test.meta_replication.server_replication_test import ServerReplicationTestBase
from integration_test.meta_replication.tcp_relay import TcpRelay


class ServerFilePayloadTest(ServerReplicationTestBase):
    FILE_BLOCK_BYTES = 1024
    client_probe = None
    lease_ms = 2000
    loop_interval_ms = 50
    _boot_pair = failover.ServerFailoverTest._boot_pair
    _kill_primary = failover.ServerFailoverTest._kill_primary
    _query = failover.ServerFailoverTest._query

    def _run_probe(self, node, phase, key, seed, blocks=1):
        config = self.root / f"file-client-{node}.json"
        config.write_text(json.dumps({
            "instance_group": self.GROUP,
            "instance_id": self.INSTANCE,
            "address": [f"127.0.0.1:{self.ports[node][0]}"],
            "block_size": 128,
            "location_spec_infos": {"tp0": self.FILE_BLOCK_BYTES},
            "meta_channel_config": {"call_timeout": 2000},
            "sdk_config": {},
            "model_deployment": {
                "model_name": "test-model", "dtype": "FP8",
                "tp_size": 1, "dp_size": 1, "pp_size": 1,
            },
        }))
        return subprocess.run(
            [self.client_probe, "--config", str(config), "--phase", phase,
             "--key-base", str(key), "--seed", str(seed), "--blocks", str(blocks),
             "--block-bytes", str(self.FILE_BLOCK_BYTES)],
            cwd=self.root, capture_output=True, text=True, timeout=45,
        )

    def _probe(self, node, phase, key, seed, blocks=1):
        result = self._run_probe(node, phase, key, seed, blocks)
        self.assertEqual(0, result.returncode, f"{phase} on node {node}\n{result.stdout}\n{result.stderr}")
        receipt = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual("PASS", receipt["status"], receipt)
        self.assertEqual(phase, receipt["phase"], receipt)
        self.assertEqual(seed, receipt["seed"], receipt)
        expected = blocks * self.FILE_BLOCK_BYTES if phase in ("read", "write") else 0
        self.assertEqual(expected, receipt["verified_bytes"], receipt)

    def _file_location(self, node, key):
        result = self._query(node, key)
        self.assertEqual("OK", self._status(result), result)
        self.assertEqual(1, len(result.get("locations", [])), result)
        specs = result["locations"][0]["location_specs"]
        self.assertEqual(1, len(specs), specs)
        uri = specs[0]["uri"]
        parsed = urlsplit(uri)
        self.assertEqual("file", parsed.scheme)
        self.assertEqual("files", parsed.hostname)
        path = Path(parsed.path)
        path.relative_to(self.root / "payload")
        return uri, path

    def _published_and_applied_after(self, previous):
        values = self._replication_values()
        published = values.get("published_records", 0)
        return published if published > previous and published == values.get("replica_memory_records") else 0

    def _index_removed(self, node, key):
        result = self._post(node, "getCacheMeta", {
            "instance_id": self.INSTANCE, "block_keys": [key]
        }, meta=True)
        self.assertEqual("OK", self._status(result), result)
        return json.loads(result["metas"][0])["status"] == "CLS_NOT_FOUND"

    def _delete_without_replication(self):
        relay = TcpRelay(("127.0.0.1", self.ports[0][0]))
        self.addCleanup(relay.stop)
        self._start(1, {"kvcm.meta_replication.peer_endpoint": relay.endpoint})
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._start(0)
        self._wait(lambda: self._replication_values().get("state") == 2)
        self._probe(1, "write", self.KEY, seed=17)
        before = self._wait(lambda: self._published_and_applied_after(1))
        location = self._file_location(1, self.KEY)
        relay.disconnect()
        self._probe(1, "remove", self.KEY, seed=17)
        self._wait(lambda: self._index_removed(1, self.KEY))

        def deletion_is_pending():
            values = self._replication_values()
            self.assertEqual(before, values.get("replica_memory_records"), values)
            return values.get("published_records", 0) > before

        self._wait(deletion_is_pending)
        return location

    def _verify_old_bytes_or_miss(self, original):
        if self._index_removed(0, self.KEY):
            self._probe(0, "miss", self.KEY, seed=17)
            return
        self.assertEqual(original, self._file_location(0, self.KEY))
        if original[1].exists():
            self._probe(0, "read", self.KEY, seed=17)
        else:
            failed = self._run_probe(0, "read", self.KEY, seed=17)
            self.assertEqual(1, failed.returncode, failed)
            self.assertIn("LoadKvCaches failed, client error=104", failed.stderr)

    def test_unreplicated_delete_cannot_return_another_keys_payload(self):
        original = self._delete_without_replication()
        self._probe(1, "write", self.KEY + 1, seed=29)
        self.assertNotEqual(original[1], self._file_location(1, self.KEY + 1)[1])
        self._kill_primary()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._verify_old_bytes_or_miss(original)
        self._probe(0, "miss", self.KEY + 1, seed=29)

    def test_unreplicated_delete_cannot_expose_unfinished_same_key_rewrite(self):
        uri, path = self._delete_without_replication()
        start = self._post(1, "startWriteCache", {
            "instance_id": self.INSTANCE, "block_keys": [self.KEY], "write_timeout_seconds": 30
        }, meta=True)
        self.assertEqual("OK", self._status(start), start)
        self.assertTrue(start.get("write_session_id"), start)
        rewrite = start["locations"][0]["location_specs"][0]["uri"]
        target = Path(urlsplit(rewrite).path)
        target.relative_to(self.root / "payload")
        self.assertNotEqual(path, target)
        # Simulate a writer that saved bytes at its allocated path but never called Finish.
        target.write_bytes(b"X" * self.FILE_BLOCK_BYTES)
        self._kill_primary()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._verify_old_bytes_or_miss((uri, path))

    def test_payload_disappears_during_takeover_and_returns_after_storage_recovers(self):
        self._boot_pair()
        self._probe(1, "write", self.KEY, seed=17, blocks=2)
        self._wait(lambda: self._published_and_applied_after(3))
        location = self._file_location(1, self.KEY)
        offline = self.root / "offline"
        location[1].rename(offline)
        self._kill_primary()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self.assertEqual(location, self._file_location(0, self.KEY))
        failed = self._run_probe(0, "read", self.KEY, seed=17)
        self.assertEqual(1, failed.returncode, failed)
        self.assertIn("LoadKvCaches failed, client error=104", failed.stderr)
        self._probe(0, "read", self.KEY + 1, seed=17)
        offline.rename(location[1])
        self._probe(0, "read", self.KEY, seed=17)

    def test_restarted_standby_replays_offline_delete_and_same_key_rewrite(self):
        self._boot_pair()
        rewritten = self.KEY + 1
        self._probe(1, "write", self.KEY, seed=17, blocks=2)
        self._wait(lambda: self._progress() >= 4)
        previous = self._file_location(1, rewritten)
        self._stop(0, require_clean=True)
        for key in (self.KEY, rewritten):
            self._probe(1, "remove", key, seed=17)
            self._wait(lambda: self._index_removed(1, key))
        self._probe(1, "write", rewritten, seed=29)
        current = self._file_location(1, rewritten)
        self.assertNotEqual(previous, current)
        self._wait(lambda: self._replication_values().get("buffered_records", 0) >= 4)
        self._start(0)
        self._wait(lambda: self._published_and_applied_after(7))
        self._kill_primary()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._probe(0, "miss", self.KEY, seed=17)
        self.assertEqual(current, self._file_location(0, rewritten))
        self._probe(0, "read", rewritten, seed=29)

    def test_payloads_and_removal_survive_hot_takeover(self):
        self._boot_pair()
        removed_key = self.KEY + 1
        self._probe(1, "write", self.KEY, seed=17, blocks=2)
        before_removal = self._wait(lambda: self._published_and_applied_after(0))
        retained = self._file_location(1, self.KEY)
        removed = self._file_location(1, removed_key)
        self.assertNotEqual(retained[0], removed[0])
        previous_payload = removed[1].read_bytes()
        self.assertEqual(self.FILE_BLOCK_BYTES, len(previous_payload))

        self._probe(1, "remove", removed_key, seed=17)
        self._wait(lambda: self._index_removed(1, removed_key))
        self._wait(lambda: self._published_and_applied_after(before_removal))

        self._kill_primary()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self.assertEqual(retained, self._file_location(0, self.KEY))
        self._probe(0, "read", self.KEY, seed=17)
        self._probe(0, "miss", removed_key, seed=17)

        self._probe(0, "write", removed_key, seed=29)
        current = self._file_location(0, removed_key)
        self.assertNotEqual(removed[1], current[1])
        self.assertNotEqual(previous_payload, current[1].read_bytes())
        # Simulate an old writer resuming after the new generation was committed.
        removed[1].write_bytes(previous_payload)
        self._probe(0, "read", removed_key, seed=29)
        self._probe(0, "read", self.KEY, seed=17)


if __name__ == "__main__":
    ServerReplicationTestBase.master_binary, ServerFilePayloadTest.client_probe = [
        os.path.abspath(sys.argv.pop(1)) for _ in range(2)]
    unittest.main()
