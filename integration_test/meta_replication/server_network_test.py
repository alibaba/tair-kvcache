"""Isolate coordination, replication push and recovery pull of metadata processes."""

import base64
import json
import os
import re
import shutil
import socket
import sys
import time
import unittest
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from unittest.mock import patch
from urllib.parse import urlsplit

from integration_test.meta_replication import server_failover_test as failover
from integration_test.meta_replication.server_replication_test import ServerReplicationTestBase
from integration_test.meta_replication.tcp_relay import TcpRelay


class ServerNetworkTestBase(ServerReplicationTestBase):
    lease_ms = 2000
    loop_interval_ms = 50
    _boot_pair = failover.ServerFailoverTest._boot_pair
    _query = failover.ServerFailoverTest._query
    _write = failover.ServerFailoverTest._write
    _kill_primary = failover.ServerFailoverTest._kill_primary

    @staticmethod
    def _rocks_uri(path):
        # Production shard counts leave only 1 KiB per shard in the small test cache.
        # A capacity failure can start a checkpoint recovery outside the push relay.
        return (f"rocksdb://{path}?persistent_type=rocksdb&cache_type=local&capacity=64"
                "&num_shard_bits=2&num_item_mutex_shard_bits=2&async_queue_count=4&rocksdb_async=true")

    def setUp(self):
        super().setUp()
        self.relays = []
        self.addCleanup(self._stop_network)
        redis = urlsplit(self.uri)
        self.coordination = [self._relay((redis.hostname, redis.port)) for _ in (0, 1)]
        self.coordination_uris = [redis._replace(netloc=relay.endpoint).geturl() for relay in self.coordination]
        self.replication = [self._relay(("127.0.0.1", self.ports[1 - node][0])) for node in (0, 1)]

    def _relay(self, target):
        relay = TcpRelay(target)
        self.relays.append(relay)
        return relay

    def _stop_network(self):
        with ExitStack() as cleanup:
            for relay in self.relays:
                cleanup.callback(relay.stop)
            try:
                for relay in self.relays:
                    relay.reconnect()
                self._stop_all()
            except BaseException:
                # Preserve the process teardown error if a relay also fails to stop.
                with suppress(Exception):
                    cleanup.close()
                raise

    def _start(self, node, extra_settings=None):
        settings = {
            "kvcm.coordination.uri": self.coordination_uris[node],
            "kvcm.meta_replication.peer_endpoint": self.replication[node].endpoint,
        }
        settings.update(extra_settings or {})
        # The registry stays directly reachable; only this node's coordination
        # connection is isolated. Preserve the original Redis URI query options.
        super()._start(node, settings)

    def _caught_up(self, source=1, minimum=2):
        values = self._replication_values(source)
        return (values.get("state") == 2 and values.get("published_records", 0) >= minimum
                and values.get("published_records") == values.get("replica_memory_records"))

    def _exercise_primary(self, source, standby, first_key):
        last = None
        for key in range(first_key, first_key + 4):
            last = key, self._write(source, key)
            self._assert_write_rejected(standby, key)
        return last

    def _route_recovery_pull(self, source):
        owner = self._post(source, "getManagerClusterInfo")["self_node_id"]
        key = f"kvcm_replication-it_kv:_TAIR_KVCM_NODE_INFO_{owner}"
        advertisement = json.loads(self.redis.command("GET", key))
        relay = self._relay((advertisement["host"], advertisement["meta_rpc_port"]))
        # Recovery discovers this endpoint from Redis. The configured push
        # peers, business HTTP ports and Redis connections stay unchanged.
        advertisement["host"], advertisement["meta_rpc_port"] = relay.address
        self.assertEqual("OK", self.redis.command("SET", key, json.dumps(advertisement)))
        return relay

    def _partition_peers(self):
        links = self.replication + [self._route_recovery_pull(node) for node in (0, 1)]
        for link in links:
            link.disconnect()
        return links

    def _isolated_tail(self, minimum, previous=2):
        values = self._replication_values()
        self.assertEqual(previous, values.get("replica_memory_records"), values)
        return values if values.get("published_records", 0) >= previous + minimum else None

    def _node_metric(self, node, name):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.ports[node][2]}/metrics", timeout=3) as response:
            text = response.read().decode()
        match = re.search(rf"\w*meta_replication_{name}\{{[^}}]*\}}\s+(\S+)", text)
        return float(match[1]) if match else None

    def _recovery_state(self, node):
        return self._node_metric(node, "recovery_state")


class ServerNetworkTest(ServerNetworkTestBase):
    def test_standby_may_return_a_removed_location_until_delete_is_replicated(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._caught_up)
        self._wait_readable_standby(0)
        links = self._partition_peers()
        removed = self._post(1, "removeCache", {"instance_id": self.INSTANCE, "block_keys": [self.KEY]}, meta=True)
        self.assertEqual("OK", self._status(removed), removed)
        primary = self._query(1, self.KEY)
        self.assertEqual("OK", self._status(primary), primary)
        self.assertFalse(primary.get("locations"), primary)
        self.assertEqual(original, self._query(0, self.KEY)["locations"])
        self._assert_write_rejected(0, self.KEY)
        for link in links:
            link.reconnect()
        self._wait(lambda: self._caught_up(minimum=3))
        self._wait_readable_standby(0)
        standby = self._query(0, self.KEY)
        self.assertEqual("OK", self._status(standby), standby)
        self.assertFalse(standby.get("locations"), standby)

    def test_unreplicated_successful_writes_can_be_lost_on_primary_crash(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._caught_up)
        self._partition_peers()
        tails = range(self.KEY + 1, self.KEY + 65)
        for key in tails:
            self._write(1, key)
        self._wait(lambda: self._isolated_tail(2 * len(tails)))
        self._kill_primary()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self.assertEqual(original, self._query(0, self.KEY)["locations"])
        for key in tails:
            result = self._query(0, key)
            self.assertEqual("OK", self._status(result), result)
            self.assertFalse(result.get("locations"), result)
        self._write(0, tails[0])

    def test_bidirectional_peer_partition_keeps_owner_and_catches_up(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._caught_up)
        self._wait_readable_standby(0)
        self.assertEqual(original, self._query(0, self.KEY)["locations"])
        links = self._partition_peers()
        isolated_at = time.monotonic()
        key, expected = self._exercise_primary(1, 0, self.KEY + 1)
        self._wait(lambda: self._isolated_tail(8))
        deadline = time.monotonic() + self.lease_ms / 1000 + 0.3
        while time.monotonic() < deadline:
            self.assertEqual(expected, self._query(1, key)["locations"])
            self.assertEqual(original, self._query(0, self.KEY)["locations"])
            stale = self._query(0, key)
            self.assertEqual("OK", self._status(stale), stale)
            self.assertFalse(stale.get("locations"), stale)
            self._assert_write_rejected(0, key)
            time.sleep(0.1)

        # The default contact grace is five seconds. Redis still sees a valid
        # primary and selected standby, but cannot keep stale reads open alone.
        def read_grace_expired():
            health = self._post(0, "checkHealth")
            self.assertEqual("OK", self._status(health), health)
            self.assertFalse(health["is_leader"], health)
            return time.monotonic() - isolated_at >= 5 and not health["read_ready"]

        self._wait(read_grace_expired)
        self.assertEqual(1, self._node_metric(0, "campaign_eligible"))
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(0, self.KEY)))
        self._assert_write_rejected(0, key)
        self.assertEqual("OK", self._status(self._post(1, "listStorage")))
        self.assertEqual(expected, self._query(1, key)["locations"])
        self.assertTrue(self._isolated_tail(8))
        for link in links:
            link.reconnect()
        self._wait(lambda: self._caught_up(minimum=10))
        self._wait_readable_standby(0)
        self.assertEqual(expected, self._query(0, key)["locations"])
        self._kill_primary()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self.assertEqual(expected, self._query(0, key)["locations"])

    def test_repeated_disconnects_during_concurrent_writes_drain_the_window(self):
        self._boot_pair()
        committed = {self.KEY: self._write(1, self.KEY)}
        self._wait(self._caught_up)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in range(6):
                before = self._replication_values()["replica_memory_records"]
                self.replication[1].disconnect()
                first = self.KEY + len(committed)
                keys = range(first, first + 24)
                committed.update(zip(keys, pool.map(lambda key: self._write(1, key), keys)))
                values = self._wait(lambda: self._isolated_tail(2 * len(keys), before))
                self.assertGreater(values["buffered_records"], 0, values)
                self._assert_write_rejected(0, first)
                self.replication[1].reconnect()
                self._wait(lambda: self._caught_up(minimum=values["published_records"])
                           and self._replication_values()["buffered_records"] == 0)
                self._wait_readable_standby(0)
                self.assertEqual(committed[first], self._query(0, first)["locations"])
        self._kill_primary()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        for key, location in committed.items():
            self.assertEqual(location, self._query(0, key)["locations"], key)

    def test_partitioned_primary_loses_coordination_and_stops_serving(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._caught_up)
        self._partition_peers()
        self._write(1, self.KEY + 1)
        self._wait(lambda: self._isolated_tail(2))
        self.coordination[1].disconnect()

        def new_owner_ready():
            if self._status(self._post(0, "listStorage")) != "OK":
                return False
            new = self._query(0, self.KEY)
            self.assertEqual("OK", self._status(new), new)
            self.assertEqual(original, new["locations"])
            self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(1, self.KEY)))
            return True

        self._wait(new_owner_ready)
        self._exercise_primary(0, 1, self.KEY + 2)
        self._assert_write_rejected(1, self.KEY + 10)

    def test_push_peer_disconnect_keeps_primary_serving_and_reconnects_hot_standby(self):
        self._boot_pair()
        self._write(1, self.KEY)
        self._wait(self._caught_up)
        before = self._replication_values(1)["replica_memory_records"]
        self.replication[1].disconnect()
        key, expected = self._exercise_primary(1, 0, self.KEY + 1)

        def isolated_writes_are_published():
            values = self._replication_values(1)
            self.assertEqual(before, values.get("replica_memory_records"), values)
            return values.get("published_records", 0) >= before + 8

        self._wait(isolated_writes_are_published)

        self.replication[1].reconnect()
        self._wait(lambda: self._caught_up(minimum=10))
        self._kill_primary()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        found = self._query(0, key)
        self.assertEqual("OK", self._status(found), found)
        self.assertEqual(expected, found["locations"])
        self._write(0, self.KEY + 20)

    def test_primary_loses_coordination_then_returns_as_standby(self):
        self._boot_pair()
        self._write(1, self.KEY)
        self._wait(self._caught_up)
        self.coordination[1].disconnect()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self._exercise_primary(0, 1, self.KEY + 1)

        self.coordination[1].reconnect()
        self._wait(lambda: self._caught_up(source=0, minimum=8))
        key, expected = self._exercise_primary(0, 1, self.KEY + 20)
        self._wait(lambda: self._caught_up(source=0, minimum=16))
        process = self.processes.pop(0)
        process.kill()
        process.wait(timeout=5)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        found = self._query(1, key)
        self.assertEqual("OK", self._status(found), found)
        self.assertEqual(expected, found["locations"])

    def test_standby_loses_coordination_without_interrupting_primary_and_rejoins(self):
        self._boot_pair()
        self._write(1, self.KEY)
        self._wait(self._caught_up)
        self._wait_readable_standby(0)
        self.coordination[0].disconnect()

        def standby_redis_is_isolated():
            serving = self._query(1, self.KEY)
            self.assertEqual("OK", self._status(serving), serving)
            return self.coordination[0].rejected_connections > 0 and not self._post(0, "checkHealth")["read_ready"]

        self._wait(standby_redis_is_isolated)
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(0, self.KEY)))
        self._exercise_primary(1, 0, self.KEY + 1)

        self.coordination[0].reconnect()
        self._wait(lambda: self._caught_up(minimum=10))
        key, expected = self._exercise_primary(1, 0, self.KEY + 20)
        self._wait(lambda: self._caught_up(minimum=18))
        self._wait_readable_standby(0)
        self.assertEqual(expected, self._query(0, key)["locations"])
        self._kill_primary()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        found = self._query(0, key)
        self.assertEqual("OK", self._status(found), found)
        self.assertEqual(expected, found["locations"])


class ServerMembershipNetworkTest(ServerNetworkTestBase):
    def _start_replacement(self):
        ports = []
        for _ in range(3):
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            self.listeners.append(listener)
            ports.append(listener.getsockname()[1])
        self.ports.append(ports)
        self.replica_uris.append(self._rocks_uri(self.root / "replica-2"))
        self.coordination_uris.append(self.uri)
        self.replication.append(self._relay(("127.0.0.1", self.ports[1][0])))
        self._start(2, {"kvcm.meta_recovery.retry_interval_ms": 200})
        self._wait(lambda: self._recovery_state(2) == 2 and self._caught_up())
        self._wait(lambda: self._node_metric(2, "campaign_eligible") == 1)

    def test_restarting_retired_standby_cannot_displace_healthy_replacement(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self.replication[1].disconnect()
        self._stop(0, require_clean=True)
        self._start_replacement()
        self.replication[1].reconnect()
        self._start(0, {"kvcm.meta_recovery.retry_interval_ms": 100, "kvcm.meta_recovery.timeout_ms": 750})
        self._wait(lambda: self._recovery_state(0) == 3)
        self.assertEqual(0, self._node_metric(0, "campaign_eligible"))
        fresh = self._write(1, self.KEY + 1)
        self._wait(lambda: self._caught_up(minimum=4))
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(0, self.KEY)))
        self._kill_primary()
        self._wait(lambda: self._status(self._post(2, "listStorage")) == "OK")
        self.assertEqual(original, self._query(2, self.KEY)["locations"])
        self.assertEqual(fresh, self._query(2, self.KEY + 1)["locations"])
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(0, self.KEY)))

    def test_disconnected_hot_standby_loses_campaign_eligibility_after_replacement(self):
        self._check_live_replacement(reconnect=True)

    def test_only_replacement_can_serve_after_primary_crash_with_old_peer_isolated(self):
        self._check_live_replacement(reconnect=False)

    def _check_live_replacement(self, *, reconnect):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self._wait(lambda: self._node_metric(0, "campaign_eligible") == 1)
        self.replication[1].disconnect()
        self._start_replacement()
        if reconnect:
            self.replication[1].reconnect()
        fresh = self._write(1, self.KEY + 1)
        self._wait(lambda: self._caught_up(minimum=4))
        self._wait(lambda: self._node_metric(0, "campaign_eligible") == 0)
        self._wait(lambda: self._node_metric(2, "campaign_eligible") == 1)
        self._wait(lambda: not self._post(0, "checkHealth")["read_ready"])
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(0, self.KEY)))
        self._wait_readable_standby(2)
        self.assertEqual(fresh, self._query(2, self.KEY + 1)["locations"])
        self._kill_primary()

        def elected():
            self.assertEqual("SERVER_NOT_LEADER", self._status(self._post(0, "listStorage")))
            return self._status(self._post(2, "listStorage")) == "OK"

        self._wait(elected)
        self.assertEqual(original, self._query(2, self.KEY)["locations"])
        self.assertEqual(fresh, self._query(2, self.KEY + 1)["locations"])
        self._write(2, self.KEY + 2)

    def test_only_replacement_disk_is_eligible_after_both_standbys_restart(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self.replication[1].disconnect()
        self._start_replacement()
        fresh = self._write(1, self.KEY + 1)
        self._wait(lambda: self._caught_up(minimum=4))
        self._stop(0, require_clean=True)
        self._stop(2, require_clean=True)
        self._kill_primary()
        (self.root / "source").rename(self.root / "offline-source")

        self._start(0)
        self._wait(lambda: self._node_metric(0, "campaign_eligible") == 0)
        self._expect_no_takeover()
        self._start(2)
        self._wait(lambda: self._status(self._post(2, "listStorage")) == "OK")
        self.assertEqual(original, self._query(2, self.KEY)["locations"])
        self.assertEqual(fresh, self._query(2, self.KEY + 1)["locations"])
        self._write(2, self.KEY + 2)

    def _boot_wrong_baseline(self):
        self._start(1)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._write(1, self.KEY)
        self._start(0, {"kvcm.meta_replication.baseline_id": "other-baseline",
                        "kvcm.meta_recovery.retry_interval_ms": 100, "kvcm.meta_recovery.timeout_ms": 750})
        self._wait(lambda: self._recovery_state(0) == 3)
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(0, self.KEY)))
        self.assertEqual(0, self._node_metric(0, "campaign_eligible"))
        self._write(1, self.KEY + 1)
        self._wait(lambda: self._replication_values().get("published_records", 0) >= 4)
        self.assertEqual(0, self._replication_values()["replica_memory_records"])

    def _expect_no_takeover(self):
        deadline = time.monotonic() + max(4, self.lease_ms / 1000 * 2)
        while time.monotonic() < deadline:
            self.assertEqual(0, self._node_metric(0, "campaign_eligible"))
            result = self._post(0, "listStorage")
            self.assertEqual("SERVER_NOT_LEADER", self._status(result), result)
            time.sleep(0.1)

    def test_mismatched_baseline_cannot_join_or_promote(self):
        self._boot_wrong_baseline()
        self._kill_primary()
        self._expect_no_takeover()

    def test_mismatched_baseline_cannot_bootstrap_same_column_on_fresh_disk(self):
        self._boot_wrong_baseline()
        self._kill_primary()
        # Simulate loss of the primary host's storage, invisible to the other machine.
        (self.root / "source").rename(self.root / "offline-source")
        self._expect_no_takeover()


class ServerRecoveryNetworkTest(ServerNetworkTestBase):
    def _seed_checkpoint(self, source):
        count = 256
        batch_size = 32
        for offset in range(0, count, batch_size):
            begin = self.KEY + 100 + offset
            keys = list(range(begin, begin + batch_size))
            start = self._post(source, "startWriteCache", {
                "instance_id": self.INSTANCE, "block_keys": keys, "write_timeout_seconds": 30,
                "cache_key_metas": [base64.b64encode(os.urandom(256)).decode() for _ in keys],
            }, meta=True)
            self.assertEqual("OK", self._status(start), start)
            finish = self._post(source, "finishWriteCache", {
                "instance_id": self.INSTANCE, "write_session_id": start["write_session_id"],
                "success_blocks": {"bool_masks": {"values": [True] * len(keys)}},
            }, meta=True)
            self.assertEqual("OK", self._status(finish), finish)
        return count * 2

    @staticmethod
    def _partial_checkpoint(source_tmp, standby_tmp):
        export_sizes = {}
        for directory in source_tmp.glob("metadata-bootstrap-*/export-*"):
            for path in directory.rglob("*"):
                if path.is_file():
                    export_sizes[path.name] = max(path.stat().st_size, export_sizes.get(path.name, 0))
        for directory in standby_tmp.glob("metadata-bootstrap-*/receive-*"):
            for path in directory.rglob("*"):
                if path.is_file() and 0 < path.stat().st_size < export_sizes.get(path.name, 0):
                    return directory
        return None

    def test_reconnect_after_window_eviction_rebuilds_before_resuming_replication(self):
        self._start(1, {"kvcm.meta_replication.buffer_bytes": 4096,
                        "kvcm.meta_replication.max_batch_bytes": 4096})
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._start(0)
        self._wait(lambda: self._replication_values().get("state") == 2)
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self.replication[1].disconnect()
        count = 64
        offline = {key: self._write(1, key) for key in range(self.KEY + 1, self.KEY + 1 + count)}
        values = self._wait(lambda: self._isolated_tail(count * 2))
        self.assertLess(values["buffered_records"], values["memory_lag_records"], values)
        self.assertLessEqual(values["buffered_bytes"], 4096, values)
        self.replication[1].reconnect()
        self._wait(lambda: self._recovery_state(0) == 2 and self._caught_up(minimum=count * 2 + 2))
        fresh = self._write(1, self.KEY + 100)
        self._wait(lambda: self._caught_up(minimum=count * 2 + 4))
        self._kill_primary()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        for key, expected in ((self.KEY, original), (self.KEY + 100, fresh), *offline.items()):
            result = self._query(0, key)
            self.assertEqual("OK", self._status(result), (key, result))
            # A best-effort checkpoint may omit an offline write, but a lookup must still succeed.
            if key not in offline or result.get("locations"):
                self.assertEqual(expected, result.get("locations"), key)

    def test_recovery_pull_disconnect_discards_partial_checkpoint_and_retries(self):
        source_tmp, standby_tmp = self.root / "source-tmp", self.root / "standby-tmp"
        source_tmp.mkdir()
        standby_tmp.mkdir()
        with patch.dict(os.environ, {"TMPDIR": str(source_tmp)}):
            self._boot_pair()
        original = self._write(1, self.KEY)
        seeded = 2 + self._seed_checkpoint(1)
        self._wait(lambda: self._progress() >= seeded)
        self._stop(0, require_clean=True)
        shutil.rmtree(self.root / "replica-0")
        pull = self._route_recovery_pull(1)
        with patch.dict(os.environ, {"TMPDIR": str(standby_tmp)}):
            self._start(0, {"kvcm.meta_recovery.chunk_bytes": 4096,
                            "kvcm.meta_recovery.bytes_per_second": 64 * 1024,
                            "kvcm.meta_recovery.timeout_ms": 8000})
        partial = self._wait(lambda: self._partial_checkpoint(source_tmp, standby_tmp))
        pull.disconnect()
        self._wait(lambda: pull.rejected_connections > 0)
        key, expected = self._exercise_primary(1, 0, self.KEY + 1)
        self._wait(lambda: self._recovery_state(0) == 3)
        self.assertFalse(partial.exists(), partial)
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._post(0, "listStorage")))

        pull.reconnect()
        self._wait(lambda: self._recovery_state(0) == 2 and self._caught_up(minimum=seeded + 8))
        self._kill_primary()
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        for block, locations in ((self.KEY, original), (key, expected)):
            found = self._query(0, block)
            self.assertEqual("OK", self._status(found), found)
            self.assertEqual(locations, found["locations"])
        self._write(0, self.KEY + 20)


if __name__ == "__main__":
    ServerReplicationTestBase.master_binary, ServerReplicationTestBase.probe_binary = [
        os.path.abspath(sys.argv.pop(1)) for _ in range(2)]
    unittest.main()
