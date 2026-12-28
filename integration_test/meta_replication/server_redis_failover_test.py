"""Exercise metadata leases across local Valkey/Redis replica promotion."""

import os
import sys
import time
import unittest
from urllib.parse import urlsplit

from integration_test.meta_replication import server_failover_test as failover
from integration_test.meta_replication.server_replication_test import ServerReplicationTestBase
from integration_test.meta_replication.tcp_relay import TcpRelay
from integration_test.testlib.redis_server import RedisServer


class RedisEndpoint(TcpRelay):
    def promote(self, redis):
        self.disconnect()
        with self._lock:
            self._target = ("127.0.0.1", redis.port)
        self.reconnect()


class ServerRedisFailoverTest(ServerReplicationTestBase):
    lease_ms = 6000
    loop_interval_ms = 50
    lock_key = "kvcm_replication-it_lock:_TAIR_KVCM_LEADER_KEY/column-0"
    epoch_key = "kvcm_epoch:{" + lock_key + "}:" + lock_key
    ready_key = epoch_key + ".ready"
    _boot_pair = failover.ServerFailoverTest._boot_pair
    _query = failover.ServerFailoverTest._query
    _write = failover.ServerFailoverTest._write
    _memory_caught_up = failover.ServerFailoverTest._memory_caught_up
    _kill_primary = failover.ServerFailoverTest._kill_primary
    _takeover = failover.ServerFailoverTest._takeover

    def setUp(self):
        super().setUp()
        self.redis_primary = self._start_coordination_redis("coordination-primary")
        self.redis_replica = self._start_coordination_redis("coordination-replica")
        self.assertEqual("OK", self.redis_primary.command("CONFIG", "SET", "repl-diskless-sync-delay", 0))
        self.assertEqual("OK", self.redis_replica.command("REPLICAOF", "127.0.0.1", self.redis_primary.port))
        self.coordination = []
        for _ in range(2):
            relay = RedisEndpoint(("127.0.0.1", self.redis_primary.port))
            self.coordination.append(relay)
            self.addCleanup(relay.stop)
        self.addCleanup(self._stop_all)

    def _start_coordination_redis(self, name):
        redis = RedisServer(str(self.root / name))
        self.addCleanup(redis.stop)
        redis.start()
        return redis

    def _start(self, node, extra_settings=None):
        uri = urlsplit(self.uri)._replace(netloc=self.coordination[node].endpoint).geturl()
        super()._start(node, {"kvcm.coordination.uri": uri, **(extra_settings or {})})

    def _synchronize(self):
        self._boot_pair()
        locations = self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        ready = self.redis_primary.hgetall(self.ready_key)
        self.assertTrue(ready.get("owner"), ready)
        self.assertGreater(int(ready["epoch"]), 0)

        def replica_received_live_lease():
            return (
                self.redis_replica.hgetall(self.ready_key) == ready
                and self.redis_replica.command("GET", self.lock_key) == ready["owner"]
                and self.redis_replica.command("GET", self.epoch_key) == ready["epoch"]
                and self.redis_replica.command("PTTL", self.lock_key) > self.lease_ms // 2
            )

        self._wait(replica_received_live_lease)
        return locations, ready

    def test_redis_primary_crash_preserves_replicated_lease_and_ready(self):
        locations, original = self._synchronize()
        self.redis_primary.process.kill()
        self.redis_primary.process.wait(timeout=5)
        self.assertEqual("OK", self.redis_replica.command("REPLICAOF", "NO", "ONE"))
        self.assertEqual(original["owner"], self.redis_replica.command("GET", self.lock_key))
        self.assertEqual(original, self.redis_replica.hgetall(self.ready_key))
        original_deadline = time.monotonic() + self.redis_replica.command("PTTL", self.lock_key) / 1000
        for endpoint in self.coordination:
            endpoint.promote(self.redis_replica)

        def original_owner_renewed_on_new_redis():
            return (
                self.redis_replica.command("GET", self.lock_key) == original["owner"]
                and time.monotonic() + self.redis_replica.command("PTTL", self.lock_key) / 1000
                > original_deadline + 0.2
            )

        self._wait(original_owner_renewed_on_new_redis)
        found = self._query(1, self.KEY)
        self.assertEqual("OK", self._status(found), found)
        self.assertEqual(locations, found["locations"])
        self._wait_readable_standby(0)
        self.assertEqual(locations, self._query(0, self.KEY)["locations"])
        self.assertEqual(original, self.redis_replica.hgetall(self.ready_key))
        latest = self._write(1, self.KEY + 2)

        def standby_received_write_after_redis_failover():
            progress = self._replication_values()
            published = progress.get("published_records", 0)
            return published >= 4 and published == progress.get("replica_memory_records")

        self._wait(standby_received_write_after_redis_failover)

        self._kill_primary()
        self._takeover(locations)
        found = self._query(0, self.KEY + 2)
        self.assertEqual("OK", self._status(found), found)
        self.assertEqual(latest, found["locations"])
        promoted = self.redis_replica.hgetall(self.ready_key)
        self.assertEqual(promoted["owner"], self.redis_replica.command("GET", self.lock_key))
        self.assertNotEqual(original["owner"], promoted["owner"])
        self.assertGreater(int(promoted["epoch"]), int(original["epoch"]))

    @unittest.skipUnless(
        os.getenv("KVCM_TEST_REDIS_LEASE_ROLLBACK") == "1",
        "opt-in stale coordination snapshot safety probe",
    )
    def test_expired_replica_snapshot_must_not_overlap_live_metadata_owner(self):
        _, original = self._synchronize()

        # A stale candidate carries the older TTL but stops receiving A's renewals.
        self.assertEqual("OK", self.redis_replica.command("REPLICAOF", "NO", "ONE"))
        self._wait(lambda: self.redis_replica.command("GET", self.lock_key) is None)
        self.assertEqual(original, self.redis_replica.hgetall(self.ready_key))
        self.assertEqual(original["epoch"], self.redis_replica.command("GET", self.epoch_key))
        self.assertEqual(original["owner"], self.redis_primary.command("GET", self.lock_key))
        self.assertGreater(self.redis_primary.command("PTTL", self.lock_key), self.lease_ms // 2)
        self.assertEqual("OK", self._status(self._query(1, self.KEY)))

        # A can no longer renew, but may still be serving its most recent lease.
        self.coordination[1].disconnect()
        self.coordination[0].promote(self.redis_replica)
        deadline = time.monotonic() + self.lease_ms / 1000
        while time.monotonic() < deadline:
            before = self._status(self._post(1, "listStorage"))
            new = self._status(self._post(0, "listStorage"))
            after = self._status(self._post(1, "listStorage"))
            if before == new == after == "OK":
                promoted = self.redis_replica.hgetall(self.ready_key)
                self._write(1, self.KEY + 2)
                self._write(0, self.KEY + 3)
                self.fail(
                    f"overlapping leader admissions and successful writes: old serving epoch {original['epoch']}, "
                    f"new Ready epoch {promoted['epoch']}, old Redis lease PTTL "
                    f"{self.redis_primary.command('PTTL', self.lock_key)} ms"
                )
            time.sleep(0.025)
        self._assert_write_rejected(1, self.KEY + 4)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")


if __name__ == "__main__":
    ServerReplicationTestBase.master_binary = os.path.abspath(sys.argv.pop(1))
    unittest.main()
