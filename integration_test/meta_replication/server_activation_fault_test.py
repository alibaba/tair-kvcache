"""Stop or interrupt Meta at a confirmed lease transition, with Redis kept healthy."""

import os
import sys
import time
import unittest
from urllib.parse import urlsplit

from integration_test.meta_replication import server_failover_test as failover
from integration_test.meta_replication.server_replication_test import (
    MultiStandbyReplicationTestBase, ServerReplicationTestBase,
)
from integration_test.redis_coordination.redis_fault_proxy import RedisFaultProxy


class CoordinationReplyGate(RedisFaultProxy):
    """Intercept one successful reply on just the selected Meta node's connection."""

    _SCRIPT_MARKERS = {
        b"-- kvcm:coordination:epoch_lease": "lease",
        b"-- kvcm:coordination:claim_epoch_bootstrap": "bootstrap",
        b"-- kvcm:coordination:publish_epoch_ready": "ready",
    }

    def arm(self, operation, action):
        with self._mutex:
            self._action = (operation, action)
            self._release_reply.clear()
            self.fault_entered.clear()

    def _observe_reply(self, connection, args, reply, value):
        super()._observe_reply(connection, args, reply, value)
        if args[0].upper() != b"EVALSHA":
            return None
        with self._mutex:
            operation = self._script_kinds.get(args[1])
            if operation == "lease" and value.isdigit():
                operation = args[3 + int(args[2])].decode()
            elif value != b"ok":
                return None
            if self._action and self._action[0] == operation:
                _, action = self._action
                self._action = None
                self.fault_entered.set()
                return action
        return None


class ActivationFaultTestBase(ServerReplicationTestBase):
    lease_ms = 2000
    loop_interval_ms = 50

    def setUp(self):
        super().setUp()
        self.gates = [CoordinationReplyGate(self.redis.port) for _ in range(self.node_count)]
        for gate in self.gates:
            gate.start()
            self.addCleanup(gate.stop)
        self.addCleanup(self._stop_all)
        for gate in self.gates:
            self.addCleanup(gate.restore)

    def _start(self, node, extra_settings=None):
        target = urlsplit(self.uri)._replace(netloc=f"127.0.0.1:{self.gates[node].port}")
        super()._start(node, {"kvcm.coordination.uri": target.geturl(), **(extra_settings or {})})

    def _ready(self):
        keys = self.redis.keys("kvcm_epoch:*:kvcm_replication-it_lock:*.ready")
        self.assertLessEqual(len(keys), 1)
        return self.redis.hgetall(keys[0]) if keys else {}


class MultiStandbyActivationFaultTest(ActivationFaultTestBase, MultiStandbyReplicationTestBase):
    node_count = 4

    def test_handoff_target_dies_after_lease_acquire_before_ready(self):
        self._boot_group()
        expected = self._write_replicated(0, self.KEY)
        first = self._ready()
        for gate in self.gates[1:]:
            gate.arm("acquire", "hold")
        result = self._post(0, "leaderDemote")
        self.assertEqual("OK", self._status(result), result)
        pinned = self._ready()
        self.assertTrue(pinned["pin_id"], pinned)
        target = int(pinned["pin_slot"])
        self.assertNotEqual(0, target)
        self.assertTrue(self.gates[target].fault_entered.wait(5))
        self.assertEqual(first["epoch"], self._ready()["epoch"])
        process = self.processes.pop(target)
        process.kill()
        process.wait(timeout=5)
        for gate in self.gates:
            gate.restore()

        leader = self._wait_leader()
        self.assertNotEqual(0, leader)
        current = self._ready()
        self.assertGreater(int(current["epoch"]), int(first["epoch"]))
        self.assertFalse(current["pin_id"], current)
        self._start_member(target)
        self._verify_group(leader, self.KEY, expected)


class ServerActivationFaultTest(ActivationFaultTestBase):
    _boot_pair = failover.ServerFailoverTest._boot_pair
    _kill_primary = failover.ServerFailoverTest._kill_primary
    _memory_caught_up = failover.ServerFailoverTest._memory_caught_up

    def _assert_closed(self, node):
        for endpoint, body in (("getCacheLocation", {"block_keys": [self.KEY], "query_type": "QT_PREFIX_MATCH"}),
                               ("startWriteCache", {"block_keys": [self.KEY + 9], "write_timeout_seconds": 30})):
            result = self._post(node, endpoint, dict(body, instance_id=self.INSTANCE), meta=True)
            self.assertEqual("SERVER_NOT_LEADER", self._status(result), result)

    def _interrupt_takeover(self, operation):
        self._boot_pair()
        expected = self._write(1, self.KEY)
        self._wait(self._progress)
        first = self._ready()
        self.gates[0].arm(operation, "hold")
        self._kill_primary()
        self.assertTrue(self.gates[0].fault_entered.wait(10))
        self._assert_closed(0)
        current = self._ready()
        if operation == "acquire":
            self.assertEqual(first, current)
        else:
            self.assertGreater(int(current["epoch"]), int(first["epoch"]))
        candidate = self.processes.pop(0)
        candidate.kill()
        candidate.wait(timeout=5)
        self.gates[0].restore()
        self._start(0)
        if operation == "acquire":
            self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
            self.assertEqual(expected, self._query(0, self.KEY)["locations"])
            self._write(0, self.KEY + 1)
        else:
            # The new activation committed, but the process never received its
            # reply or recorded that history on disk. The older disk is stale.
            self._wait(lambda: self._status(self._post(0, "listStorage")) == "SERVER_NOT_LEADER")
            deadline = time.monotonic() + 2 * self.lease_ms / 1000
            while time.monotonic() < deadline:
                self._assert_closed(0)
                self.assertEqual(current, self._ready())
                time.sleep(0.1)

    def test_crash_after_initial_bootstrap_before_first_ready_blocks_empty_restart(self):
        self.gates[1].arm("bootstrap", "hold")
        self._start(1)
        self.assertTrue(self.gates[1].fault_entered.wait(10))
        marker, = self.redis.keys("kvcm_epoch:*:kvcm_replication-it_lock:*.bootstrap/*")
        claimed = self.redis.hgetall(marker)
        self.assertTrue(claimed["owner"])
        holder = self.redis.command("GET", "kvcm_replication-it_lock:_TAIR_KVCM_LEADER_KEY/column-0")
        self.assertEqual(claimed["owner"], holder)
        self.assertFalse(self._ready())
        self._kill_primary()
        self.gates[1].restore()
        self._start(0, {"kvcm.meta_replication.baseline_id": "different-before-ready"})
        self._start(1)
        self._assert_unavailable(0, 1)
        self.assertEqual(claimed, self.redis.hgetall(marker))
        self.assertFalse(self._ready())

    def test_candidate_crashes_after_acquiring_lease_before_activation(self):
        self._interrupt_takeover("acquire")

    def test_candidate_crashes_after_activation_before_receiving_reply(self):
        self._interrupt_takeover("ready")

    def test_lost_activation_response_recovers_the_same_term(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        first = self._ready()
        self.gates[0].arm("ready", "drop")
        self._kill_primary()
        self.assertTrue(self.gates[0].fault_entered.wait(10))
        activated = self._ready()
        self.assertGreater(int(activated["epoch"]), int(first["epoch"]))
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self.assertEqual(activated, self._ready())
        self.assertEqual(original, self._query(0, self.KEY)["locations"])
        self._write(0, self.KEY + 1)

    def test_lost_handoff_release_response_cannot_reopen_old_primary(self):
        self._boot_pair()
        original = self._write(1, self.KEY)
        self._wait(self._memory_caught_up)
        self.gates[1].arm("release", "drop")
        response = self._post(1, "leaderDemote")
        self.assertTrue(self.gates[1].fault_entered.is_set(), response)
        self.assertIn(self._status(response), ("SERVER_NOT_LEADER", "IO_ERROR"), response)
        self._assert_closed(1)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        self.assertEqual(original, self._query(0, self.KEY)["locations"])
        self._write(0, self.KEY + 1)
        self._assert_closed(1)


if __name__ == "__main__":
    ServerReplicationTestBase.master_binary = os.path.abspath(sys.argv.pop(1))
    unittest.main()
