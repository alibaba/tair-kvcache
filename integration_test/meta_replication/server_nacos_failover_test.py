"""Run real Masters against an isolated, externally provided Nacos test endpoint.

Set KVCM_NACOS_ENDPOINT to host:port and optionally KVCM_NACOS_NAMESPACE_ID.
Each test owns a fresh config group. Never delete lease or registry records.
"""

import contextlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import time
import unittest
import urllib.parse
import urllib.request
import uuid

from integration_test.meta_replication.server_replication_test import MultiStandbyReplicationTestBase
from integration_test.testlib.ranged_port_util import RangedPortUtil


class ServerNacosFailoverTest(MultiStandbyReplicationTestBase):
    lease_ms = 30000
    loop_interval_ms = 100

    def setUp(self):
        # The shared fixture normally starts Redis and preloads its tables. Use
        # the same RPCs and process lifecycle but start from an empty Nacos group.
        endpoint = os.environ.get("KVCM_NACOS_ENDPOINT", "")
        if not re.fullmatch(r"[A-Za-z0-9.-]+:[0-9]{1,5}", endpoint) or not 0 < int(endpoint.split(":")[1]) <= 65535:
            self.fail("Set KVCM_NACOS_ENDPOINT to the host:port of a dedicated Nacos test instance")
        namespace = os.environ.get("KVCM_NACOS_NAMESPACE_ID", "public")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", namespace):
            self.fail("Invalid KVCM_NACOS_NAMESPACE_ID")
        group = "kvcm_ha_" + uuid.uuid4().hex
        self.uri = f"nacos://{endpoint}?namespace_id={namespace}&group={group}&cluster_name=failover"
        # NacosConfigClient escapes "/" in the lock for the column-0 replication group.
        query = urllib.parse.urlencode({
            "show": "all", "group": group, "tenant": "" if namespace == "public" else namespace,
            "dataId": "kvcm-8-failover-lease-_TAIR_KVCM_LEADER_KEY.2fcolumn-0",
        })
        self.lease_url = f"http://{endpoint}/nacos/v1/cs/configs?{query}"
        self.root = Path(tempfile.mkdtemp(prefix="kvcm-ha-", dir=os.environ.get("TEST_TMPDIR"))).resolve()
        print(f"Nacos group={group}, logs={self.root}", flush=True)
        self.processes = {}
        self.port_holders = []
        self.ports = []
        self.replica_uris = []
        self._seed_registry(from_startup=True)

    def _start_member(self, node, extra_settings=None):
        if getattr(self, "single_peer", False):
            self._start(node, extra_settings)
        else:
            super()._start_member(node, extra_settings)

    def _prepare_nodes(self, count):
        self.node_count = count
        allocator = RangedPortUtil(*self.get_hash_range(str(self.root)))
        for slot in range(count):
            holder = allocator.get_unused_ports(4)
            self.addCleanup(holder.release)
            self.port_holders.append(holder)
            self.ports.append(holder.get_ports()[:3])
            self.replica_uris.append(self._rocks_uri(self.root / f"replica-{slot}"))
        self.addCleanup(self._stop_all)

    def _boot(self, count):
        self._prepare_nodes(count)
        self._boot_group()
        self.assertEqual(0, self._wait_leader())
        self.epoch = self._wait(lambda: self._node_values(0).get("serving_epoch"))
        return self._write_replicated(0, self.KEY)

    def _wait(self, check):
        # Observing an unchanged Nacos lease takes longer than the Redis fixture's
        # 30-second deadline, especially when a paused process has just resumed.
        deadline = time.monotonic() + 3 * self.lease_ms / 1000
        last = None
        while time.monotonic() < deadline:
            for node, process in self.processes.items():
                self.assertIsNone(process.poll(), f"Master {node} exited, logs in {self.root}")
            try:
                last = check()
                if last:
                    return last
            except (OSError, ValueError) as exc:
                last = str(exc)
            time.sleep(0.1)
        self.fail(f"Timed out waiting for {check.__name__}, last result={last}, logs in {self.root}")

    @contextlib.contextmanager
    def _paused(self, node):
        process = self.processes[node]
        process.send_signal(signal.SIGSTOP)
        try:
            _, status = os.waitpid(process.pid, os.WUNTRACED)
            self.assertTrue(os.WIFSTOPPED(status))
            yield
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGCONT)

    def _crash(self, node):
        process = self.processes.pop(node)
        process.kill()
        self.assertEqual(-signal.SIGKILL, process.wait(timeout=5))

    def _ready(self, primary):
        with urllib.request.urlopen(self.lease_url, timeout=3) as response:
            lease = json.loads(json.load(response)["content"])
        ready = lease["ready"]
        self.assertEqual(primary, ready["primary_slot"])
        self.assertEqual(lease["owner"], ready["owner"])
        self.assertEqual(lease["epoch"], ready["epoch"])
        self.assertEqual(self.epoch, ready["epoch"])
        return ready

    def _expect_promotion(self, node, expected):
        self._wait(lambda: self._status(self._post(node, "listStorage")) == "OK")
        epoch = self._wait(lambda: self._node_values(node).get("serving_epoch"))
        self.assertGreater(epoch, self.epoch)
        self.epoch = epoch
        for key, locations in expected.items():
            result = self._query(node, key)
            self.assertEqual("OK", self._status(result), result)
            self.assertEqual(locations, result.get("locations"))
        print(f"Master slot={node} promoted, epoch={int(epoch)}, verified keys={list(expected)}", flush=True)

    def test_single_peer_takeover(self):
        self.single_peer = True
        initial = self._boot(2)
        self._crash(0)
        self._expect_promotion(1, {self.KEY: initial})
        self._write(1, self.KEY + 1)

    def test_pair_takeover(self):
        initial = self._boot(2)
        standby = self._ready(0)["members"][1]
        self._crash(0)
        self._expect_promotion(1, {self.KEY: initial})
        self.assertEqual(standby["owner"], self._ready(1)["owner"])
        self._write(1, self.KEY + 1)

    def test_invalid_startup_budget_does_not_consume_bootstrap(self):
        self._prepare_nodes(2)
        # Reject the fixed 32 MiB seed before publishing the one-time bootstrap marker.
        self._start_member(0, {"kvcm.max_total_index_capacity_ratio": "0.000001"})
        log = self.root / "logs" / "kv_cache_manager.log"
        self._wait(lambda: "LRU capacity budget exceeded" in log.read_text(errors="replace"))
        self._wait(lambda: self._node_values(0).get("serving_epoch") == 0)
        self._stop(0, require_clean=True)

        # Keep the same Nacos group, baseline and storage directories. Only correct the budget.
        self._boot_group()
        self.assertEqual(0, self._wait_leader())
        self.epoch = self._wait(lambda: self._node_values(0).get("serving_epoch"))
        self._ready(0)
        self._write_replicated(0, self.KEY)

    def test_pair_cold_restart(self):
        initial = self._boot(2)
        self._wait(lambda: self._progress(0, peer_slot=1))
        self._crash(0)
        self._crash(1)
        for slot in range(2):
            self._start_member(slot)
        leader = self._wait_leader()
        self._expect_promotion(leader, {self.KEY: initial})
        self._ready(leader)
        self._verify_group(leader, self.KEY, initial)

    def test_planned_handoff(self):
        initial = self._boot(2)
        result = self._post(0, "leaderDemote")
        self.assertEqual("OK", self._status(result), result)
        self._expect_promotion(1, {self.KEY: initial})
        self._assert_write_rejected(0, self.KEY + 1)
        self._verify_group(1, self.KEY, initial)

    def test_stalled_primary_and_concurrent_candidates(self):
        initial = self._boot(4)
        with self._paused(0):
            def winner():
                leaders = [n for n in range(1, 4) if self._post(n, "checkHealth")["is_leader"]]
                self.assertLessEqual(len(leaders), 1, leaders)
                return leaders

            leader, = self._wait(winner)
            self._expect_promotion(leader, {self.KEY: initial})
            self._ready(leader)
        self._assert_write_rejected(0, self.KEY + 10)
        self.assertEqual(leader, self._wait_leader())
        self._write(leader, self.KEY + 1)

    def _fail_twice_with_d_paused(self, initial, original):
        # Leave D behind C and C behind B. Only B is available when A crashes.
        middle = self._write(0, self.KEY + 1)
        for node in (1, 2):
            self._wait(lambda: self._query(node, self.KEY + 1).get("locations") == middle)
        with self._paused(2):
            latest = self._write(0, self.KEY + 2)
            self._wait(lambda: self._query(1, self.KEY + 2).get("locations") == latest)
            self._crash(0)
            self._expect_promotion(1, {self.KEY: initial, self.KEY + 2: latest})
            survivors = self._ready(1)["fallback"]["members"]
            self.assertEqual(original["members"][2]["copy_id"], survivors[2]["copy_id"])
            self.assertEqual(original["members"][3]["copy_id"], survivors[3]["copy_id"])
            # B has published Ready but has had no chance to register C or D.
            self._crash(1)
        return middle

    def test_second_failover_prefers_the_most_advanced_remaining_hot_copy(self):
        initial = self._boot(4)
        original = self._ready(0)
        with self._paused(3):
            middle = self._fail_twice_with_d_paused(initial, original)
        # C and D both campaign with their original copies. Only C received the second key.
        self.assertEqual(2, self._wait_leader())
        self._expect_promotion(2, {self.KEY: initial, self.KEY + 1: middle})
        self._ready(2)
        missing = self._query(2, self.KEY + 2)
        self.assertEqual("OK", self._status(missing), missing)
        self.assertFalse(missing.get("locations"), missing)
        self._write(2, self.KEY + 3)

    def test_successive_takeovers(self):
        initial = self._boot(4)
        original = self._ready(0)
        copy_d = original["members"][3]["copy_id"]
        self.assertTrue(copy_d)
        self._wait(lambda: "recovery_attempts_total" in self._node_values(3))
        attempts = self._node_values(3)["recovery_attempts_total"]
        with self._paused(3):
            middle = self._fail_twice_with_d_paused(initial, original)
            self._expect_promotion(2, {self.KEY: initial, self.KEY + 1: middle})
            inherited = self._ready(2)["fallback"]["members"][3]
            self.assertEqual(original["epoch"], inherited["epoch"])
            self.assertEqual(copy_d, inherited["copy_id"])

        def rebound():
            stream = self._replication_values(2, peer_slot=3)
            if stream.get("state") != 2 or self._node_values(3).get("campaign_eligible") != 1:
                return False
            member = self._ready(2)["members"][3]
            return member["copy_id"] == copy_d and member["degraded"]

        self._wait(rebound)
        self.assertEqual(2, self._wait_leader())
        self._assert_write_rejected(3, self.KEY + 100)
        fresh = self._write(2, self.KEY + 3)

        def replicated():
            stream = self._replication_values(2, peer_slot=3)
            return (stream.get("published_records", 0) >= 2 and
                    stream["published_records"] == stream.get("replica_memory_records"))

        self._wait(replicated)
        # D retained its copy without a checkpoint. It may take over, but
        # serving standby reads would hide the gap between the two histories.
        self.assertEqual(attempts, self._node_values(3)["recovery_attempts_total"])
        self.assertFalse(self._post(3, "checkHealth")["read_ready"])
        self._crash(2)
        self._expect_promotion(3, {self.KEY: initial, self.KEY + 3: fresh})
        self._write(3, self.KEY + 4)


if __name__ == "__main__":
    ServerNacosFailoverTest.master_binary = os.path.abspath(sys.argv.pop(1))
    unittest.main()
