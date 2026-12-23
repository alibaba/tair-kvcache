"""Exercise replication, handoff and restart with real metadata processes and Redis."""

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import unittest
import urllib.request

from integration_test.testlib.ranged_port_util import RangedPortUtil
from integration_test.testlib.redis_server import RedisServer
from integration_test.testlib.test_base import TestBase


class ServerReplicationTestBase(TestBase, unittest.TestCase):
    INSTANCE = "replication-instance"
    GROUP = "replication-group"
    KEY = 9001
    lease_ms = 5000
    loop_interval_ms = 100
    bootstrap_from_startup = False
    node_count = 2
    master_binary = None
    probe_binary = None

    def setUp(self):
        self.clean_workdir()
        self.root = Path(self.get_workdir())
        self.root.mkdir(parents=True)
        self.redis = RedisServer(str(self.root))
        self.addCleanup(self.redis.stop)
        self.redis.start()
        self.processes = {}
        allocator = RangedPortUtil(*self.get_hash_range(str(self.root)))
        self.port_holders = []
        for _ in range(self.node_count):
            # Keep the five-port block's guard across restarts until all nodes have stopped.
            holder = allocator.get_unused_ports(4)
            self.addCleanup(holder.release)
            self.port_holders.append(holder)
        self.ports = [holder.get_ports()[:3] for holder in self.port_holders]
        self.addCleanup(self._stop_all)
        self.uri = self.redis.uri + "?cluster_name=replication-it&timeout_ms=500"
        self.replica_uris = [self._rocks_uri(self.root / f"replica-{i}") for i in range(self.node_count)]
        self._seed_registry(from_startup=self.bootstrap_from_startup)

    @staticmethod
    def _rocks_uri(path):
        return (f"rocksdb://{path}?persistent_type=rocksdb&cache_type=local&capacity=32"
                "&async_queue_count=4&rocksdb_async=true")

    def _seed_registry(self, cluster_name="replication-it", root=None, *, from_startup=False):
        root = self.root if root is None else root
        storage = {"type": "file", "global_unique_name": "files",
                   "storage_spec": {"root_path": str(root / "payload") + "/", "key_count_per_file": 1}}
        group = {"name": self.GROUP, "storage_candidates": ["files"], "global_quota_group_name": "quota",
                 "max_instance_count": 2, "version": 1, "user_data": "",
                 "quota": {"capacity": 16777216, "quota_config": [{"storage_type": "file", "capacity": 16777216}]},
                 "cache_config": {"cache_prefer_strategy": 2,
                                  "reclaim_strategy": {"reclaim_policy": 1,
                                                       "trigger_strategy": {"used_percentage": 0.99},
                                                       "delay_before_delete_ms": 0},
                                  "meta_indexer_config": {"max_key_count": 1000, "mutex_shard_num": 16,
                                                          "batch_key_size": 16,
                                                          "meta_storage_backend_config": {
                                                              "storage_type": "cached", "memory_primary": True,
                                                              "storage_uri": self._rocks_uri(root / "source")}}}}
        instance = {"quota_group_name": "quota", "instance_group_name": self.GROUP, "instance_id": self.INSTANCE,
                    "block_size": 128, "location_spec_infos": [{"name": "tp0", "size": 1024}],
                    "model_deployment": {"model_name": "test-model", "dtype": "FP8", "lora_name": "",
                                         "pp_size": 1, "tp_size": 1, "dp_size": 1, "extra": "", "user_data": ""}}
        self.startup = root / "startup.json"
        if from_startup:
            group["cache_config"]["reclaim_strategy"]["storage_unique_name"] = "files"
            self.startup.write_text(json.dumps({"storage_config": storage, "instance_group": group,
                                                "bootstrap_instance": instance}))
            return
        for table, field, value in (("storage", "files", storage), ("instance_group", self.GROUP, group),
                                    ("instance", self.INSTANCE, self.INSTANCE), (self.INSTANCE, self.INSTANCE, instance)):
            self.redis.command("HSET", f"kvcache_registry:{cluster_name}:{table}", field,
                               value if isinstance(value, str) else json.dumps(value))
        self.startup.write_text(json.dumps({"storage_config": storage, "instance_group": group}))

    def _start(self, node, extra_settings=None):
        self.port_holders[node].release_socket()
        rpc, http, admin = self.ports[node]
        peer = getattr(self, "replication_peer_indices", {}).get(node, 1 - node)
        settings = {"kvcm.coordination.uri": self.uri, "kvcm.registry_storage.uri": self.uri,
                    "kvcm.startup_config": self.startup, "kvcm.service.advertised_host": "127.0.0.1",
                    "kvcm.service.rpc_port": rpc, "kvcm.service.http_port": http,
                    "kvcm.service.admin_rpc_port": rpc, "kvcm.service.admin_http_port": admin,
                    "kvcm.service.io_thread_num": 1, "kvcm.service.grpc_max_threads": 4,
                    "kvcm.service.grpc_cq_thread_num": 1, "kvcm.service.worker_thread_num": 2,
                    "kvcm.metrics.reporter_type": "local", "kvcm.metrics.report_interval_ms": 100,
                    "kvcm.cache_gc.enabled": "false", "kvcm.leader_elector.lease_ms": self.lease_ms,
                    "kvcm.leader_elector.loop_interval_ms": self.loop_interval_ms,
                    "kvcm.meta_replication.enabled": "true", "kvcm.meta_replication.group_id": "column-0",
                    "kvcm.meta_replication.baseline_id": "empty-v1",
                    "kvcm.meta_replication.peer_endpoint": f"127.0.0.1:{self.ports[peer][0]}",
                    "kvcm.meta_replication.replica_storage_uri": self.replica_uris[node]}
        settings.update(extra_settings or {})
        config = self.root / f"node-{node}.conf"
        config.write_text("".join(f"{key}={value}\n" for key, value in settings.items()))
        log = open(self.root / f"node-{node}.log", "a")
        try:
            process = subprocess.Popen([self.master_binary, "-c", str(config)], cwd=self.root, stdout=log,
                                       stderr=subprocess.STDOUT)
        finally:
            log.close()
        self.processes[node] = process

    def _stop(self, node, require_clean=False):
        process = self.processes.pop(node, None)
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
                if require_clean:
                    self.fail(f"node {node} did not stop cleanly; logs: {self.root}")
            if require_clean:
                self.assertEqual(0, process.returncode, f"node {node} shutdown failed; logs: {self.root}")

    def _stop_all(self):
        for node in reversed(list(self.processes)):
            self._stop(node)

    def _post(self, node, endpoint, body=None, meta=False):
        body = dict(body or {}, trace_id="replication-integration")
        request = urllib.request.Request(f"http://127.0.0.1:{self.ports[node][1 if meta else 2]}/api/{endpoint}",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=3) as response:
            return json.loads(response.read())

    @staticmethod
    def _status(response):
        return response.get("header", {}).get("status", {}).get("code")

    def _wait(self, check):
        deadline = time.monotonic() + 30
        last = None
        while time.monotonic() < deadline:
            self.assertTrue(all(process.poll() is None for process in self.processes.values()),
                            f"metadata process exited; logs: {self.root}")
            try:
                last = check()
                if last:
                    return last
            except (OSError, ValueError) as error:
                last = str(error)
            time.sleep(0.05)
        self.fail(f"condition did not complete: {last}; logs: {self.root}")

    def _event_counts(self, node, name):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.ports[node][2]}/metrics", timeout=3) as response:
            text = response.read().decode()
        metric = f"kvcm_meta_replication_{name}_total"
        self.assertIn(f"# TYPE {metric} counter\n", text)
        counts = {}
        for line in text.splitlines():
            if line.startswith(metric + "{") and 'replication_group="column-0"' in line:
                reason = re.search(r'reason="(\w+)"', line)
                counts[reason[1] if reason else ""] = int(line.split()[-1])
        return counts

    def _node_values(self, node):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.ports[node][2]}/metrics", timeout=3) as response:
            text = response.read().decode()
        values = {}
        for line in text.splitlines():
            if 'instance_id=' in line:
                continue
            match = re.match(r"\w*meta_replication_(\w+)\{[^}]*\}\s+(\S+)", line)
            if match:
                values[match[1]] = float(match[2])
        return values

    def _query(self, node, key):
        return self._post(node, "getCacheLocation", {
            "instance_id": self.INSTANCE, "block_keys": [key], "query_type": "QT_PREFIX_MATCH"
        }, meta=True)

    def _write(self, node, key):
        start = self._post(node, "startWriteCache", {
            "instance_id": self.INSTANCE, "block_keys": [key], "write_timeout_seconds": 30
        }, meta=True)
        self.assertEqual("OK", self._status(start), start)
        finish = self._post(node, "finishWriteCache", {
            "instance_id": self.INSTANCE,
            "write_session_id": start["write_session_id"],
            "success_blocks": {"bool_masks": {"values": [True]}}
        }, meta=True)
        self.assertEqual("OK", self._status(finish), finish)
        found = self._query(node, key)
        self.assertEqual("OK", self._status(found), found)
        self.assertEqual(start["locations"], found["locations"])
        return found["locations"]

    def _assert_write_rejected(self, node, key):
        result = self._post(node, "startWriteCache", {
            "instance_id": self.INSTANCE, "block_keys": [key], "write_timeout_seconds": 30
        }, meta=True)
        self.assertEqual("SERVER_NOT_LEADER", self._status(result), result)
        self.assertFalse(result.get("write_session_id"), result)

    def _wait_readable_standby(self, node):
        def readable():
            health = self._post(node, "checkHealth")
            self.assertEqual("OK", self._status(health), health)
            self.assertFalse(health["is_leader"], health)
            return health["read_ready"]

        self._wait(readable)
        self._assert_write_rejected(node, self.KEY + 10000)

    def _assert_unavailable(self, *nodes):
        self._wait(lambda: all(self._status(self._post(node, "listStorage")) == "SERVER_NOT_LEADER"
                               and self._node_values(node).get("campaign_eligible") == 0 for node in nodes))
        deadline = time.monotonic() + 2 * self.lease_ms / 1000 + 0.5
        while time.monotonic() < deadline:
            for node in nodes:
                self.assertIsNone(self.processes[node].poll(), f"node {node} exited; logs: {self.root}")
                response = self._query(node, self.KEY)
                self.assertEqual("SERVER_NOT_LEADER", self._status(response), response)
                values = self._node_values(node)
                self.assertEqual(0, values.get("campaign_eligible"), values)
                self.assertEqual(0, values.get("serving_epoch"), values)
            time.sleep(0.1)

    def _replication_values(self, node=1, peer_slot=None):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.ports[node][2]}/metrics", timeout=3) as response:
            text = response.read().decode()
        values = {}
        for line in text.splitlines():
            if peer_slot is not None and f'peer_slot="{peer_slot}"' not in line:
                continue
            if f'instance_id="{self.INSTANCE}"' not in line:
                continue
            match = re.match(r"\w*meta_replication_(\w+)\{[^}]*\}\s+(\S+)", line)
            if match:
                values[match[1]] = float(match[2])
        return values

    def _progress(self, node=1, peer_slot=None):
        values = self._replication_values(node, peer_slot)
        p = values.get("published_records", 0)
        return int(p) if p >= 2 and p == values.get(
            "replica_memory_records") == values.get("replica_durable_records") else 0


class ServerReplicationTest(ServerReplicationTestBase):
    def test_required_http_port_conflict_prevents_election(self):
        for setting, port in (("kvcm.service.http_port", self.ports[1][1]),
                              ("kvcm.service.admin_http_port", self.ports[1][2])):
            with self.subTest(setting=setting):
                self._start(0, {setting: port})
                self.assertGreater(self.processes[0].wait(timeout=10), 0)
                self.assertIn("Worker start failed.", (self.root / "node-0.log").read_text())
                self.assertFalse(self.redis.keys("kvcm_epoch:*:kvcm_replication-it_lock:*.ready"))

    def test_http_source_and_standby_durable_replication(self):
        self._start(1)
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
        self._start(0)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "SERVER_NOT_LEADER")
        self._wait(lambda: self._replication_values(1).get("state") == 2)
        start = self._post(1, "startWriteCache", {"instance_id": self.INSTANCE,
                                                  "block_keys": [self.KEY], "write_timeout_seconds": 30}, meta=True)
        self.assertEqual("OK", self._status(start), start)
        finish = self._post(1, "finishWriteCache", {"instance_id": self.INSTANCE,
                                                    "write_session_id": start["write_session_id"],
                                                    "success_blocks": {"bool_masks": {"values": [True]}}}, meta=True)
        self.assertEqual("OK", self._status(finish), finish)
        query = {"instance_id": self.INSTANCE, "block_keys": [self.KEY], "query_type": "QT_PREFIX_MATCH"}
        found = self._post(1, "getCacheLocation", query, meta=True)
        self.assertEqual("OK", self._status(found), found)
        self.assertEqual(start["locations"], found["locations"])
        durable = self._wait(self._progress)
        self._wait_readable_standby(0)
        replica = self._post(0, "getCacheLocation", query, meta=True)
        self.assertEqual("OK", self._status(replica), replica)
        self.assertEqual(found["locations"], replica["locations"])
        self._stop(0, require_clean=True)
        self._stop(1, require_clean=True)
        expected_uri = found["locations"][0]["location_specs"][0]["uri"]
        verified = subprocess.run([self.probe_binary, self.replica_uris[0], self.INSTANCE, str(
            self.KEY), expected_uri, str(durable)], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, verified.returncode, verified.stdout + verified.stderr)


class MultiStandbyReplicationTestBase(ServerReplicationTestBase):
    lease_ms = 2000
    loop_interval_ms = 50

    def _start_member(self, node, extra_settings=None):
        self._start(node, {"kvcm.meta_replication.peer_endpoint": "",
                           "kvcm.meta_replication.members": ",".join(f"127.0.0.1:{p[0]}" for p in self.ports),
                           "kvcm.meta_replication.local_slot": node,
                           "kvcm.meta_replication.worker_count": self.node_count - 1,
                           **(extra_settings or {})})

    def _boot_group(self):
        self._start_member(0)
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        for node in range(1, self.node_count):
            self._start_member(node)
        for node in range(1, self.node_count):
            self._wait_readable_standby(node)

    def _wait_leader(self):
        def elect():
            leaders = [node for node in self.processes if self._post(node, "checkHealth")["is_leader"]]
            self.assertLessEqual(len(leaders), 1, leaders)
            return leaders

        leader, = self._wait(elect)
        return leader

    def _write_replicated(self, leader, key):
        expected = self._write(leader, key)
        for node in self.processes:
            if node != leader:
                self._wait(lambda: self._query(node, key).get("locations") == expected)
        return expected

    def _verify_group(self, leader, key, expected):
        self.assertEqual(expected, self._query(leader, key).get("locations"))
        for node in self.processes:
            if node != leader:
                self._wait_readable_standby(node)
                self._wait(lambda: self._query(node, key).get("locations") == expected)
        self.assertEqual(leader, self._wait_leader())
        return self._write_replicated(leader, key + 1)

    def _exercise_switch(self, planned):
        self._boot_group()
        expected = self._write_replicated(0, self.KEY)
        if planned:
            result = self._post(0, "leaderDemote")
            self.assertEqual("OK", self._status(result), result)
            self._assert_write_rejected(0, self.KEY + 1)
        else:
            original = self.processes.pop(0)
            original.kill()
            original.wait(timeout=10)

        leader = self._wait_leader()
        self.assertNotEqual(0, leader)
        if not planned:
            self._start_member(0)
        self._verify_group(leader, self.KEY, expected)
        return leader


class SingleStandbyMembersTest(MultiStandbyReplicationTestBase):
    node_count = 2

    def test_single_standby_with_explicit_members(self):
        self._exercise_switch(planned=False)


class TwoStandbyReplicationTest(MultiStandbyReplicationTestBase):
    node_count = 3

    def test_two_readable_standbys_and_failover(self):
        self._exercise_switch(planned=False)


class MultiStandbyReplicationTest(MultiStandbyReplicationTestBase):
    node_count = 4

    def test_three_readable_standbys_and_full_process_failover(self):
        self._exercise_switch(planned=False)

    def test_planned_switch_preserves_the_replication_barrier(self):
        self._exercise_switch(planned=True)

    def test_more_advanced_hot_standby_has_priority_when_the_lease_expires(self):
        self._boot_group()
        self._write_replicated(0, self.KEY)
        lagging = self.processes[1]
        lagging.send_signal(signal.SIGSTOP)
        try:
            _, status = os.waitpid(lagging.pid, os.WUNTRACED)
            self.assertTrue(os.WIFSTOPPED(status))
            latest = self._write(0, self.KEY + 1)
            for node in (2, 3):
                self._wait(lambda: self._query(node, self.KEY + 1).get("locations") == latest)
            original = self.processes.pop(0)
            original.kill()
            original.wait(timeout=5)
        finally:
            lagging.send_signal(signal.SIGCONT)
        leader = self._wait_leader()
        self.assertIn(leader, (2, 3))
        self._verify_group(leader, self.KEY + 1, latest)

    def test_second_failover_before_new_primary_registers_a_standby(self):
        self._exercise_second_failover(staggered=False)

    def test_second_failover_prefers_the_most_advanced_remaining_hot_copy(self):
        self._exercise_second_failover(staggered=True)

    def _exercise_second_failover(self, *, staggered):
        self._boot_group()
        expected = self._write_replicated(0, self.KEY)
        ready_key, = self.redis.keys("kvcm_epoch:*:kvcm_replication-it_lock:*.ready")
        initial = self.redis.hgetall(ready_key)
        for node in (1, 2, 3):
            self.assertTrue(initial[f"slot:{node}"])

        def crash(node):
            process = self.processes.pop(node)
            process.kill()
            self.assertEqual(-signal.SIGKILL, process.wait(timeout=5))

        def pause(node):
            process = self.processes[node]
            process.send_signal(signal.SIGSTOP)
            _, status = os.waitpid(process.pid, os.WUNTRACED)
            self.assertTrue(os.WIFSTOPPED(status))

        # Freeze D, then C, so neither can register with B before its crash.
        try:
            pause(3)
            if staggered:
                on_c = self._write(0, self.KEY + 1)
                for node in (1, 2):
                    self._wait(lambda: self._query(node, self.KEY + 1).get("locations") == on_c)
            pause(2)
            if staggered:
                only_on_b = self._write(0, self.KEY + 2)
                self._wait(lambda: self._query(1, self.KEY + 2).get("locations") == only_on_b)
            crash(0)
            self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")
            second = self.redis.hgetall(ready_key)
            self.assertEqual("1", second["primary_slot"])
            self.assertGreater(int(second["epoch"]), int(initial["epoch"]))
            for node in range(self.node_count):
                self.assertFalse(second.get(f"slot:{node}"))
            crash(1)
        finally:
            for node in (2, 3):
                self.processes[node].send_signal(signal.SIGCONT)

        leader = self._wait_leader()
        third = self.redis.hgetall(ready_key)
        self.assertEqual(str(leader), third["primary_slot"])
        self.assertGreater(int(third["epoch"]), int(second["epoch"]))
        self.assertEqual(expected, self._query(leader, self.KEY)["locations"])
        if staggered:
            self.assertEqual(2, leader)
            self.assertEqual(on_c, self._query(leader, self.KEY + 1)["locations"])
            missing = self._query(leader, self.KEY + 2)
            self.assertEqual("OK", self._status(missing), missing)
            self.assertFalse(missing.get("locations"), missing)
        fresh = self._write(leader, self.KEY + 3)
        for node in (0, 1):
            self._start_member(node)
        self._verify_group(leader, self.KEY + 3, fresh)

    def test_all_processes_restart_with_disks_after_handoff(self):
        leader = self._exercise_switch(planned=True)
        key = self.KEY + 1
        expected = self._query(leader, key)["locations"]
        for node in self.processes:
            if node != leader:
                self._wait(lambda: self._progress(leader, peer_slot=node))
        epoch = self._wait(lambda: self._node_values(leader).get("serving_epoch"))

        for process in self.processes.values():
            process.kill()
        for process in self.processes.values():
            process.wait(timeout=5)
        self.processes.clear()
        for node in range(self.node_count):
            self._start_member(node)

        recovered = self._wait_leader()
        self._wait(lambda: self._node_values(recovered).get("serving_epoch", 0) > epoch)
        self._verify_group(recovered, key, expected)


class FourStandbyReplicationTest(MultiStandbyReplicationTestBase):
    node_count = 5

    def test_four_readable_standbys_and_planned_handoff(self):
        self._exercise_switch(planned=True)


class FiveStandbyReplicationTest(MultiStandbyReplicationTestBase):
    node_count = 6

    def test_five_readable_standbys_and_repeated_handoffs(self):
        self._boot_group()
        leader = 0
        expected = self._write_replicated(leader, self.KEY)
        for offset in range(8):
            previous = leader
            result = self._post(previous, "leaderDemote")
            self.assertEqual("OK", self._status(result), result)
            leader = self._wait_leader()
            self.assertNotEqual(previous, leader)
            expected = self._verify_group(leader, self.KEY + offset, expected)


if __name__ == "__main__":
    ServerReplicationTestBase.master_binary, ServerReplicationTestBase.probe_binary = [
        os.path.abspath(sys.argv.pop(1)) for _ in range(2)]
    unittest.main()
