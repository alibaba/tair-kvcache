"""Two actual metadata processes replicate an HTTP write into separate local RocksDBs."""

import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import unittest
import urllib.request

from integration_test.testlib.redis_server import RedisServer
from integration_test.testlib.test_base import TestBase


class ServerReplicationTestBase(TestBase, unittest.TestCase):
    INSTANCE = "replication-instance"
    GROUP = "replication-group"
    KEY = 9001
    lease_ms = 5000
    loop_interval_ms = 100
    bootstrap_from_startup = False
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
        self.addCleanup(self._stop_all)
        self.listeners = []
        self.addCleanup(lambda: [listener.close() for listener in self.listeners])
        for _ in range(6):
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            self.listeners.append(listener)
        self.ports = [[listener.getsockname()[1] for listener in self.listeners[i:i + 3]] for i in (0, 3)]
        self.uri = self.redis.uri + "?cluster_name=replication-it&timeout_ms=500"
        self.replica_uris = [self._rocks_uri(self.root / f"replica-{i}") for i in (0, 1)]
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
        for listener in self.listeners[node * 3:node * 3 + 3]:
            listener.close()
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

    def _replication_values(self, node=1):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.ports[node][2]}/metrics", timeout=3) as response:
            text = response.read().decode()
        values = {}
        for line in text.splitlines():
            if f'instance_id="{self.INSTANCE}"' not in line:
                continue
            match = re.match(r"\w*meta_replication_(\w+)\{[^}]*\}\s+(\S+)", line)
            if match:
                values[match[1]] = float(match[2])
        return values

    def _progress(self):
        values = self._replication_values()
        p = values.get("published_records", 0)
        return int(p) if p >= 2 and p == values.get(
            "replica_memory_records") == values.get("replica_durable_records") else 0


class ServerReplicationTest(ServerReplicationTestBase):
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


if __name__ == "__main__":
    ServerReplicationTestBase.master_binary, ServerReplicationTestBase.probe_binary = [
        os.path.abspath(sys.argv.pop(1)) for _ in range(2)]
    unittest.main()
