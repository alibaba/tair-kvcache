import json
import logging
import os
import subprocess
import time
import unittest
import urllib.request

from integration_test.redis_coordination.redis_fault_proxy import RedisFaultProxy
from integration_test.testlib.redis_server import RedisServer
from integration_test.testlib.test_base import TestBase


class SeedReplyProxy(RedisFaultProxy):
    """Disconnect after Redis confirms the selected conditional write."""

    def __init__(self, port, stage):
        super().__init__(port)
        self.stage = stage

    def _observe_reply(self, connection, args, reply, value):
        if args[0].upper() == b"EVAL" and reply == b":1\r\n":
            # Marker EVALs carry the new state as their penultimate argument.
            stage = args[-2] if args[2] == b"1" else args[3].split(b":")[-1]
            if stage == self.stage:
                self.fault_request = tuple(args)
                self.fault_entered.set()
                self.disconnect()
                return "drop"
        return None


class RedisLeaderRecoveryTest(TestBase, unittest.TestCase):
    CLUSTER = "redis_leader_recovery"
    LEASE_MS = 2500

    def setUp(self):
        logging.basicConfig(level=logging.INFO)
        self.clean_workdir()
        self.owners = {}
        self.redis = RedisServer(self.get_workdir())
        self.addCleanup(self.redis.stop)
        self.redis.start()
        self.proxy = RedisFaultProxy(self.redis.port)
        self.addCleanup(self.proxy.stop)
        self.proxy.start()
        self.prepare_test_resource(2, work_dir=self.get_workdir())
        # Always release held replies before stopping workers, including on an
        # assertion failure, so cleanup cannot strand a coordination RPC.
        self.addCleanup(self.stop_worker)
        self.addCleanup(self.proxy.restore)

    def _start(self, worker_id, through_proxy=True, registry=False, registry_proxy=None, seed=None):
        uri = self.proxy.uri if through_proxy else self.redis.uri
        uri += f"?cluster_name={self.CLUSTER}&timeout_ms=100&retry_count=3&client_max_pool_size=2"
        backend = registry_proxy or self.redis
        self.assertTrue(self.worker_manager.start_worker(worker_id, **{
            **({"kvcm.registry_storage.uri": f"'{backend.uri}?cluster_name={self.CLUSTER}'"} if registry else {}),
            **({"kvcm.startup_config": seed} if seed else {}),
            "kvcm.coordination.uri": "'" + uri + "'",
            "kvcm.leader_elector.node_id": self.CLUSTER,
            **({"kvcm.leader_elector.lease_ms": self.LEASE_MS} if self.LEASE_MS is not None else {}),
            "kvcm.leader_elector.loop_interval_ms": 100,
        }))
        self._wait(lambda: self._status(self._post(worker_id, "checkHealth")) == "OK")
        owner = self._post(worker_id, "getManagerClusterInfo")["self_node_id"]
        self.assertRegex(owner, rf"^{self.CLUSTER}_[a-z0-9]{{16}}$")
        self.assertNotIn(owner, self.owners.values())
        self.owners[worker_id] = owner
        if through_proxy:
            # CoordinationRedisBackend.Init loads all scripts before serving.
            missing = {"renew", "unlock"} - self.proxy.loaded_script_kinds
            self.assertFalse(
                missing,
                f"Missing or unrecognized Redis coordination Lua script markers: {sorted(missing)}",
            )

    def _post(self, worker_id, endpoint, data=None, meta=False):
        worker = self.worker_manager.get_worker(worker_id)
        port = worker.env.http_port if meta else worker.env.admin_http_port
        body = dict(data or {}, trace_id="redis_fault_" + endpoint)
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/{endpoint}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            return json.loads(response.read())

    @staticmethod
    def _status(response):
        return response.get("header", {}).get("status", {}).get("code")

    def _wait(self, predicate, timeout=15):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            try:
                last = predicate()
                if last:
                    return last
            except (OSError, ValueError) as error:
                last = str(error)
            time.sleep(0.05)
        self.fail(f"condition did not become true; last result={last}")

    def _wait_ready(self, worker_id):
        def ready():
            health = self._post(worker_id, "checkHealth")
            return (health.get("is_leader") is True
                    and self._status(self._post(worker_id, "listStorage")) == "OK"
                    and self._status(self._report_event(worker_id)) == "OK")
        self._wait(ready)
        self.assertEqual(self._node(worker_id), self.redis.command("GET", self._lock_key()))
        self.assertGreater(self.redis.command("PTTL", self._lock_key()), 0)

    def _wait_closed(self, worker_id):
        self._wait(lambda: self._status(self._post(worker_id, "listStorage")) == "SERVER_NOT_LEADER")
        self.assertFalse(self._post(worker_id, "checkHealth").get("is_leader", False))
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._report_event(worker_id)))
        # Both discovery and health remain usable after the business gates close.
        self.assertEqual("OK", self._status(self._post(worker_id, "getClusterInfo", meta=True)))

    def _report_event(self, worker_id):
        # An empty event batch needs no registered instance or storage backend,
        # but exercises the actual MetaService leader-only request guard.
        return self._post(worker_id, "reportEvent", {
            "instance_id": "redis_fault_probe",
            "host_ip_port": "127.0.0.1:12345",
            "events": [],
        }, meta=True)

    def _assert_single_serving_node(self, expected):
        serving = [worker_id for worker_id in (0, 1)
                   if self._status(self._post(worker_id, "listStorage")) == "OK"]
        self.assertEqual([expected], serving)

    def _log(self, worker_id=0):
        path = os.path.join(self.worker_manager.get_worker(worker_id).env.workdir,
                            "logs", "kv_cache_manager.log")
        with open(path) as log:
            return log.read()

    def _recoveries(self, worker_id=0):
        return self._log(worker_id).count("Server promoted to leader, starting recover")

    def _node(self, worker_id):
        return self.owners[worker_id]

    def _lock_key(self):
        return f"kvcm_{self.CLUSTER}_lock:_TAIR_KVCM_LEADER_KEY"

    def test_legacy_owner_and_restart_with_the_same_prefix(self):
        prefix = f"kvcm_{self.CLUSTER}_kv:_TAIR_KVCM_NODE_INFO_"
        old = json.dumps({"node_id": self.CLUSTER, "host": "127.0.0.1", "admin_http_port": 43210})
        self.redis.command("SET", prefix + self.CLUSTER, old)
        self.redis.command("SET", self._lock_key(), self.CLUSTER, "PX", 30000)
        self._start(0, through_proxy=False, registry=True)
        self._wait_closed(0)
        self._wait(lambda: self._post(0, "getManagerClusterInfo").get("leader_node_id") == self.CLUSTER)
        endpoint = self._post(0, "getManagerClusterInfo")["leader_endpoint"]
        self.assertEqual(self.CLUSTER, endpoint["node_id"])
        self.assertEqual(43210, endpoint["admin_http_port"])
        self.redis.command("PEXPIRE", self._lock_key(), 1)
        self._wait_ready(0)
        first = self._node(0)
        self.worker_manager.stop_worker(0)
        self._start(0, through_proxy=False, registry=True)
        self._wait_ready(0)
        self.assertNotEqual(first, self._node(0))
        self.assertEqual(old, self.redis.command("GET", prefix + self.CLUSTER))
        self.assertEqual(-1, self.redis.command("PTTL", prefix + first))
        self._start(1, through_proxy=False, registry=True)
        self._wait(lambda: self._post(1, "getManagerClusterInfo").get("leader_node_id") == self._node(0))
        current = self._post(1, "getManagerClusterInfo")["leader_endpoint"]
        self.assertEqual(self._node(0), current["node_id"])
        self.assertEqual(self.worker_manager.get_worker(0).env.admin_http_port, current["admin_http_port"])
        self._assert_single_serving_node(0)

    def test_default_lease_and_explicit_short_lease(self):
        self.LEASE_MS = None
        self._start(0, through_proxy=False, registry=True)
        self._wait_ready(0)
        self.assertGreater(self.redis.command("PTTL", self._lock_key()), 20000)
        self.assertIn("lease_ms=[30000]", self._log())
        self.LEASE_MS = 10000
        self._start(1, through_proxy=False, registry=True)
        self.assertIn("lease_ms=[10000]", self._log(1))
        self._assert_single_serving_node(0)

    def test_invalid_registry_releases_lock_and_recovers_after_repair(self):
        prefix = f"kvcache_registry:{self.CLUSTER}:"
        self.redis.command("HSET", prefix + "instance", "missing", "missing")
        self._start(0, registry=True)
        self._wait(lambda: "registry_manager recover failed" in self._log())
        self._wait_closed(0)
        for meta in (True, False):
            reply = self._post(0, "registerInstance", self._registration("new"), meta=meta)
            self.assertEqual("SERVER_NOT_LEADER", self._status(reply), reply)
        self.assertFalse(self.redis.command("HEXISTS", prefix + "instance", "new"))
        self.assertEqual(self._log().count("registry manager init success, storage uri["), 1)
        self.assertNotIn("registry manager do recover once done", self._log())
        self._wait(lambda: not self.redis.command("GET", self._lock_key()))
        self.redis.command("HSET", prefix + "account", "broken", "invalid")
        self.redis.command("HDEL", prefix + "instance", "missing")
        self._start(1, through_proxy=False, registry=True)
        self._wait(lambda: "registry_manager recover failed" in self._log(1))
        self._wait_closed(1)
        self._wait(lambda: not self.redis.command("GET", self._lock_key()))
        self.assertFalse(self.redis.hgetall(prefix + "storage"))
        self.redis.command("HDEL", prefix + "account", "broken")
        owner = self._wait(lambda: self.redis.command("GET", self._lock_key()))
        leader = [self._node(i) for i in (0, 1)].index(owner)
        self._wait_ready(leader)
        self._assert_single_serving_node(leader)
        self.assertIn("registry manager do recover once done", self._log(leader))
        self.assertTrue(self.redis.hgetall(prefix + "storage"))

    def test_corrupt_marker_blocks_until_repaired_even_on_empty_registry(self):
        marker = "kvcm_bootstrap:" + self.CLUSTER
        self.redis.command("HSET", marker, "complete", "bad")
        self._start(0, registry=True, seed="/missing/legacy.json")
        self._wait(lambda: "Invalid registry startup marker" in self._log())
        self._wait_closed(0)
        self._wait(lambda: not self.redis.command("GET", self._lock_key()))
        self.redis.command("HSET", marker, "complete", "1")
        self._wait_ready(0)
        prefix = f"kvcache_registry:{self.CLUSTER}:"
        self.assertFalse(self.redis.hgetall(prefix + "storage"))
        self.assertFalse(self.redis.hgetall(prefix + "instance_group"))

    def _check_seed_takeover(self, stage):
        relay = SeedReplyProxy(self.redis.port, stage)
        relay.start()
        self.addCleanup(relay.stop)
        self._start(0, registry=True, registry_proxy=relay)
        self.assertTrue(relay.fault_entered.wait(5), stage)
        self._wait_closed(0)
        self._wait(lambda: "registry_manager recover failed" in self._log())
        self.assertRegex(self._log(), r"registry_manager recover failed node=\[.*\] ec=\d+")
        marker = "kvcm_bootstrap:" + self.CLUSTER
        self.assertEqual({"complete" if stage == b"complete" else "pending"}, set(self.redis.hgetall(marker)))
        self._start(1, through_proxy=False, registry=True, seed="/missing/standby.json")
        self._wait_ready(1)
        self._assert_single_serving_node(1)
        self.assertEqual({"complete": "1"}, self.redis.hgetall(marker))
        prefix = f"kvcache_registry:{self.CLUSTER}:"
        self.assertEqual({"nfs_01"}, set(self.redis.hgetall(prefix + "storage")))
        self.assertEqual({"default"}, set(self.redis.hgetall(prefix + "instance_group")))

    def test_lost_pending_reply(self):
        self._check_seed_takeover(b"pending")

    def test_lost_storage_reply(self):
        self._check_seed_takeover(b"storage")

    def test_lost_group_reply(self):
        self._check_seed_takeover(b"instance_group")

    def test_lost_complete_reply(self):
        self._check_seed_takeover(b"complete")

    def test_unavailable_storage_keeps_admin_and_healthy_storage_online(self):
        key = f"kvcache_registry:{self.CLUSTER}:storage"
        path = os.path.abspath(os.path.join(self.get_workdir(), "blocked-root"))
        with open(path, "w"):
            pass
        config = json.dumps({"type": "dummy", "global_unique_name": "offline", "is_available": True,
                             "storage_spec": {"root_path": path, "key_count_per_file": 1}})
        healthy = json.loads(config)
        healthy["global_unique_name"] = "healthy"
        healthy["storage_spec"]["root_path"] = path + "-healthy"
        self.redis.command("HSET", key, "healthy", json.dumps(healthy))
        self.redis.command("HSET", key, "offline", config)
        self._start(0, registry=True)
        self._wait_ready(0)
        rows = self._post(0, "listStorage")["storage"]
        self.assertEqual({"offline", "healthy"}, {s["global_unique_name"] for s in rows})
        self.assertTrue(os.path.isdir(path + "-healthy"))
        self.assertEqual(config, self.redis.hgetall(key)["offline"])
        self.assertEqual("OK", self._status(self._post(0, "disableStorage", {"storage_unique_name": "offline"})))
        os.unlink(path)
        self._wait(lambda: os.path.isdir(path))
        self.assertFalse(json.loads(self.redis.hgetall(key)["offline"])["is_available"])
        self._wait_ready(0)
        self._start(1, through_proxy=False, registry=True)
        self.proxy.disconnect()
        self._wait_ready(1)
        self._assert_single_serving_node(1)
        self.assertFalse(json.loads(self.redis.hgetall(key)["offline"])["is_available"])
        self.assertEqual("OK", self._status(self._post(1, "enableStorage", {"storage_unique_name": "offline"})))
        self.assertTrue(json.loads(self.redis.hgetall(key)["offline"])["is_available"])

    @staticmethod
    def _registration(instance, group="default"):
        return {
            "instance_id": instance, "instance_group": group, "block_size": 128,
            "model_deployment": {"model_name": "idle", "dtype": "FP8", "tp_size": 1, "dp_size": 1, "pp_size": 1},
            "location_spec_infos": [{"name": "tp0", "size": 1024}],
        }

    def test_idle_reclaim_only_leader_discovery_renews_and_demotion_restarts_window(self):
        for worker in (0, 1):
            self._start(worker, through_proxy=False, registry=True)
            self._wait_ready(0)

        def call(worker, method, body, meta=False):
            result = self._post(worker, method, body, meta)
            self.assertEqual("OK", self._status(result), result)
            return result

        call(0, "addStorage", {"storage": {
            "global_unique_name": "idle_nfs", "nfs": {"root_path": self.get_workdir() + "/"},
            "check_storage_available_when_open": False,
        }})
        timeout = 3
        call(0, "createInstanceGroup", {"instance_group": {
            "name": "idle", "storage_candidates": ["idle_nfs"], "global_quota_group_name": "idle",
            "max_instance_count": 8, "version": 1, "empty_instance_idle_timeout_seconds": timeout,
            "quota": {"capacity": 1048576, "quota_config": [{"storage_type": 4, "capacity": 1048576}]},
            "cache_config": {
                "reclaim_strategy": {"storage_unique_name": "idle_nfs", "reclaim_policy": 1,
                                     "trigger_strategy": {"used_percentage": 0.8}},
                "data_storage_strategy": 2,
                "meta_indexer_config": {"max_key_count": 128, "mutex_shard_num": 16,
                                        "meta_storage_backend_config": {
                                            "storage_type": "redis", "storage_uri": self.redis.uri}},
            },
        }})

        def register(worker, instance):
            call(worker, "registerInstance", self._registration(instance, "idle"), meta=True)

        def info(instance):
            key = f"kvcache_registry:{self.CLUSTER}:{instance}"
            return json.loads(self.redis.command("HGET", key, instance) or "{}")

        self._wait(lambda: call(1, "getClusterInfo", {}, meta=True).get("leader_endpoint"))
        register(0, "silent")
        register(0, "follower_only")
        register(0, "active")
        directory = f"kvcache_registry:{self.CLUSTER}:instance"
        old = info("active")
        self.assertEqual("serving", old["state"])
        self.assertEqual("active", self.redis.command("HGET", directory, "active"))

        def discover():
            call(0, "getClusterInfo", {}, meta=True)
            call(0, "getClusterInfo", {"instance_id": "active"}, meta=True)
            result = call(1, "getClusterInfo", {"instance_id": "follower_only"}, meta=True)
            self.assertEqual(self._node(0), result["leader_node_id"])
            self.assertTrue(result.get("leader_endpoint"))
            return not info("silent") and not info("follower_only")

        self._wait(discover)
        self.assertEqual(old, info("active"))
        call(0, "updateLeaderElectorConfig", {"campaign_delay_time_ms": 10000})
        demoted = time.monotonic()
        call(0, "leaderDemote", {})
        self._wait_ready(1)
        self.assertEqual(old, info("active"))
        self.assertEqual("active", self.redis.command("HGET", directory, "active"))
        self._wait(lambda: call(0, "getClusterInfo", {}, meta=True).get("leader_node_id") == self._node(1))

        def discover_from_old_leader():
            result = call(0, "getClusterInfo", {"instance_id": "active"}, meta=True)
            self.assertEqual(self._node(1), result["leader_node_id"])
            return not info("active")

        self._wait(discover_from_old_leader)
        self.assertGreaterEqual(time.monotonic() - demoted, timeout)
        self.assertFalse(self.redis.command("EXISTS", "kvcache:instance_active:metadata"))
        self._wait(lambda: not self.redis.command("HEXISTS", directory, "active"))
        call(0, "getClusterInfo", {"instance_id": "active"}, meta=True)
        register(1, "active")
        self.assertEqual(old, info("active"))

        # Model a second instance whose deletion was marked just before the crash.
        register(1, "pending")
        pending = dict(info("pending"), state="deleting", idle_removal_id="resume")
        self.redis.command("HSET", f"kvcache_registry:{self.CLUSTER}:pending", "pending", json.dumps(pending))
        self.worker_manager.stop_worker(1, force=True)
        self._wait_ready(0)
        self.assertEqual(old, info("active"))
        self._wait(lambda: not self.redis.command("HEXISTS", directory, "pending"))
        self.assertFalse(info("pending"))
        self._wait(lambda: not info("active"))

    def test_external_lock_deletion_during_recovery_waits_for_cleanup_before_reacquiring(self):
        # The driver blocks lifecycle callbacks while using real Redis Lua and
        # an independent DEL connection. No production recovery hook is needed.
        driver = os.path.abspath(os.path.join(os.path.dirname(__file__), "leader_lock_deletion_test_driver"))
        env = dict(os.environ, KVCM_TEST_REDIS_URI=self.redis.uri + "?cluster_name=external_deletion")
        result = subprocess.run([driver], cwd=self.get_workdir(), env=env,
                                capture_output=True, text=True, timeout=45)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_single_node_recovers_after_repeated_external_lock_deletion(self):
        self._start(0)
        self._wait_ready(0)
        recoveries = self._recoveries()
        self.assertEqual("OK", self._status(self._post(0, "updateLeaderElectorConfig", {
            "campaign_delay_time_ms": 0,
        })))
        deletions = 0

        def delete_lock():
            nonlocal deletions
            # Count actual deletions rather than repeated DELs of an absent key.
            deletions += self.redis.command("DEL", self._lock_key())
            return deletions >= 10

        self._wait(delete_lock)
        # Injection is now stopped. The key can reappear only after a new
        # acquisition, so an old open gate cannot make this check pass early.
        self._wait(lambda: self.redis.command("GET", self._lock_key()) == self._node(0))
        self._wait_ready(0)
        self.assertGreater(self._recoveries(), recoveries)
        self.assertIn("Server cleanup completed", self._log())
        # Readiness must survive subsequent successful renewal cycles too.
        for _ in range(3):
            expiration = int(self._post(0, "getManagerClusterInfo")["self_leader_expiration_time"])
            self._wait(lambda: int(self._post(0, "getManagerClusterInfo")["self_leader_expiration_time"]) > expiration)
            self._wait_ready(0)

    def test_single_node_recovers_after_repeated_connection_loss(self):
        self._start(0)
        self._wait_ready(0)
        for round_id in range(2):
            recoveries = self._recoveries()
            self.proxy.disconnect()
            self._wait_closed(0)
            self._wait(lambda: self.redis.command("GET", self._lock_key()) is None)
            self.proxy.restore()
            self._wait_ready(0)
            self.assertEqual(recoveries + 1, self._recoveries(), f"round={round_id}")
        self.assertEqual(2, self._log().count("Server cleanup completed"))

    def test_partitioned_leader_yields_to_connected_follower(self):
        self._start(0)
        self._wait_ready(0)
        self._start(1, through_proxy=False)
        recoveries = self._recoveries()
        self.proxy.disconnect()
        self._wait_closed(0)
        self._wait_ready(1)
        self.proxy.restore()
        # Wait until the formerly isolated node has observed the new holder.
        self._wait(lambda: self._post(0, "getManagerClusterInfo").get("leader_node_id") == self._node(1))
        self._assert_single_serving_node(1)
        self.assertEqual(recoveries, self._recoveries())

    def test_lost_successful_renew_reply_is_retried_within_same_lease(self):
        self._start(0)
        self._wait_ready(0)
        recoveries = self._recoveries()
        expiration = int(self._post(0, "getManagerClusterInfo")["self_leader_expiration_time"])
        self.proxy.arm_renew_reply("drop")
        self.assertTrue(self.proxy.fault_entered.wait(timeout=5))
        self.assertTrue(self.proxy.reply_replayed.wait(timeout=5))
        self.assertNotEqual(self.proxy.fault_connection, self.proxy.replay_connection)
        self._wait(lambda: "pipeline fail, connection not ok, try count[0]" in self._log())
        self._wait(lambda: int(self._post(0, "getManagerClusterInfo")["self_leader_expiration_time"]) > expiration)
        self._wait_ready(0)
        self.assertEqual(recoveries, self._recoveries())
        self.assertNotIn("renew lock failed", self._log())
        self.assertNotIn("Server cleanup completed", self._log())

    def test_late_successful_renew_reply_cannot_revive_old_leader_or_delete_new_lock(self):
        self._start(0)
        self._wait_ready(0)
        self._start(1, through_proxy=False)
        self.proxy.arm_renew_reply("hold")
        self.assertTrue(self.proxy.fault_entered.wait(timeout=5))
        self._wait_closed(0)
        self._wait_ready(1)
        self._wait(lambda: "Server cleanup completed" in self._log())
        self.proxy.restore()
        # This is the old renewal's compensating Unlock, executed by real Lua.
        self.assertTrue(self.proxy.unlock_mismatch.wait(timeout=5))
        self.assertEqual(self._node(1), self.redis.command("GET", self._lock_key()))
        self._assert_single_serving_node(1)

        self.assertEqual("OK", self._status(self._post(1, "updateLeaderElectorConfig", {
            "campaign_delay_time_ms": 10000,
        })))
        self.assertEqual("OK", self._status(self._post(1, "leaderDemote")))
        self._wait_ready(0)
        self._assert_single_serving_node(0)
        self.assertEqual(2, self._recoveries())

    def test_redis_restart_reloads_scripts_and_recovers_business_gate(self):
        self._start(0)
        self._wait_ready(0)
        recoveries = self._recoveries()
        original_pid = self.redis.process.pid
        self.redis.stop()
        self._wait_closed(0)
        self._wait(lambda: "Server cleanup completed" in self._log())
        self.redis.start()
        self.assertNotEqual(original_pid, self.redis.process.pid)
        self._wait_ready(0)
        self.assertGreater(self.proxy.noscript_count, 0)
        self.assertEqual(recoveries + 1, self._recoveries())
        self.assertIn("Script not loaded in Redis, reloading", self._log())


if __name__ == "__main__":
    unittest.main()
