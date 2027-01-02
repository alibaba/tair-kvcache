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
from unittest.mock import patch

from integration_test.meta_replication.server_replication_test import MultiStandbyReplicationTestBase
from integration_test.meta_replication.tcp_relay import TcpRelay
from integration_test.testlib.ranged_port_util import RangedPortUtil


class ServerNacosFailoverTest(MultiStandbyReplicationTestBase):
    lease_ms = 30000
    loop_interval_ms = 100
    RETIRED_INSTANCE = "replication-instance-retired"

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
        self.nacos = f"http://{endpoint}/nacos"
        self.nacos_group = group
        self.tenant = "" if namespace == "public" else namespace
        self.root = Path(tempfile.mkdtemp(prefix="kvcm-ha-", dir=os.environ.get("TEST_TMPDIR"))).resolve()
        print(f"Nacos group={group}, logs={self.root}", flush=True)
        self.processes = {}
        self.port_holders = []
        self.ports = []
        self.replica_uris = []
        self._seed_registry(from_startup=True)

    def _nacos_get(self, key):
        query = urllib.parse.urlencode({"show": "all", "group": self.nacos_group, "tenant": self.tenant,
                                        "dataId": "kvcm-8-failover-" + key})
        with urllib.request.urlopen(f"{self.nacos}/v1/cs/configs?{query}", timeout=3) as response:
            return json.load(response)

    def _nacos_cas(self, key, content, md5="0" * 32):
        data = urllib.parse.urlencode({"group": self.nacos_group, "namespaceId": self.tenant, "type": "text",
                                       "dataId": "kvcm-8-failover-" + key, "content": content})
        request = urllib.request.Request(f"{self.nacos}/v2/cs/config", data=data.encode(), headers={"casMd5": md5})
        with urllib.request.urlopen(request, timeout=3) as response:
            result = json.load(response)
        self.assertEqual(0, result["code"], result)
        self.assertIs(result["data"], True, result)

    @staticmethod
    def _bucket_key(key):
        # RegistryNacosBackend v1 co-locates each instance's index and detail.
        value = 2166136261
        for byte in key.encode():
            value = ((value ^ byte) * 16777619) & 0xffffffff
        return f"registry-v1-{value % 16}"

    def _seed_instances(self, *extra):
        # All instances must be present before the first replication history starts.
        seed = json.loads(self.startup.read_text())
        tables = {f"registry-v1-{slot}": {} for slot in range(16)}
        storage = seed["storage_config"]
        tables[self._bucket_key("storage")]["storage"] = {storage["global_unique_name"]: json.dumps(storage)}
        tables[self._bucket_key("instance_group")]["instance_group"] = {self.GROUP: json.dumps(seed["instance_group"])}
        for name in (self.INSTANCE, self.RETIRED_INSTANCE, *extra):
            table = tables[self._bucket_key(name)]
            table.setdefault("instance", {})[name] = name
            table[name] = {name: json.dumps(dict(seed["bootstrap_instance"], instance_id=name))}
        for key, table in tables.items():
            self._nacos_cas(key, json.dumps({"writer": "", "revision": uuid.uuid4().hex, "table": table}))
        self._nacos_cas("registry-layout", "v1-16")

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
        # NacosConfigClient escapes "/" in the lock for the column-0 replication group.
        lease = json.loads(self._nacos_get("lease-_TAIR_KVCM_LEADER_KEY.2fcolumn-0")["content"])
        self.assertEqual(self.lease_ms, lease["ttl_ms"])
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

    def test_single_peer_registration_after_takeover_and_removal(self):
        self.lease_ms = 10000
        self.single_peer = True
        initial = self._boot(2)
        self._crash(0)
        self._expect_promotion(1, {self.KEY: initial})
        self._start_member(0)
        self._wait_readable_standby(0)
        self.assertEqual(initial, self._query(0, self.KEY).get("locations"))
        before = self._wait(lambda: self._node_values(0).get("recovery_attempts_total"))
        seed = json.loads(self.startup.read_text())["bootstrap_instance"]

        def register(name, key):
            registration = {
                "instance_group": self.GROUP, "instance_id": name, "block_size": seed["block_size"],
                "location_spec_infos": seed["location_spec_infos"], "model_deployment": seed["model_deployment"],
            }
            result = self._post(1, "registerInstance", registration, meta=True)
            self.assertEqual("OK", self._status(result), result)
            with patch.object(self, "INSTANCE", name):
                return self._write_replicated(1, key)

        register(self.RETIRED_INSTANCE, self.KEY + 1)
        result = self._post(1, "removeInstance", {"instance_group": self.GROUP, "instance_id": self.RETIRED_INSTANCE})
        self.assertEqual("OK", self._status(result), result)
        fresh = register("fresh", self.KEY + 2)
        self._wait_readable_standby(0)
        self.assertEqual(before, self._node_values(0)["recovery_attempts_total"])
        self._crash(1)
        self._expect_promotion(0, {self.KEY: initial})
        with patch.object(self, "INSTANCE", "fresh"):
            self.assertEqual(fresh, self._query(0, self.KEY + 2).get("locations"))
        with patch.object(self, "INSTANCE", self.RETIRED_INSTANCE):
            self.assertEqual("INSTANCE_NOT_EXIST", self._status(self._query(0, self.KEY + 1)))

    def test_pair_takeover(self):
        initial = self._boot(2)
        standby = self._ready(0)["members"][1]
        self._crash(0)
        self._expect_promotion(1, {self.KEY: initial})
        self.assertEqual(standby["owner"], self._ready(1)["owner"])
        self._write(1, self.KEY + 1)

    def test_short_lease_survives_takeover_and_handoff(self):
        self.lease_ms = 10000
        initial = self._boot(3)
        self._ready(0)
        with self._paused(0):
            leader, = self._wait(lambda: [i for i in (1, 2) if self._post(i, "checkHealth")["is_leader"]])
            self._expect_promotion(leader, {self.KEY: initial})
            self._ready(leader)
        self._assert_write_rejected(0, self.KEY + 1)
        self._wait_readable_standby(0)
        fresh = self._write_replicated(leader, self.KEY + 1)
        self.assertEqual("OK", self._status(self._post(leader, "leaderDemote")))
        successor = self._wait_leader()
        self.assertNotEqual(leader, successor)
        self._expect_promotion(successor, {self.KEY: initial, self.KEY + 1: fresh})
        self._ready(successor)
        self._assert_write_rejected(leader, self.KEY + 2)

    def test_restarted_peer_joins_same_primary_after_retirement(self):
        self._seed_instances()
        initial = self._boot(3)
        removed = self.RETIRED_INSTANCE
        with patch.object(self, "INSTANCE", removed):
            self._write_replicated(0, self.KEY + 1)
        members = self._ready(0)["members"]
        original = members[2]["owner"]
        self.assertTrue(original)
        result = self._post(0, "removeInstance", {"instance_group": self.GROUP, "instance_id": removed})
        self.assertEqual("OK", self._status(result), result)
        # An existing receiver keeps the old stream for takeover, but must stop serving the retired instance.
        with patch.object(self, "INSTANCE", removed):
            self._wait(lambda: self._status(self._query(1, self.KEY + 1)) == "INSTANCE_NOT_EXIST")
            self.assertFalse(self._query(1, self.KEY + 1).get("locations"))
        self._wait_readable_standby(1)
        self.assertEqual(initial, self._query(1, self.KEY).get("locations"))
        self._crash(2)
        while_offline = self._write_replicated(0, self.KEY + 2)
        self._start_member(2)
        self._wait_readable_standby(2)
        self._wait(lambda: self._ready(0)["members"][2]["owner"] not in ("", original))
        recovered = self._ready(0)["members"]
        self.assertEqual(members[1]["copy_id"], recovered[1]["copy_id"])
        for key, expected in ((self.KEY, initial), (self.KEY + 2, while_offline)):
            self.assertEqual(expected, self._query(2, key).get("locations"))
        with patch.object(self, "INSTANCE", removed):
            reply = self._query(2, self.KEY + 1)
            self.assertEqual("INSTANCE_NOT_EXIST", self._status(reply), reply)
            self.assertFalse(reply.get("locations"), reply)
        self._write_replicated(0, self.KEY + 3)

    def test_window_gap_after_retirement_rebuilds_only_the_lagging_peer(self):
        self._seed_instances()
        self._prepare_nodes(3)
        self._start_member(0, {"kvcm.meta_replication.buffer_records": 16})
        self._wait(lambda: self._status(self._post(0, "listStorage")) == "OK")
        for node in (1, 2):
            self._start_member(node)
            self._wait_readable_standby(node)
        self.epoch = self._wait(lambda: self._node_values(0).get("serving_epoch"))
        initial = self._write_replicated(0, self.KEY)
        self._wait(lambda: self._progress(0, peer_slot=2))
        with patch.object(self, "INSTANCE", self.RETIRED_INSTANCE):
            self._write_replicated(0, self.KEY + 1)
        result = self._post(0, "removeInstance", {"instance_group": self.GROUP, "instance_id": self.RETIRED_INSTANCE})
        self.assertEqual("OK", self._status(result), result)
        members = self._ready(0)["members"]
        self._wait(lambda: "recovery_attempts_total" in self._node_values(2))
        attempts = self._node_values(2)["recovery_attempts_total"]
        with self._paused(2):
            # Keep slot 1 caught up while slot 2 falls beyond the retained window.
            for key in range(self.KEY + 2, self.KEY + 18):
                locations = self._write(0, key)
                self._wait(lambda: self._query(1, key).get("locations") == locations)
            self._wait(lambda: self._replication_values(0, peer_slot=2).get("memory_lag_records", 0) > 16)

        self._wait(lambda: self._node_values(2).get("recovery_attempts_total", 0) > attempts)
        self._wait_readable_standby(2)
        recovered = self._ready(0)["members"]
        self.assertEqual(members[1]["copy_id"], recovered[1]["copy_id"])
        self.assertEqual(members[2]["owner"], recovered[2]["owner"])
        self.assertEqual(initial, self._query(2, self.KEY).get("locations"))
        self.assertEqual(locations, self._query(2, self.KEY + 17).get("locations"))
        with patch.object(self, "INSTANCE", self.RETIRED_INSTANCE):
            reply = self._query(2, self.KEY + 1)
            self.assertEqual("INSTANCE_NOT_EXIST", self._status(reply), reply)
            self.assertFalse(reply.get("locations"), reply)
        self._write_replicated(0, self.KEY + 18)

    def test_retirement_history_drains_after_removing_last_instance(self):
        self._seed_instances()
        self._boot(3)
        removed = self.RETIRED_INSTANCE
        with patch.object(self, "INSTANCE", removed):
            self._write_replicated(0, self.KEY + 1)
        seed = json.loads(self.startup.read_text())["bootstrap_instance"]
        registration = {
            "instance_group": self.GROUP, "instance_id": removed, "block_size": seed["block_size"],
            "location_spec_infos": seed["location_spec_infos"], "model_deployment": seed["model_deployment"],
        }

        def marker(name):
            data = json.loads(self._nacos_get(self._bucket_key(name))["content"])
            return data["table"].get("instance", {}).get(name)

        for name in (removed, self.INSTANCE):
            result = self._post(0, "removeInstance", {"instance_group": self.GROUP, "instance_id": name})
            self.assertEqual("OK", self._status(result), result)
            if name == removed:
                time.sleep(5 * self.loop_interval_ms / 1000)
                self.assertEqual(removed + ":retired", marker(removed))
                blocked = self._post(0, "registerInstance", registration, meta=True)
                self.assertIn("previous replica history is still in use", blocked["header"]["status"]["message"])
        self._wait(lambda: all(marker(name) is None for name in (removed, self.INSTANCE)))
        self._wait(lambda: all(not m["owner"] for m in self._ready(0)["members"][1:3]))
        for peer in (1, 2):
            self._wait(lambda: not self._post(peer, "checkHealth")["read_ready"])
        result = self._post(0, "registerInstance", registration, meta=True)
        self.assertEqual("OK", self._status(result), result)
        with patch.object(self, "INSTANCE", removed):
            missing = self._query(0, self.KEY + 1)
            self.assertEqual("OK", self._status(missing), missing)
            self.assertFalse(missing.get("locations"), missing)
            self._write(0, self.KEY + 2)

    def test_retirement_survives_two_failures_before_rebind(self):
        self._check_retirement_failover(rebind=False)

    def test_retirement_rebinds_only_the_surviving_instance(self):
        self._check_retirement_failover(rebind=True)

    def _check_retirement_failover(self, rebind):
        self._seed_instances()
        initial = self._boot(3)
        removed = self.RETIRED_INSTANCE
        with patch.object(self, "INSTANCE", removed):
            self._write_replicated(0, self.KEY + 1)
        original = self._ready(0)["members"][2]["copy_id"]
        self.assertTrue(original)
        expected = {self.KEY: initial}

        def marker():
            row = self._nacos_get(self._bucket_key(removed))
            return json.loads(row["content"])["table"].get("instance", {}).get(removed)

        with self._paused(2):
            result = self._post(0, "removeInstance", {"instance_group": self.GROUP, "instance_id": removed})
            self.assertEqual("OK", self._status(result), result)
            # Let the primary refresh its roster before crashing. Both members still have the old stream.
            time.sleep(5 * self.loop_interval_ms / 1000)
            self.assertEqual(removed + ":retired", marker())
            self._crash(0)
            self._expect_promotion(1, expected)
            self.assertEqual(original, self._ready(1)["fallback"]["members"][2]["copy_id"])
            self.assertEqual(removed + ":retired", marker())
            if not rebind:
                self._crash(1)

        if rebind:
            self._wait(lambda: self._ready(1)["members"][2].get("degraded"))
            self._wait_readable_standby(2)
            self._wait(lambda: marker() is None)
            with patch.object(self, "INSTANCE", removed):
                reply = self._query(2, self.KEY + 1)
                self.assertEqual("INSTANCE_NOT_EXIST", self._status(reply), reply)
                self.assertFalse(reply.get("locations"), reply)
            expected[self.KEY + 2] = self._write_replicated(1, self.KEY + 2)
            self._crash(1)

        self._expect_promotion(2, expected)
        self._wait(lambda: marker() is None)
        result = self._post(2, "listInstanceInfo", {"instance_group_name": self.GROUP})
        self.assertEqual("OK", self._status(result), result)
        self.assertEqual([self.INSTANCE], [info["instance_id"] for info in result["instance_info"]])
        self._write(2, self.KEY + 3)

    def _persist_delete_intent(self, removed):
        key = self._bucket_key(removed)
        # Reproduce BeginRemoveInstance's persisted intent before trimming the old index.
        row = self._nacos_get(key)
        bucket = json.loads(row["content"])
        table = bucket["table"]
        table["instance"][removed] = ""
        info = json.loads(table[removed][removed])
        info["state"] = "deleting"
        table[removed][removed] = json.dumps(info)
        bucket["revision"] = uuid.uuid4().hex
        self._nacos_cas(key, json.dumps(bucket), row["md5"])

    def test_pending_deletion_does_not_mask_a_retired_instance(self):
        pending = "replication-instance-pending"
        self._seed_instances(pending)
        initial = self._boot(2)
        removed = self.RETIRED_INSTANCE
        for name in (removed, pending):
            with patch.object(self, "INSTANCE", name):
                self._write_replicated(0, self.KEY + 1)

        # The receiver observes the retirement and a second unfinished deletion in one refresh.
        with self._paused(1):
            result = self._post(0, "removeInstance", {"instance_group": self.GROUP, "instance_id": removed})
            self.assertEqual("OK", self._status(result), result)
            self._persist_delete_intent(pending)
        for name in (removed, pending):
            with patch.object(self, "INSTANCE", name):
                self._wait(lambda: self._status(self._query(1, self.KEY + 1)) == "INSTANCE_NOT_EXIST")
                self.assertFalse(self._query(1, self.KEY + 1).get("locations"))
        self.assertEqual(initial, self._query(1, self.KEY).get("locations"))
        self._write_replicated(0, self.KEY + 2)

    def test_takeover_after_delete_intent_and_retry(self):
        self._seed_instances()
        initial = self._boot(2)
        removed = self.RETIRED_INSTANCE
        with patch.object(self, "INSTANCE", removed):
            self._write_replicated(0, self.KEY + 1)
        with self._paused(1):
            self._crash(0)
            self._persist_delete_intent(removed)
        self._expect_promotion(1, {self.KEY: initial})
        self._assert_pending_deletion_hidden(1, removed)
        self._retry_pending_deletion(1, removed)
        self._write(1, self.KEY + 2)

    def test_pending_deletion_survives_rebind_and_second_takeover(self):
        self._check_pending_deletion_after_rebind(finish_on_b=False)

    def test_second_takeover_after_missing_the_retirement_marker(self):
        self._check_pending_deletion_after_rebind(finish_on_b=True)

    def _check_pending_deletion_after_rebind(self, finish_on_b):
        self._seed_instances()
        initial = self._boot(3)
        removed = self.RETIRED_INSTANCE
        with patch.object(self, "INSTANCE", removed):
            self._write_replicated(0, self.KEY + 1)
        original = self._ready(0)["members"][2]
        self.assertTrue(original["copy_id"])

        # C misses the intent and must rebind its old copy to B without reviving the deleted index.
        with self._paused(2):
            self._persist_delete_intent(removed)
            self._crash(0)
            self._expect_promotion(1, {self.KEY: initial})
            self._assert_pending_deletion_hidden(1, removed)
            self.assertEqual(original["copy_id"], self._ready(1)["fallback"]["members"][2]["copy_id"])

        self._wait(lambda: self._ready(1)["members"][2].get("degraded"))
        self.assertEqual(original["copy_id"], self._ready(1)["members"][2]["copy_id"])
        self._wait_readable_standby(2)
        self.assertEqual(initial, self._query(2, self.KEY).get("locations"))
        self._assert_pending_deletion_hidden(2, removed)
        fresh = self._write_replicated(1, self.KEY + 2)
        self._wait(lambda: "recovery_attempts_total" in self._node_values(2))
        attempts = self._node_values(2)["recovery_attempts_total"]

        if finish_on_b:
            # C last saw the delete intent. Both the terminal marker and B are gone when it resumes.
            with self._paused(2):
                self._retry_pending_deletion(1, removed)
                self._crash(1)
        else:
            self._crash(1)
        self._expect_promotion(2, {self.KEY: initial, self.KEY + 2: fresh})
        self.assertEqual(original["owner"], self._ready(2)["owner"])
        self.assertEqual(attempts, self._node_values(2)["recovery_attempts_total"])
        if finish_on_b:
            with patch.object(self, "INSTANCE", removed):
                reply = self._query(2, self.KEY + 1)
                self.assertEqual("INSTANCE_NOT_EXIST", self._status(reply), reply)
                self.assertFalse(reply.get("locations"), reply)
        else:
            self._assert_pending_deletion_hidden(2, removed)
            self._retry_pending_deletion(2, removed)
        self._write(2, self.KEY + 3)

    def _assert_pending_deletion_hidden(self, node, removed):
        table = json.loads(self._nacos_get(self._bucket_key(removed))["content"])["table"]
        self.assertEqual("", table["instance"][removed])
        self.assertEqual("deleting", json.loads(table[removed][removed])["state"])
        with patch.object(self, "INSTANCE", removed):
            reply = self._query(node, self.KEY + 1)
            self.assertEqual("INSTANCE_NOT_EXIST", self._status(reply), reply)
            self.assertFalse(reply.get("locations"), reply)

    def _retry_pending_deletion(self, node, removed):
        key = self._bucket_key(removed)
        result = self._post(node, "removeInstance", {"instance_group": self.GROUP, "instance_id": removed})
        self.assertEqual("OK", self._status(result), result)
        self._wait(lambda: removed not in json.loads(self._nacos_get(key)["content"])["table"].get("instance", {}))

    def test_takeover_after_instance_retirement(self):
        self._check_retirement_takeover(restart=False)

    def test_cold_takeover_after_instance_retirement(self):
        self._check_retirement_takeover(restart=True)

    def _check_retirement_takeover(self, restart):
        self._seed_instances()
        initial = self._boot(2)
        removed = self.RETIRED_INSTANCE
        with patch.object(self, "INSTANCE", removed):
            self._write_replicated(0, self.KEY + 1)
            self._wait(lambda: self._progress(0, peer_slot=1))
        if restart:
            self._wait(lambda: self._progress(0, peer_slot=1))
        standby = self._ready(0)["members"][1]
        key = self._bucket_key(removed)
        with self._paused(1):
            self._crash(0)
            if restart:
                self._crash(1)
            # Reproduce the committed registry state between the two writes of
            # CompleteRemoveInstance. Both instances are still in the replica.
            row = self._nacos_get(key)
            bucket = json.loads(row["content"])
            table = bucket["table"]
            self.assertEqual(removed, table["instance"][removed])
            del table[removed]
            table["instance"][removed] = removed + ":retired"
            bucket["revision"] = uuid.uuid4().hex
            self._nacos_cas(key, json.dumps(bucket), row["md5"])

        if restart:
            self._start_member(1)
        # Loss of contact closes standby reads before the old lease expires.
        # During this interval the standby must leave the registry untouched.
        self._wait(lambda: not self._post(1, "checkHealth")["read_ready"])
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._post(1, "listStorage")))
        self.assertEqual(bucket, json.loads(self._nacos_get(key)["content"]))

        self._expect_promotion(1, {self.KEY: initial})
        if restart:
            self.assertNotEqual(standby["owner"], self._ready(1)["owner"])
        else:
            self.assertEqual(standby["owner"], self._ready(1)["owner"])
        # Promotion must fence the old writer and hide the instance immediately.
        # The roster monitor clears the terminal marker on a later tick.
        def retirement_drained():
            current = json.loads(self._nacos_get(key)["content"])
            self.assertNotEqual(bucket["writer"], current["writer"])
            self.assertNotIn(removed, current["table"])
            registrations = current["table"].get("instance", {})
            if removed not in registrations:
                return True
            self.assertEqual(removed + ":retired", registrations[removed])
            return False

        result = self._post(1, "listInstanceInfo", {"instance_group_name": self.GROUP})
        self.assertEqual("OK", self._status(result), result)
        self.assertEqual([self.INSTANCE], [info["instance_id"] for info in result["instance_info"]])
        self._wait(retirement_drained)
        self._write(1, self.KEY + 2)

        # Registration opens the group database, which differs from the standby's replica directory.
        seed = json.loads(self.startup.read_text())["bootstrap_instance"]
        registration = {
            "instance_group": self.GROUP, "instance_id": removed, "block_size": seed["block_size"],
            "location_spec_infos": seed["location_spec_infos"], "model_deployment": seed["model_deployment"],
        }

        def register_after_cleanup():
            reply = self._post(1, "registerInstance", registration, meta=True)
            if self._status(reply) == "OK":
                return True
            self.assertIn("previous replica is still closing", reply["header"]["status"]["message"], reply)
            return False

        self._wait(register_after_cleanup)
        with patch.object(self, "INSTANCE", removed):
            missing = self._query(1, self.KEY + 1)
            self.assertEqual("OK", self._status(missing), missing)
            self.assertFalse(missing.get("locations"), missing)
            fresh = self._write(1, self.KEY + 3)
            retry = self._post(1, "registerInstance", registration, meta=True)
            self.assertEqual("OK", self._status(retry), retry)
            found = self._query(1, self.KEY + 3)
            self.assertEqual("OK", self._status(found), found)
            self.assertEqual(fresh, found.get("locations"))

    def test_invalid_startup_budget_does_not_consume_bootstrap(self):
        self._prepare_nodes(2)
        # Reject the fixed 32 MiB seed before publishing the one-time bootstrap marker.
        self._start_member(0, {"kvcm.max_total_index_capacity_ratio": "0.000001"})
        self._retry_bootstrap("LRU capacity budget exceeded", self.startup.read_text())

    def test_oversized_startup_does_not_consume_bootstrap(self):
        self._prepare_nodes(2)
        original = self.startup.read_text()
        seed = json.loads(original)
        # The file and both individual records fit. Only the combined, escaped pending record is too large.
        quoted = '"' * (13 * 1024)
        seed["instance_group"]["user_data"] = quoted
        seed["bootstrap_instance"]["model_deployment"]["user_data"] = quoted
        self.startup.write_text(json.dumps(seed))
        self.assertLess(self.startup.stat().st_size, 100 * 1024)
        self._start_member(0)
        self._retry_bootstrap("Nacos startup pending exceeds capacity", original)

    def _retry_bootstrap(self, rejection, corrected_seed):
        log = self.root / "logs" / "kv_cache_manager.log"
        self._wait(lambda: rejection in log.read_text(errors="replace"))
        self._wait(lambda: self._node_values(0).get("serving_epoch") == 0)
        self._stop(0, require_clean=True)

        # Keep the same Nacos group, baseline and storage directories.
        self.startup.write_text(corrected_seed)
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

    def test_nacos_outage_preserves_established_replication_until_lease_expiry(self):
        host, port = os.environ["KVCM_NACOS_ENDPOINT"].split(":")
        relay = TcpRelay((host, int(port)))
        self.addCleanup(relay.stop)
        self.uri = self.uri.replace(f"nacos://{host}:{port}", f"nacos://{relay.endpoint}")
        initial = self._boot(3)
        peers = (1, 2)
        before = [self._wait(lambda: self._progress(0, peer)) for peer in peers]
        relay.disconnect()
        self._wait(lambda: relay.rejected_connections and
                   all(not self._post(peer, "checkHealth")["read_ready"] for peer in peers))
        written = self._write(0, self.KEY + 1)
        self._wait(lambda: all(self._progress(0, peer) >= start + 2 for peer, start in zip(peers, before)))
        self._wait(lambda: not self._node_values(0).get("serving_epoch"))
        for node in self.processes:
            self._assert_write_rejected(node, self.KEY + 2)
        relay.reconnect()
        promoted = self._wait_leader()
        self.assertIn(promoted, peers)
        self._expect_promotion(promoted, {self.KEY: initial, self.KEY + 1: written})
        self._write(promoted, self.KEY + 2)

    def test_planned_handoff(self):
        initial = self._boot(2)
        result = self._post(0, "leaderDemote")
        self.assertEqual("OK", self._status(result), result)
        self._expect_promotion(1, {self.KEY: initial})
        self._assert_write_rejected(0, self.KEY + 1)
        self._verify_group(1, self.KEY, initial)

    def test_planned_handoff_after_retirement(self):
        self._seed_instances()
        initial = self._boot(2)
        with patch.object(self, "INSTANCE", self.RETIRED_INSTANCE):
            self._write_replicated(0, self.KEY + 1)
        result = self._post(0, "removeInstance", {"instance_group": self.GROUP, "instance_id": self.RETIRED_INSTANCE})
        self.assertEqual("OK", self._status(result), result)
        updated = self._write_replicated(0, self.KEY + 2)
        result = self._post(0, "leaderDemote")
        self.assertEqual("OK", self._status(result), result)
        self._expect_promotion(1, {self.KEY: initial, self.KEY + 2: updated})
        with patch.object(self, "INSTANCE", self.RETIRED_INSTANCE):
            reply = self._query(1, self.KEY + 1)
            self.assertEqual("INSTANCE_NOT_EXIST", self._status(reply), reply)
            self.assertFalse(reply.get("locations"), reply)
        self._assert_write_rejected(0, self.KEY + 3)

    def test_planned_handoff_to_registered_degraded_copy(self):
        initial = self._boot(3)
        with self._paused(2):
            previous = self._write(0, self.KEY + 1)
            self._wait(lambda: self._query(1, self.KEY + 1).get("locations") == previous)
            self._crash(0)
            self._expect_promotion(1, {self.KEY: initial, self.KEY + 1: previous})

        self._wait(lambda: self._ready(1)["members"][2].get("degraded"))
        self._wait(lambda: self._post(2, "checkHealth")["read_ready"])
        self._assert_write_rejected(2, self.KEY + 100)
        fresh = self._write(1, self.KEY + 2)
        self._wait(lambda: self._query(2, self.KEY + 2).get("locations") == fresh)
        result = self._post(1, "leaderDemote")
        self.assertEqual("OK", self._status(result), result)
        self._expect_promotion(2, {self.KEY: initial, self.KEY + 2: fresh})
        self._assert_write_rejected(1, self.KEY + 3)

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
        # A registered rebound copy can serve current writes despite older gaps.
        self.assertEqual(attempts, self._node_values(3)["recovery_attempts_total"])
        self._wait(lambda: self._post(3, "checkHealth")["read_ready"])
        self.assertEqual(fresh, self._query(3, self.KEY + 3).get("locations"))
        self._crash(2)
        self._expect_promotion(3, {self.KEY: initial, self.KEY + 3: fresh})
        self._write(3, self.KEY + 4)


if __name__ == "__main__":
    ServerNacosFailoverTest.master_binary = os.path.abspath(sys.argv.pop(1))
    unittest.main()
