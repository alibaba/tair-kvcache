"""A blocked request pool yields only to a standby that can take over the column."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import socket
import socketserver
import sys
import threading
import time
import unittest
import urllib.request

from integration_test.meta_replication.server_recovery_fault_test import ServerRecoveryFaultTestBase
from integration_test.meta_replication.server_replication_test import (
    MultiStandbyReplicationTestBase, ServerReplicationTestBase,
)
from integration_test.redis_coordination.redis_fault_proxy import _read_frame


class RegistryGate(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            with socket.create_connection(("127.0.0.1", self.server.port), timeout=5) as upstream, \
                    self.request.makefile("rb") as requests, upstream.makefile("rb") as responses:
                while True:
                    raw, args = _read_frame(requests)
                    if self.server.blocked_instance in args:
                        # Hold only this registration before it changes the registry.
                        self.server.entered.set()
                        self.server.release.wait(15)
                        self.request.sendall(b"-ERR test registration aborted\r\n")
                    else:
                        upstream.sendall(raw)
                        self.request.sendall(_read_frame(responses)[0])
        except (EOFError, OSError):
            pass


class WorkerStallFixture:
    lease_ms = 1200

    def _request(self, endpoint, **body):
        address = f"http://127.0.0.1:{self.ports[1][1]}/api/{endpoint}"
        request = urllib.request.Request(address, data=json.dumps(dict(body, trace_id="stall")).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=15) as response:
            return self._status(json.load(response))

    def setUp(self):
        super().setUp()
        gate = socketserver.ThreadingTCPServer(("127.0.0.1", 0), RegistryGate)
        gate.daemon_threads = True
        gate.port = self.redis.port
        self.blocked = self.INSTANCE + "-blocked"
        gate.blocked_instance = self.blocked.encode()
        gate.entered = threading.Event()
        gate.release = threading.Event()
        threading.Thread(target=gate.serve_forever, daemon=True).start()
        self.addCleanup(gate.server_close)
        self.addCleanup(gate.shutdown)
        self.addCleanup(self._stop_all)
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.addCleanup(self.pool.shutdown)
        self.addCleanup(gate.release.set)
        self.gate = gate
        self._start_primary({
            "kvcm.registry_storage.uri": f"redis://127.0.0.1:{gate.server_address[1]}/"
                                         "?cluster_name=replication-it&timeout_ms=15000",
            "kvcm.service.worker_thread_num": 1, "kvcm.service.worker_queue_capacity": 1,
        })
        self._wait(lambda: self._status(self._post(1, "listStorage")) == "OK")

    def _block_registration(self):
        active = self.pool.submit(
            self._request, "registerInstance", instance_group=self.GROUP, instance_id=self.blocked,
            block_size=128, location_spec_infos=[{"name": "tp0", "size": 1024}],
            model_deployment={"model_name": "test-model", "dtype": "FP8", "tp_size": 1,
                              "pp_size": 1, "dp_size": 1})
        self.assertTrue(self.gate.entered.wait(4))
        return active

    def _queue_lookup(self):
        return self.pool.submit(self._request, "getCacheLocation", instance_id=self.INSTANCE,
                                block_keys=[self.KEY], query_type="QT_PREFIX_MATCH")


class MultiStandbyWorkerStallTest(WorkerStallFixture, MultiStandbyReplicationTestBase):
    node_count = 4

    def _start_primary(self, settings):
        self._start_member(1, settings)

    def test_blocked_primary_yields_to_one_of_three_standbys(self):
        standbys = [0, 2, 3]
        for node in standbys:
            self._start_member(node)
        for node in standbys:
            self._wait_readable_standby(node)
        original = self._write_replicated(1, self.KEY)
        active = self._block_registration()
        pending = self._queue_lookup()

        def elected():
            leaders = [node for node in standbys if self._post(node, "checkHealth")["is_leader"]]
            self.assertLessEqual(len(leaders), 1, leaders)
            self.assertFalse(active.done(), "blocked worker recovered before the primary yielded")
            return leaders

        leader, = self._wait(elected)
        self._wait(lambda: self._event_counts(1, "leader_demotions").get("worker_stall") == 1)
        self.assertFalse(active.done())
        self.gate.release.set()
        self.assertEqual("SERVER_NOT_LEADER", active.result())
        self.assertEqual("SERVER_NOT_LEADER", pending.result())
        self._verify_group(leader, self.KEY, original)


class ServerWorkerStallTest(WorkerStallFixture, ServerRecoveryFaultTestBase):
    def _start_primary(self, settings):
        self._start(1, settings)

    def test_blocked_workers_release_only_after_demand_stalls(self):
        self._start(0)
        self._wait(lambda: self._replication_values(1).get("state") == 2)
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self._wait(lambda: self._node_values(0).get("campaign_eligible") == 1)
        epoch = self._wait(lambda: self._node_values(1).get("serving_epoch"))
        active = self._block_registration()
        time.sleep(self.lease_ms / 1000 + 0.3)
        self.assertEqual(epoch, self._node_values(1)["serving_epoch"])
        self._wait_readable_standby(0)
        self._expect_locations(0, self.KEY, original)

        pending = self._queue_lookup()
        deadline = time.monotonic() + 5
        while self._status(self._post(0, "listStorage")) != "OK":
            self.assertLess(time.monotonic(), deadline, "blocked primary continued to hold the lease")
            time.sleep(0.05)
        self._wait(lambda: self._node_values(1).get("serving_epoch") == 0)
        self.assertEqual(1, self._event_counts(1, "leader_demotions")["worker_stall"])
        self.assertFalse(active.done())
        self._expect_locations(0, self.KEY, original)
        self._write(0, self.KEY + 1)
        self.gate.release.set()
        self.assertEqual("SERVER_NOT_LEADER", active.result())
        self.assertEqual("SERVER_NOT_LEADER", pending.result())
        self.assertEqual("SERVER_NOT_LEADER", self._status(self._query(1, self.KEY)))

    def test_stall_without_standby_preserves_primary_until_worker_recovers(self):
        original = self._write(1, self.KEY)
        epoch = self._wait(lambda: self._node_values(1).get("serving_epoch"))
        active = self._block_registration()
        pending = self._queue_lookup()
        time.sleep(2 * self.lease_ms / 1000 + 0.3)
        self.assertFalse(active.done())
        self.assertFalse(pending.done())
        self.assertEqual("SERVICE_BUSY", self._status(self._query(1, self.KEY)))
        self.assertEqual(epoch, self._node_values(1)["serving_epoch"])
        self.gate.release.set()
        self.assertNotEqual("OK", active.result())
        self.assertEqual("OK", pending.result())
        self._expect_locations(1, self.KEY, original)
        self._write(1, self.KEY + 1)
        self.assertEqual(epoch, self._node_values(1)["serving_epoch"])


class SplitWorkerStallTest(WorkerStallFixture, ServerRecoveryFaultTestBase):
    def _start_primary(self, settings):
        # One Fast, one Normal and one shared worker.
        self._start(1, {**settings, "kvcm.service.worker_thread_num": 3})

    def test_match_progress_does_not_hide_normal_stall(self):
        def normal_at(name, value):
            with urllib.request.urlopen(f"http://127.0.0.1:{self.ports[1][2]}/metrics", timeout=3) as response:
                return f'kvcm_service_request_{name}{{path="normal"}} {value}\n' in response.read().decode()

        self._start(0)
        self._wait(lambda: self._replication_values(1).get("state") == 2)
        original = self._write(1, self.KEY)
        self._wait(self._progress)
        self._wait_readable_standby(0)

        # Wait for the shared worker to claim the second registration before filling the only queue slot.
        active = [self._block_registration() for _ in range(2)]
        self._wait(lambda: normal_at("running", 2))
        pending = self.pool.submit(self._request, "getInstanceInfo", instance_id=self.INSTANCE)
        self._wait(lambda: normal_at("queue_length", 1))
        self._expect_locations(1, self.KEY, original)
        self.assertFalse(pending.done())
        self._wait(lambda: self._event_counts(1, "leader_demotions").get("worker_stall") == 1)
        self._wait(lambda: self._post(0, "checkHealth")["is_leader"])
        self.assertFalse(any(request.done() for request in active))
        self.gate.release.set()
        for request in [*active, pending]:
            self.assertEqual("SERVER_NOT_LEADER", request.result())
        self._expect_locations(0, self.KEY, original)


if __name__ == "__main__":
    ServerReplicationTestBase.master_binary = os.path.abspath(sys.argv.pop(1))
    unittest.main()
