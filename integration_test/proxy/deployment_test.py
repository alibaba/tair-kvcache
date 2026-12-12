"""Run the real service binary through the packaged three-mode entry point."""
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest


class ProxyDeploymentTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="kvcm-deployment-")
        self.root = Path(self.temp.name)
        self.source = Path(__file__).resolve().parents[2]
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.etc = self.root / "etc"
        self.etc.mkdir()
        (self.bin / "kv_cache_manager_bin").symlink_to(BINARY)
        for name in ("default_server_config.conf", "default_proxy_config.conf", "default_logger_config.conf",
                     "home_admin_logger_config.conf", "proxy_logger_config.conf"):
            text = (self.source / "package/etc" / name).read_text()
            text = text.replace("/home/admin/logs/kvcm-proxy", str(self.root / "proxy-logs"))
            text = text.replace("/home/admin/logs/kvcm", str(self.root / "kvcm-logs"))
            (self.etc / name).write_text(text)
        wrapper = f'''#!/bin/bash
source {shlex.quote(str(self.source / "package/script/start_server.sh"))}
set +x
PROXY_LOG_TARGET_DIR={shlex.quote(str(self.root / "proxy-logs"))}
KVCM_LOG_TARGET_DIR={shlex.quote(str(self.root / "kvcm-logs"))}
PYTHON_BIN={shlex.quote(sys.executable)}
if [[ "${{BASH_SOURCE[0]}}" == "$0" ]]; then main "$@"; fi
'''
        (self.bin / "start_server.sh").write_text(wrapper)
        (self.bin / "start_server.sh").chmod(0o755)
        reservations = []
        for _ in range(6):
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            reservations.append(sock)
        self.ports = [sock.getsockname()[1] for sock in reservations]
        for sock in reservations:
            sock.close()
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith(("kvcm.", "kvcm_", "KVCM_"))}
        self.env.update(KVCM_USE_JEMALLOC="0", kvcm_service_io_thread_num="1",
                        kvcm_service_worker_thread_num="2", kvcm_service_grpc_max_threads="4",
                        kvcm_service_grpc_cq_thread_num="1",
                        kvcm_registry_storage_uri=f"local://{self.root}/registry.json",
                        kvcm_coordination_uri=f"file://{self.root}/coordination?cluster_name=deployment-test",
                        kvcm_service_advertised_host="127.0.0.1",
                        kvcm_leader_elector_lease_ms="1000", kvcm_leader_elector_loop_interval_ms="100")
        self.env["PYTHONPATH"] = str(self.source / "package") + os.pathsep + self.env.get("PYTHONPATH", "")
        for key, port in zip(("rpc_port", "http_port", "admin_rpc_port", "admin_http_port"), self.ports):
            self.env["kvcm_service_" + key] = str(port)
        self.env.update(KVCM_PROXY_RPC_PORT=str(self.ports[4]), KVCM_PROXY_HTTP_PORT=str(self.ports[5]))
        self.log = (self.root / "launcher.log").open("w")
        self.process = None

    def launch(self, colocated=False, standalone=False):
        if colocated:
            self.env["KVCM_ENABLE_PROXY"] = "1"
            self.env["kvcm_proxy_discovery_uri"] = f"static://127.0.0.1:{self.ports[4]}"
        args = [str(self.bin / "start_server.sh")]
        if standalone:
            args += ["-e", "kvcm.service.worker_type=proxy"]
        self.process = subprocess.Popen(args, cwd=self.root, env=self.env,
                                        stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)

    def http(self, port, method, body=None):
        connection = HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            connection.request("GET" if body is None else "POST", "/api/" + method,
                               None if body is None else json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def eventually(self, predicate):
        deadline = time.monotonic() + 35
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                break
            try:
                if predicate():
                    return
            except (OSError, ValueError):
                pass
            time.sleep(0.1)
        self.fail((self.root / "launcher.log").read_text()[-6000:])

    def services(self):
        children = Path(f"/proc/{self.process.pid}/task/{self.process.pid}/children").read_text().split()
        services = {}
        for child in children:
            try:
                if Path(f"/proc/{child}/exe").resolve() != BINARY:
                    continue
                args = Path(f"/proc/{child}/cmdline").read_bytes()
                services["proxy" if b"default_proxy_config.conf" in args else "kvcm"] = int(child)
            except FileNotFoundError:
                pass
        return services

    def wait_healthy(self, port):
        self.eventually(lambda: self.http(port, "healthy") == (200, {"status": "OK"}))

    def tearDown(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=5)
        self.log.close()
        output = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
        if output:
            shutil.copytree(self.root, Path(output) / self.id().split(".")[-1],
                            ignore=shutil.ignore_patterns("bin"), dirs_exist_ok=True)
        self.temp.cleanup()

    def test_default_off_keeps_ordinary_kvcm(self):
        self.launch()
        self.wait_healthy(self.ports[3])
        self.assertEqual({"kvcm"}, set(self.services()))
        self.eventually(lambda: (self.root / "kvcm-logs/kv_cache_manager.log").exists())
        self.assertFalse((self.root / "proxy-logs").exists())

    def test_standalone_is_healthy_without_reports(self):
        self.launch(standalone=True)
        self.wait_healthy(self.ports[5])
        self.assertEqual({"proxy"}, set(self.services()))
        self.assertFalse((self.root / "kvcm-logs").exists())
        status, cluster = self.http(self.ports[5], "getClusterInfo", {})
        self.assertEqual(200, status)
        self.assertEqual(self.ports[4], cluster["leader_endpoint"]["meta_rpc_port"])
        self.eventually(lambda: bool(list((self.root / "proxy-logs/logs").glob("proxy-routes-*/*.json"))))

    def test_colocated_health_assignment_and_normal_stop(self):
        self.launch(colocated=True)
        self.wait_healthy(self.ports[3])
        self.wait_healthy(self.ports[5])
        services = self.services()
        self.assertEqual({"kvcm", "proxy"}, set(services))
        _, health = self.http(self.ports[3], "checkHealth", {})
        self.assertFalse(health.get("is_leader", False))

        def assign_partition():
            status, _ = self.http(self.ports[3], "setPartitionTarget", {"part_id": 0, "part_count": 1})
            self.assertEqual(200, status)
            return True

        # Assignment is idempotent, so retry a lost response within the existing bounded wait.
        for _ in range(2):
            self.eventually(assign_partition)
        self.eventually(lambda: self.http(self.ports[3], "checkHealth", {})[1].get("is_leader", False))
        self.eventually(lambda: bool(list((self.root / "proxy-logs/logs").glob("proxy-routes-*/*.json"))))
        self.assertTrue((self.root / "proxy-logs/kv_cache_manager.log").exists())
        self.assertTrue((self.root / "kvcm-logs/kv_cache_manager.log").exists())
        self.assertFalse((self.root / "kvcm-logs/logs").exists())
        self.process.terminate()
        self.assertEqual(0, self.process.wait(timeout=30))
        for pid in services.values():
            self.assertFalse(Path(f"/proc/{pid}").exists())

    def test_colocated_proxy_crash_stops_kvcm(self):
        self.launch(colocated=True)
        self.wait_healthy(self.ports[3])
        self.wait_healthy(self.ports[5])
        services = self.services()
        os.kill(services["proxy"], signal.SIGKILL)
        self.assertNotEqual(0, self.process.wait(timeout=30))
        for pid in services.values():
            self.assertFalse(Path(f"/proc/{pid}").exists())


if __name__ == "__main__":
    BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
