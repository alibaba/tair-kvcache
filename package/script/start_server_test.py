"""Exercise the packaged launcher with controlled child processes, without services or pip installs."""

import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest


class StartServerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="kvcm-launcher-")
        self.root = Path(self.temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.etc = self.root / "etc"
        self.etc.mkdir()
        source = Path(__file__).resolve().parent
        for name in ("default_server_config.conf", "default_proxy_config.conf", "default_logger_config.conf",
                     "home_admin_logger_config.conf", "proxy_logger_config.conf"):
            text = (source.parent / "etc" / name).read_text()
            text = text.replace("/home/admin/logs/kvcm-proxy", str(self.root / "proxy-work"))
            text = text.replace("/home/admin/logs/kvcm", str(self.root / "kvcm-logs"))
            (self.etc / name).write_text(text)
        # Override only fixture paths and the Python command after loading the
        # actual entry point. Spectrum sources this same wrapper before exec.
        wrapper = f'''#!/bin/bash
source {shlex.quote(str(source / "start_server.sh"))}
set +x
PROXY_LOG_TARGET_DIR={shlex.quote(str(self.root / "proxy-work"))}
KVCM_LOG_TARGET_DIR={shlex.quote(str(self.root / "kvcm-logs"))}
PYTHON_BIN={shlex.quote(str(self.bin / "python-test"))}
if [[ "${{BASH_SOURCE[0]}}" == "$0" ]]; then main "$@"; fi
'''
        self.executable("start_server.sh", wrapper)
        shutil.copyfile(source / "start_server_spectrum.sh", self.bin / "start_server_spectrum.sh")
        (self.bin / "start_server_spectrum.sh").chmod(0o755)
        self.executable("python-test", f'''#!{sys.executable}
import json, os, pathlib, sys, time
root = pathlib.Path(os.environ["LAUNCHER_TEST_ROOT"])
if "bootstrap" in sys.argv:
    (root / "bootstrap.json").write_text(json.dumps(sys.argv[1:]))
    (root / "bootstrap.pid").write_text(str(os.getpid()))
    if os.environ.get("LAUNCHER_BOOTSTRAP_WAIT") == "1":
        while True: time.sleep(1)
    sys.exit(int(os.environ.get("LAUNCHER_BOOTSTRAP_EXIT_CODE", "0")))
else:
    (root / "python-check").write_text("called")
''')
        self.executable("curl", "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$LAUNCHER_TEST_ROOT/curl-calls\"\nprintf 200\nexit \"${LAUNCHER_HEALTH_EXIT_CODE:-0}\"\n")
        self.executable("kv_cache_manager_bin", f'''#!{sys.executable}
import getopt, json, os, pathlib, signal, sys, time
root = pathlib.Path(os.environ["LAUNCHER_TEST_ROOT"])
opts, _ = getopt.getopt(sys.argv[1:], "c:l:e:", ["config_file=", "log_config_file=", "env="])
cfg, logger, cli = "", "", {{}}
for option, value in opts:
    if option in ("-c", "--config_file"): cfg = value
    elif option in ("-l", "--log_config_file"): logger = value
    elif option in ("-e", "--env"):
        key, value = value.split("=", 1)
        cli.setdefault(key, value)
settings = {{"kvcm.service.worker_type": "kvcm"}}
for line in pathlib.Path(cfg).read_text().splitlines():
    line = line.split("#", 1)[0].strip()
    if "=" in line:
        key, value = line.split("=", 1)
        settings[key.strip()] = value.strip()
settings.update(cli)
for key in ("kvcm.service.worker_type", "kvcm.service.rpc_port", "kvcm.service.http_port", "kvcm.service.admin_http_port"):
    value = os.environ.get(key) or os.environ.get(key.replace(".", "_"))
    if value: settings[key] = value.strip()
role = settings["kvcm.service.worker_type"]
def stop(*_):
    (root / (role + ".stopped")).write_text("stopped")
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
data = {{"pid": os.getpid(), "settings": settings, "logger": logger, "cwd": os.getcwd(), "config": cfg}}
staging = root / (role + ".tmp")
staging.write_text(json.dumps(data))
staging.replace(root / (role + ".json"))
while True: time.sleep(1)
''')
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith(("kvcm.", "kvcm_", "KVCM_", "SPECTRUM_"))}
        self.env.update(PATH=str(self.bin) + ":" + self.env.get("PATH", ""),
                        LAUNCHER_TEST_ROOT=str(self.root), KVCM_USE_JEMALLOC="0")
        self.process = None
        self.log = (self.root / "launcher.log").open("w")

    def executable(self, name, contents):
        path = self.bin / name
        path.write_text(contents)
        path.chmod(0o755)

    def launch(self, *args, spectrum=False, **environment):
        self.env.update(environment)
        script = "start_server_spectrum.sh" if spectrum else "start_server.sh"
        self.process = subprocess.Popen([str(self.bin / script), *args], cwd=self.root, env=self.env,
                                        stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)

    def eventually(self, condition):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if condition():
                return
            time.sleep(0.05)
        self.fail((self.root / "launcher.log").read_text()[-4000:])

    def child(self, role):
        path = self.root / (role + ".json")
        self.eventually(path.exists)
        return json.loads(path.read_text())

    def wait_bootstrap(self):
        self.eventually((self.root / "bootstrap.json").exists)

    @staticmethod
    def alive(pid):
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False

    def tearDown(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            # This group was created exclusively for this test invocation.
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=5)
        self.log.close()
        self.temp.cleanup()

    def test_default_off_preserves_kvcm_and_does_not_require_proxy_files(self):
        (self.etc / "default_proxy_config.conf").unlink()
        (self.etc / "proxy_logger_config.conf").unlink()
        self.launch()
        kvcm = self.child("kvcm")
        self.wait_bootstrap()
        self.assertEqual("6381", kvcm["settings"]["kvcm.service.rpc_port"])
        self.assertEqual(str(self.root), kvcm["cwd"])
        self.assertFalse((self.root / "proxy.json").exists())
        self.assertIn("http://127.0.0.1:6492", (self.root / "bootstrap.json").read_text())

    def test_colocated_ports_roles_and_logs_are_isolated(self):
        self.launch(KVCM_ENABLE_PROXY="1", **{"kvcm.service.worker_type": "kvcm",
                    "kvcm.service.rpc_port": "9681", "kvcm_service_rpc_port": "9581",
                    "kvcm.service.http_port": "9682", "kvcm_service_http_port": "9582"})
        kvcm, proxy = self.child("kvcm"), self.child("proxy")
        self.wait_bootstrap()
        self.assertEqual("9681", kvcm["settings"]["kvcm.service.rpc_port"])
        self.assertEqual("9682", kvcm["settings"]["kvcm.service.http_port"])
        self.assertEqual("7381", proxy["settings"]["kvcm.service.rpc_port"])
        self.assertEqual("7382", proxy["settings"]["kvcm.service.http_port"])
        self.assertEqual(str(self.root / "proxy-work"), proxy["cwd"])
        self.assertNotEqual(kvcm["logger"], proxy["logger"])
        self.assertIn("proxy-work", Path(proxy["logger"]).read_text())

    def test_colocated_proxy_config_and_port_override(self):
        (self.root / "custom.conf").write_text("kvcm.service.rpc_port=8481\nkvcm.service.http_port=8482\n")
        self.launch(KVCM_ENABLE_PROXY="true", KVCM_PROXY_CONFIG_FILE="custom.conf",
                    KVCM_PROXY_RPC_PORT="8581", kvcm_service_rpc_port="6389")
        self.assertEqual("6389", self.child("kvcm")["settings"]["kvcm.service.rpc_port"])
        proxy = self.child("proxy")
        self.assertEqual("8581", proxy["settings"]["kvcm.service.rpc_port"])
        self.assertEqual("8482", proxy["settings"]["kvcm.service.http_port"])

    def test_standalone_uses_effective_environment_role_and_skips_kvcm_preparation(self):
        self.launch("-e", "kvcm.service.worker_type=kvcm", KVCM_ENABLE_PROXY="invalid-but-irrelevant",
                    **{"kvcm.service.worker_type": "proxy", "kvcm_service_worker_type": "kvcm"})
        proxy = self.child("proxy")
        self.assertEqual("7381", proxy["settings"]["kvcm.service.rpc_port"])
        self.assertFalse((self.root / "python-check").exists())
        self.assertFalse((self.root / "bootstrap.json").exists())
        self.assertFalse((self.root / "curl-calls").exists())
        self.assertFalse((self.root / "kvcm.json").exists())

    def test_standalone_relative_config_and_logger_paths(self):
        (self.root / "custom.conf").write_text("kvcm.service.worker_type=proxy\nkvcm.service.rpc_port=8481\n")
        (self.root / "custom-log.conf").write_text("logger fixture")
        self.launch("--config_file=custom.conf", "-lcustom-log.conf", "-e", "kvcm.service.http_port=8482")
        proxy = self.child("proxy")
        self.assertEqual("8481", proxy["settings"]["kvcm.service.rpc_port"])
        self.assertEqual("8482", proxy["settings"]["kvcm.service.http_port"])
        self.assertEqual(str(self.root / "custom-log.conf"), proxy["logger"])
        self.assertFalse((self.root / "bootstrap.json").exists())

    def test_first_command_line_role_wins(self):
        self.launch("-ekvcm.service.worker_type=proxy", "--env=kvcm.service.worker_type=kvcm")
        self.child("proxy")
        self.assertFalse((self.root / "kvcm.json").exists())

    def test_spectrum_standalone_skips_sidecar_probe(self):
        self.launch("-e", "kvcm.service.worker_type=proxy", spectrum=True)
        self.child("proxy")
        self.assertFalse((self.root / "curl-calls").exists())
        self.assertFalse((self.root / "python-check").exists())

    def test_invalid_proxy_port_fails_before_starting_services(self):
        self.launch(KVCM_ENABLE_PROXY="1", KVCM_PROXY_RPC_PORT="65536")
        self.assertNotEqual(0, self.process.wait(timeout=5))
        self.assertFalse((self.root / "kvcm.json").exists())
        self.assertFalse((self.root / "proxy.json").exists())

    def test_proxy_exit_even_zero_stops_kvcm_and_fails_launcher(self):
        self.launch(KVCM_ENABLE_PROXY="1")
        kvcm, proxy = self.child("kvcm"), self.child("proxy")
        self.wait_bootstrap()
        os.kill(proxy["pid"], signal.SIGTERM)
        self.assertNotEqual(0, self.process.wait(timeout=8))
        self.assertFalse(self.alive(kvcm["pid"]))
        self.assertFalse(self.alive(proxy["pid"]))

    def test_kvcm_exit_stops_proxy_and_fails_launcher(self):
        self.launch(KVCM_ENABLE_PROXY="1")
        kvcm, proxy = self.child("kvcm"), self.child("proxy")
        self.wait_bootstrap()
        os.kill(kvcm["pid"], signal.SIGKILL)
        self.assertNotEqual(0, self.process.wait(timeout=8))
        self.assertFalse(self.alive(proxy["pid"]))

    def test_proxy_exit_during_follower_bootstrap_stops_kvcm(self):
        self.launch(KVCM_ENABLE_PROXY="1", LAUNCHER_BOOTSTRAP_EXIT_CODE="2")
        kvcm, proxy = self.child("kvcm"), self.child("proxy")
        self.wait_bootstrap()
        os.kill(proxy["pid"], signal.SIGTERM)
        self.assertNotEqual(0, self.process.wait(timeout=8))
        self.assertFalse(self.alive(kvcm["pid"]))
        self.assertFalse(self.alive(proxy["pid"]))

    def test_proxy_exit_while_waiting_for_admin_health_stops_kvcm(self):
        self.launch(KVCM_ENABLE_PROXY="1", LAUNCHER_HEALTH_EXIT_CODE="1")
        kvcm, proxy = self.child("kvcm"), self.child("proxy")
        self.eventually((self.root / "curl-calls").exists)
        self.assertFalse((self.root / "bootstrap.json").exists())
        os.kill(proxy["pid"], signal.SIGTERM)
        self.assertNotEqual(0, self.process.wait(timeout=8))
        self.assertFalse(self.alive(kvcm["pid"]))

    def test_proxy_exit_during_running_bootstrap_reaps_all_children(self):
        self.launch(KVCM_ENABLE_PROXY="1", LAUNCHER_BOOTSTRAP_WAIT="1")
        kvcm, proxy = self.child("kvcm"), self.child("proxy")
        self.eventually((self.root / "bootstrap.pid").exists)
        bootstrap_pid = int((self.root / "bootstrap.pid").read_text())
        os.kill(proxy["pid"], signal.SIGTERM)
        self.assertNotEqual(0, self.process.wait(timeout=8))
        self.assertFalse(self.alive(kvcm["pid"]))
        self.assertFalse(self.alive(bootstrap_pid))

    def test_normal_stop_during_running_bootstrap_reaps_all_children(self):
        self.launch(KVCM_ENABLE_PROXY="1", LAUNCHER_BOOTSTRAP_WAIT="1")
        kvcm, proxy = self.child("kvcm"), self.child("proxy")
        self.eventually((self.root / "bootstrap.pid").exists)
        bootstrap_pid = int((self.root / "bootstrap.pid").read_text())
        self.process.terminate()
        self.assertEqual(0, self.process.wait(timeout=8))
        for pid in (kvcm["pid"], proxy["pid"], bootstrap_pid):
            self.assertFalse(self.alive(pid))

    def test_normal_stop_reaps_both_services(self):
        self.launch(KVCM_ENABLE_PROXY="1")
        kvcm, proxy = self.child("kvcm"), self.child("proxy")
        self.wait_bootstrap()
        self.process.terminate()
        self.assertEqual(0, self.process.wait(timeout=8))
        for child in (kvcm, proxy):
            self.assertFalse(self.alive(child["pid"]))
        self.assertTrue((self.root / "kvcm.stopped").exists())
        self.assertTrue((self.root / "proxy.stopped").exists())


if __name__ == "__main__":
    unittest.main()
