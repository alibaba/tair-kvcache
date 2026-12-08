import os
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from integration_test.testlib.module_base import ModuleBase
from integration_test.testlib.test_base import TestBase
from integration_test.testlib.worker import Worker, WorkerEnv


class ModuleBaseProcessTest(unittest.TestCase):
    def setUp(self):
        self.harness = ModuleBase()

    def _start_process(self, code, *args):
        process = subprocess.Popen([sys.executable, "-c", code, *args])

        def cleanup():
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)

        self.addCleanup(cleanup)
        return process

    def test_wait_exit_ignores_pid_digits_in_another_process_command(self):
        exited = self._start_process("pass")
        exited.wait(timeout=5)
        other = self._start_process("import time; time.sleep(60)", str(exited.pid))

        self.harness._wait_exit("python", exited.pid, timeout=0.1)

        self.assertIsNone(other.poll())

    def test_wait_exit_accepts_an_unreaped_zombie(self):
        exited = self._start_process("pass")
        os.waitid(os.P_PID, exited.pid, os.WEXITED | os.WNOWAIT)

        self.harness._wait_exit("python", exited.pid, timeout=0.1)

        self.assertEqual(0, exited.wait(timeout=5))

    def test_wait_exit_reports_a_live_process_without_killing_it(self):
        process = self._start_process("import time; time.sleep(60)")

        with self.assertRaisesRegex(TimeoutError, f"python .*pid={process.pid}.*did not exit"):
            self.harness._wait_exit("python", process.pid, timeout=0.05)

        self.assertIsNone(process.poll())


class TestBaseWorkdirTest(unittest.TestCase):
    def setUp(self):
        self.harness = TestBase()
        self.harness._testMethodName = "concurrent_case"

    def test_bazel_tmpdir_isolates_mutable_workdir_from_runfiles(self):
        with tempfile.TemporaryDirectory() as test_tmpdir:
            with mock.patch.dict(os.environ, {"TEST_TMPDIR": test_tmpdir}):
                expected_workdir = os.path.join(test_tmpdir, "concurrent_case")
                self.assertEqual(expected_workdir, self.harness.get_workdir())

                with mock.patch.object(ModuleBase, "create_symlink") as create_symlink:
                    self.harness._init_dirs(None)

                expected_source_root = os.path.abspath(
                    os.path.join(os.path.dirname(__file__), "../")
                )
                self.assertEqual(expected_workdir, self.harness.workdir)
                self.assertEqual(expected_source_root, self.harness.path_root)
                create_symlink.assert_called_once_with(
                    os.path.join(expected_source_root, "install_root"),
                    os.path.join(expected_workdir, "install_root"),
                )

    def test_non_bazel_run_preserves_source_relative_workdir(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            expected_workdir = os.path.join(
                os.path.abspath(os.path.join(os.path.dirname(__file__), "../")),
                "concurrent_case",
            )
            self.assertEqual(expected_workdir, self.harness.get_workdir())


class WorkerReadinessTest(unittest.TestCase):
    def setUp(self):
        workdir = tempfile.TemporaryDirectory()
        self.addCleanup(workdir.cleanup)
        self.worker = Worker(0, WorkerEnv(workdir.name, workdir.name))
        self.worker.env.set_port(0, 0, 0, 0)
        self.pid = mock.patch.object(self.worker, 'get_pid', return_value=123)
        self.get_pid = self.pid.start()
        self.addCleanup(self.pid.stop)

    def _serve_http(self, respond):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                status, value = respond(self.path, payload)
                body = json.dumps(value).encode()
                self.send_response(status)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
        thread.start()

        def cleanup():
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.addCleanup(cleanup)
        return server.server_port

    def test_waits_for_admin_health_and_meta_dispatch_on_a_follower(self):
        calls = {'/api/checkHealth': 0, '/api/getClusterInfo': 0}

        def respond(path, payload):
            self.assertEqual({'trace_id': 'worker-startup'}, payload)
            calls[path] += 1
            if path == '/api/checkHealth':
                return 200, {'header': {'status': {'code': 'OK'}},
                             'is_health': calls[path] > 1, 'is_leader': False}
            return 200, {'header': {'status': {'code': 'OK' if calls[path] > 1 else 'SERVICE_NOT_READY'}}}

        port = self._serve_http(respond)
        self.worker.env.set_port(0, port, 0, port)

        self.assertTrue(self.worker._wait_ready(timeout=2, interval=0))
        self.assertEqual({'/api/checkHealth': 2, '/api/getClusterInfo': 2}, calls)

    def test_http_success_without_protocol_health_times_out(self):
        port = self._serve_http(lambda *_: (200, {'status': 'OK', 'is_health': True}))
        self.worker.env.set_port(0, 0, 0, port)

        with self.assertLogs(level='ERROR') as logs:
            self.assertFalse(self.worker._wait_ready(timeout=0.1, interval=0))

        self.assertIn('readiness timed out', logs.output[-1])
        self.assertIn('admin_http_port', logs.output[-1])

    def test_stops_probing_when_the_daemon_exits(self):
        probe = mock.Mock(return_value=False)
        self.get_pid.side_effect = [123, None]
        with mock.patch.object(self.worker, '_readiness_probes', return_value=[('meta', probe)]):
            with self.assertLogs(level='ERROR'):
                self.assertFalse(self.worker._wait_ready())
        probe.assert_not_called()

    def test_failed_readiness_cleans_up_the_daemon_without_relaunch(self):
        with mock.patch.object(self.worker.env, 'update_ports'), \
                mock.patch.object(self.worker.env, 'gen_start_cmd', return_value='launch-worker'), \
                mock.patch('integration_test.testlib.worker.subprocess.Popen') as launch, \
                mock.patch.object(self.worker, '_wait_ready', return_value=False), \
                mock.patch('integration_test.testlib.worker.time.sleep'), \
                mock.patch.object(self.worker, 'stop_worker') as stop:
            launch.return_value.returncode = 0
            self.assertIsNone(self.worker.start_worker_get_pid())

        launch.assert_called_once()
        stop.assert_called_once_with(123, force=True)

    def test_grpc_only_start_waits_for_real_admin_and_meta_responses(self):
        import grpc
        from src.master.protocol.protobuf import admin_service_pb2, admin_service_pb2_grpc
        from src.master.protocol.protobuf import meta_service_pb2, meta_service_pb2_grpc

        calls = {'admin': 0, 'meta': 0}

        class Admin(admin_service_pb2_grpc.AdminServiceServicer):
            def CheckHealth(self, request, context):
                calls['admin'] += 1
                response = admin_service_pb2.CheckHealthResponse(is_health=calls['admin'] > 1, is_leader=False)
                response.header.status.code = admin_service_pb2.OK
                return response

        class Meta(meta_service_pb2_grpc.MetaServiceServicer):
            def GetClusterInfo(self, request, context):
                calls['meta'] += 1
                response = meta_service_pb2.GetClusterInfoResponse()
                response.header.status.code = (meta_service_pb2.OK if calls['meta'] > 1
                                               else meta_service_pb2.SERVICE_NOT_READY)
                return response

        executor = ThreadPoolExecutor(max_workers=2)
        server = grpc.server(executor)
        admin_service_pb2_grpc.add_AdminServiceServicer_to_server(Admin(), server)
        meta_service_pb2_grpc.add_MetaServiceServicer_to_server(Meta(), server)
        port = server.add_insecure_port('127.0.0.1:0')
        server.start()

        def cleanup():
            server.stop(0).wait(timeout=5)
            executor.shutdown(wait=True)

        self.addCleanup(cleanup)
        self.worker.env.set_port(port, 0, 0, 0)
        self.assertTrue(self.worker._wait_ready(timeout=5, interval=0))
        self.assertEqual({'admin': 2, 'meta': 2}, calls)


if __name__ == "__main__":
    unittest.main()
