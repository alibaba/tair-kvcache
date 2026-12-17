import os
import io
import json
import socket
import urllib.error
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from integration_test.testlib.module_base import ModuleBase
from integration_test.testlib.test_base import TestBase
from integration_test.testlib.worker import Worker
from integration_test.testlib.ranged_port_util import RangedPortUtil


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


class WorkerStartupTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.env = mock.Mock(workdir=temporary.name, rpc_port=10001,
                             http_port=10002, admin_http_port=10004)
        self.worker = Worker(0, self.env)
        with open(os.path.join(temporary.name, 'stderr'), 'w') as stream:
            stream.write('startup diagnostic sentinel')

    @staticmethod
    def health_reply(healthy, leader=False):
        return io.BytesIO(json.dumps({'header': {'status': {'code': 'OK'}},
                                     'is_health': healthy, 'is_leader': leader}).encode())

    @staticmethod
    def meta_reply(code='SERVER_NOT_LEADER'):
        return io.BytesIO(json.dumps({'header': {'status': {'code': code}}}).encode())

    def ready_reply(self, request, **kwargs):
        if request.full_url.endswith('/api/checkHealth'):
            return self.health_reply(True)
        return self.meta_reply()

    def test_healthy_follower_is_ready_without_becoming_leader(self):
        with mock.patch.object(self.worker, '_is_running', return_value=True), \
                mock.patch('integration_test.testlib.worker.socket.create_connection') as connect, \
                mock.patch('integration_test.testlib.worker.urllib.request.urlopen',
                           side_effect=self.ready_reply):
            self.assertTrue(self.worker._wait_for_ready(123, timeout=1))
        self.assertEqual([10001, 10002], [call.args[0][1] for call in connect.call_args_list])

    def test_listener_acceptance_alone_does_not_satisfy_readiness(self):
        replies = [self.health_reply(False), self.health_reply(True), self.meta_reply()]
        with mock.patch.object(self.worker, '_is_running', return_value=True), \
                mock.patch('integration_test.testlib.worker.socket.create_connection'), \
                mock.patch('integration_test.testlib.worker.urllib.request.urlopen',
                           side_effect=replies) as health, \
                mock.patch('integration_test.testlib.worker.time.sleep'):
            self.assertTrue(self.worker._wait_for_ready(123, timeout=1))
        self.assertEqual(3, health.call_count)

    def test_admin_health_does_not_hide_a_missing_meta_route(self):
        meta_calls = []

        def reply(request, **kwargs):
            if request.full_url.endswith('/api/checkHealth'):
                return self.health_reply(True)
            meta_calls.append(request.full_url)
            if len(meta_calls) == 1:
                raise urllib.error.HTTPError(request.full_url, 404, 'Not Found', {}, None)
            return self.meta_reply()

        with mock.patch.object(self.worker, '_is_running', return_value=True), \
                mock.patch('integration_test.testlib.worker.socket.create_connection'), \
                mock.patch('integration_test.testlib.worker.urllib.request.urlopen', side_effect=reply), \
                mock.patch('integration_test.testlib.worker.time.sleep'):
            self.assertTrue(self.worker._wait_for_ready(123, timeout=1))
        self.assertEqual(2, len(meta_calls))

    def test_exited_process_fails_before_probing_and_preserves_stderr(self):
        with mock.patch.object(self.worker, '_is_running', return_value=False), \
                mock.patch('integration_test.testlib.worker.socket.create_connection') as connect, \
                self.assertLogs(level='ERROR') as logs:
            self.assertFalse(self.worker._wait_for_ready(123, timeout=1))
        connect.assert_not_called()
        self.assertIn('process exited', '\n'.join(logs.output))
        self.assertIn('startup diagnostic sentinel', '\n'.join(logs.output))

    def test_unavailable_listener_has_bounded_failure_with_diagnostics(self):
        with mock.patch.object(self.worker, '_is_running', return_value=True), \
                mock.patch('integration_test.testlib.worker.time.monotonic', return_value=0.0) as clock, \
                self.assertLogs(level='ERROR') as logs:
            def unavailable(*args, **kwargs):
                clock.return_value = 2.0
                raise ConnectionRefusedError('listener still closed')
            with mock.patch('integration_test.testlib.worker.socket.create_connection', side_effect=unavailable):
                self.assertFalse(self.worker._wait_for_ready(123, timeout=1))
        self.assertIn('not ready within 1s', '\n'.join(logs.output))
        self.assertIn('listener still closed', '\n'.join(logs.output))
        self.assertIn('startup diagnostic sentinel', '\n'.join(logs.output))

    def test_startup_timeout_stops_its_worker_without_restarting(self):
        for cleanup_error in (None, ProcessLookupError()):
            with self.subTest(cleanup_error=cleanup_error):
                process = mock.Mock(returncode=0)
                with mock.patch('integration_test.testlib.worker.subprocess.Popen', return_value=process) as launch, \
                        mock.patch.object(self.worker, 'get_pid', return_value=123), \
                        mock.patch.object(self.worker, '_wait_for_ready', return_value=False), \
                        mock.patch.object(self.worker, '_is_running', return_value=True), \
                        mock.patch.object(self.worker, 'stop_worker', side_effect=cleanup_error) as stop:
                    self.assertIsNone(self.worker.start_worker_get_pid())
                launch.assert_called_once()
                stop.assert_called_once_with(123)


class RangedPortLeaseTest(unittest.TestCase):
    def reserve_group(self, derived):
        # Stay outside the integration services and the OS ephemeral-port pool.
        for base in range(1100, 1900, 20):
            start = base if derived else base + 3000
            kwargs = dict(extra_exclusive_offsets=(3000,), extra_port_offsets=(3002,)) if derived else {}
            try:
                holder = RangedPortUtil(start, start + 4).get_unused_ports(4, retry=1, **kwargs)
            except RuntimeError:
                continue
            self.addCleanup(holder.release)
            return base, holder
        self.fail('could not find an unused test port group')

    def test_worker_ranges_cover_only_aligned_non_ephemeral_port_groups(self):
        previous_end = 9999
        for bucket in range(16):
            with self.subTest(bucket=bucket), mock.patch(
                    'integration_test.testlib.test_base.hash', return_value=bucket, create=True):
                start, end = TestBase().get_hash_range('worker')
                self.assertGreater(start, previous_end)
                self.assertEqual(0, start % 5)
                self.assertEqual(0, (end + 1) % 5)
                self.assertGreaterEqual(end - start + 1, 5)
                self.assertLess(end + 3000, 20000)
                previous_end = end

    def test_last_bucket_stays_aligned_and_within_inclusive_range(self):
        for upper, anchor in ((19999, 19995), (19998, 19990)):
            with self.subTest(upper=upper), \
                    mock.patch('integration_test.testlib.ranged_port_util.random.randint',
                               side_effect=lambda low, high: high), \
                    mock.patch.object(RangedPortUtil, 'listen_port', side_effect=lambda port: mock.Mock()) as listen:
                holder = RangedPortUtil(19375, upper).get_unused_ports(4)
                self.assertEqual(anchor, listen.call_args_list[0].args[0])
                self.assertEqual(list(range(anchor + 1, anchor + 5)), holder.get_ports())
                holder.release()

    def test_debug_lease_blocks_another_workers_normal_group_after_socket_release(self):
        base, holder = self.reserve_group(derived=True)
        holder.release_socket()
        # The actual debug socket is free for the child; its guard remains leased.
        with socket.socket() as probe:
            probe.bind(('0.0.0.0', base + 3002))
        with self.assertRaises(RuntimeError):
            RangedPortUtil(base + 3000, base + 3004).get_unused_ports(4, retry=1)

    def test_normal_group_lease_prevents_a_debug_collision_and_failed_attempt_releases_guard(self):
        base, holder = self.reserve_group(derived=False)
        holder.release_socket()
        with self.assertRaises(RuntimeError):
            RangedPortUtil(base, base + 4).get_unused_ports(
                4, retry=1, extra_exclusive_offsets=(3000,), extra_port_offsets=(3002,))
        with socket.socket() as probe:
            probe.bind(('0.0.0.0', base))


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


if __name__ == "__main__":
    unittest.main()
