"""The SDK may still access a batch after returning an unproven error."""

import gc
import threading
import time
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from kv_cache_manager.py_connector.test import vllm_stubs  # noqa: F401
from kv_cache_manager.py_connector.vllm import data_transfer as dt
from kv_cache_manager.py_connector.vllm.transfer_types import PageTransferGroup


class Storage:
    """Byte views with offsets in place of device addresses, also usable without torch."""

    def __init__(self, size):
        self.data = bytearray(size)

    def __getitem__(self, key):
        view = memoryview(self.data)[key]
        return SimpleNamespace(data_ptr=lambda: key.start, data=view)


def make_pool(n):
    with patch.object(dt.torch, "empty", return_value=Storage(n)):
        return dt._StagingPool(dt.torch.device("cpu"), 1, n)


class TestStagingOwnership(unittest.TestCase):
    def setUp(self):
        retained = patch.object(dt, "_pending_sdk_owners", [], create=True)
        retained.start()
        self.addCleanup(retained.stop)
        device_owners = patch.object(dt, "_failed_device_owners", [], create=True)
        device_owners.start()
        self.addCleanup(device_owners.stop)
        self.codes = SimpleNamespace(
            ER_OK=0, ER_SDK_TIMEOUT_BUFFER_SAFE=119, ER_SDK_ERROR_BUFFER_SAFE=120
        )
        patcher = patch.object(dt.kvcm_py_client, "ClientErrorCode", self.codes)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.group = PageTransferGroup(0, "g", ["a"], 16, 1, 1)
        self.pool = make_pool(2)
        self.io = dt.DataTransferManager.__new__(dt.DataTransferManager)
        self.io._pools = {"g": self.pool}
        self.io._transfer_client = MagicMock()
        self.io._device_mod = MagicMock()
        self.io._save_stream = self.io._load_stream = MagicMock()
        self.io._make_block_buffers = MagicMock(
            side_effect=lambda ptr, size, count: list(range(ptr, ptr + count))
        )

        def stage(group, buf, *args):
            buf.data[0] = 42

        self.io._stage_save = MagicMock(side_effect=stage)
        self.copy_pages = MagicMock()
        self.io._copy_pages = self.copy_pages
        self.io._io_executor = ThreadPoolExecutor(max_workers=1)
        self.io._io_progress = threading.Condition()
        self.io._io_inflight = 0
        self.addCleanup(self.io._io_executor.shutdown)
        self.io.submit_task = MagicMock(side_effect=lambda fn, *args: fn(*args))

    def transfer(self, mode, count=1, *, deadline=None):
        results = []
        uris: list[str | None] = ["u"] * count
        args = (
            dt.MultiResult(1, results.append),
            0,
            self.group,
            uris,
            None,
            [1] * count,
        )
        if mode == "load":
            self.io.load_task(*args, deadline=deadline)
        else:
            getattr(self.io, mode)(*args, MagicMock(), deadline=deadline)
        self.assertEqual(len(results), 1)
        return results[0]

    def test_late_get_cannot_corrupt_next_put(self):
        client = self.io._transfer_client
        client.LoadKvCaches.return_value = 100
        self.assertEqual(self.transfer("load"), [False])
        self.copy_pages.assert_not_called()
        (old,) = client.LoadKvCaches.call_args.args[1]
        published = []

        def save(uris, ptrs):
            self.pool._cpu.data[old] = 99  # late GET into the former destination
            published.append(self.pool._cpu.data[ptrs[0]])
            return (0, uris)

        client.SaveKvCaches.side_effect = save
        self.assertEqual(self.transfer("stage_page_save"), [True])
        self.assertEqual(published, [42])

    def test_late_put_cannot_observe_next_get(self):
        client = self.io._transfer_client
        client.SaveKvCaches.return_value = (105, ["not-published"])
        self.assertEqual(self.transfer("save_task"), [False])
        (old,) = client.SaveKvCaches.call_args.args[1]

        def load(uris, ptrs):
            self.pool._cpu.data[ptrs[0]] = 77
            return 0

        client.LoadKvCaches.side_effect = load
        self.assertEqual(self.transfer("load"), [True])
        self.assertEqual(self.pool._cpu.data[old], 42)
        self.assertEqual(self.copy_pages.call_args.args[1].data[0], 77)

    def test_safe_errors_fail_but_release_all_slots(self):
        for code in (119, 120):
            for mode in ("load", "stage_page_save", "save_task"):
                with self.subTest(code=code, mode=mode):
                    self.io._transfer_client.LoadKvCaches.return_value = code
                    self.io._transfer_client.SaveKvCaches.return_value = (code, [])
                    self.assertEqual(self.transfer(mode, 2), [False, False])
                    self.assertEqual(self.pool._runs, [[0, 2]])

    def test_unknown_and_raised_results_isolate_whole_batch(self):
        for code in (104, 999, None, False, RuntimeError("SDK exception")):
            for mode in ("load", "stage_page_save", "save_task"):
                with self.subTest(code=code, mode=mode):
                    self.io._pools["g"] = pool = make_pool(2)
                    client = self.io._transfer_client = MagicMock()
                    if isinstance(code, Exception):
                        client.LoadKvCaches.side_effect = code
                        client.SaveKvCaches.side_effect = code
                    else:
                        client.LoadKvCaches.return_value = code
                        client.SaveKvCaches.return_value = (code, [])
                    self.assertEqual(self.transfer(mode, 2), [False, False])
                    self.assertIsNone(pool.try_acquire(1))
                    self.assertEqual(self.transfer("load"), [False])
                    self.assertEqual(
                        client.LoadKvCaches.call_count, int(mode == "load")
                    )

    def test_missing_safe_enum_never_authorizes_reuse(self):
        del self.codes.ER_SDK_ERROR_BUFFER_SAFE
        self.io._transfer_client.SaveKvCaches.return_value = (120, [])
        self.assertEqual(self.transfer("save_task"), [False])
        self.assertEqual(self.pool.try_acquire(1), 1)

    def test_malformed_results_cannot_authorize_reuse(self):
        for mode, reply in (
            ("load", 0.0),
            ("load", 119.0),
            ("save_task", {0: 119}),
            ("save_task", (0,)),
            ("save_task", (0, None)),
            ("stage_page_save", (120.0, [])),
        ):
            with self.subTest(mode=mode, reply=reply):
                pool = self.io._pools["g"] = make_pool(2)
                self.io._transfer_client.LoadKvCaches.return_value = reply
                self.io._transfer_client.SaveKvCaches.return_value = reply
                self.assertEqual(self.transfer(mode, 2), [False, False])
                self.assertIsNone(pool.try_acquire(1))
                self.copy_pages.assert_not_called()

    def test_failure_before_sdk_call_returns_storage(self):
        self.io._stage_save = MagicMock(side_effect=RuntimeError("stage failed"))
        self.assertEqual(self.transfer("stage_page_save"), [False])
        self.io._transfer_client.SaveKvCaches.assert_not_called()
        self.assertEqual(self.pool.try_acquire(2), 0)

    def _assert_fatal_device_failure(self, task_name):
        from kv_cache_manager.py_connector.test.vllm_stubs import make_connector
        from kv_cache_manager.py_connector.vllm.metadata import (
            TairKvCacheConnectorMetadata,
        )

        del self.io._stage_save, self.io.submit_task
        self.io._device_mod.Event.return_value.synchronize.side_effect = RuntimeError(
            "event"
        )
        self.io._save_stream.synchronize.side_effect = RuntimeError("stream")
        self.io._transfer_client.LoadKvCaches.return_value = 0
        worker = make_connector()
        worker._data_transfer = self.io
        client = worker._coordinator_client = MagicMock()
        worker._coordinator_server = MagicMock()
        worker._finished_save_pins = {42}
        result = MagicMock()
        args = (dt.MultiResult(1, result), 0, self.group, ["a", "b"], None, [1, 2])
        if task_name != "load_task":
            args += (MagicMock(),)
        task = getattr(self.io, task_name)
        waiter_entered = threading.Event()
        wait = self.pool._cond.wait
        with ThreadPoolExecutor(max_workers=1) as waiter:
            slot_waiters = []

            def observe_wait(*args, **kwargs):
                waiter_entered.set()
                return wait(*args, **kwargs)

            def start_slot_waiter(*args, **kwargs):
                # The device copy starts while the transfer still owns both slots.
                slot_waiters.append(
                    waiter.submit(self.pool.acquire, 2, deadline=time.monotonic() + 2)
                )
                self.assertTrue(waiter_entered.wait(timeout=1))

            self.copy_pages.side_effect = start_slot_waiter
            with patch.object(self.pool._cond, "wait", side_effect=observe_wait):
                with self.assertRaisesRegex(RuntimeError, "prove.*device access"):
                    if task_name == "stage_page_save":
                        task(*args)
                    else:
                        self.io.submit_task(task, *args).result(timeout=2)
                with self.assertRaisesRegex(RuntimeError, "staging disabled"):
                    slot_waiters[0].result(timeout=1)
        result.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "staging disabled"):
            self.pool.try_acquire(2)
        self.assertEqual(self.pool._runs, [])
        meta = TairKvCacheConnectorMetadata(epoch=1)
        for operation in (
            lambda: worker.get_finished(set(), meta),
            lambda: worker.start_load_kv(MagicMock(), meta),
            lambda: worker.wait_for_save(meta),
            lambda: self.io.submit_task(lambda: None),
            worker.build_connector_worker_meta,
            worker.shutdown,
        ):
            with self.assertRaisesRegex(RuntimeError, "prove.*device access"):
                operation()
        self.assertEqual(worker._finished_save_pins, {42})
        client.rank_drained.assert_not_called()
        worker._coordinator_server.close.assert_called_once()
        worker._coordinator_server.close_after_workers.assert_not_called()
        self.assertIn(self.io, dt._failed_device_owners)

    def test_inline_staging_double_sync_failure_blocks_device_reuse(self):
        self._assert_fatal_device_failure("stage_page_save")

    def test_async_save_double_sync_failure_blocks_device_reuse(self):
        self._assert_fatal_device_failure("save_task")

    def test_async_load_double_sync_failure_blocks_device_reuse(self):
        self._assert_fatal_device_failure("load_task")

    def test_successful_fallback_sync_allows_normal_failure_and_reuse(self):
        del self.io._stage_save
        self.io._device_mod.Event.return_value.synchronize.side_effect = RuntimeError(
            "event"
        )
        self.assertEqual(self.transfer("stage_page_save", 2), [False, False])
        self.io._save_stream.synchronize.assert_called_once()
        self.io.raise_if_device_failed()
        self.assertEqual(self.pool.try_acquire(2), 0)

    def test_sdk_exception_does_not_attempt_device_fallback(self):
        self.io._transfer_client.LoadKvCaches.side_effect = RuntimeError("sdk")
        self.io._load_stream.synchronize.side_effect = RuntimeError("stream")
        self.assertEqual(self.transfer("load", 2), [False, False])
        self.io._load_stream.synchronize.assert_not_called()
        self.io.raise_if_device_failed()
        self.assertIsNone(self.pool.try_acquire(1))

    def test_deadline_does_not_override_sdk_ownership(self):
        self.io._extra_config = MagicMock(
            sdk_get_timeout_ms=1000,
            write_transfer_reserve_seconds=2.0,
            request_timeout_seconds=1.0,
        )
        for mode in ("load", "save_task", "stage_page_save"):
            for code in (0, 119, 100):
                with self.subTest(mode=mode, code=code):
                    pool = self.io._pools["g"] = make_pool(2)
                    client = self.io._transfer_client = MagicMock()
                    with patch.object(time, "monotonic", return_value=10.0) as clock:

                        def finish(*_):
                            clock.return_value = 20.0
                            return code if mode == "load" else (code, ["u"])

                        rpc = (
                            client.LoadKvCaches
                            if mode == "load"
                            else client.SaveKvCaches
                        )
                        rpc.side_effect = finish
                        self.assertEqual(self.transfer(mode, deadline=20.0), [False])
                        rpc.assert_called_once()
                    self.copy_pages.assert_not_called()
                    self.assertEqual(pool.try_acquire(2), None if code == 100 else 0)

    def test_quarantine_wakes_waiter_across_permanent_gap(self):
        pool = make_pool(5)
        self.assertEqual([pool.acquire(n) for n in (2, 1, 2)], [0, 2, 3])
        waiting = threading.Event()
        wait = pool._cond.wait

        def signal_wait(*args, **kwargs):
            waiting.set()
            return wait(*args, **kwargs)

        with patch.object(pool._cond, "wait", signal_wait):
            future = self.io._io_executor.submit(pool.acquire, 3)
            try:
                self.assertTrue(waiting.wait(2))
                pool.quarantine(2, 1, self.io._transfer_client)
                with self.assertRaisesRegex(RuntimeError, "quarantin"):
                    future.result(timeout=2)
            finally:
                pool.release(0, 2)
                pool.release(3, 2)
        self.assertEqual(pool.try_acquire(2), 0)
        self.assertEqual(pool.try_acquire(2), 3)

    def test_unsafe_owners_outlive_manager_shutdown(self):
        self.io._transfer_client.LoadKvCaches.return_value = 104
        storage = weakref.ref(self.pool._cpu)
        client = weakref.ref(self.io._transfer_client)
        self.assertEqual(self.transfer("load"), [False])
        self.io.shutdown()
        del self.pool, self.io
        gc.collect()
        self.assertIsNotNone(storage())
        self.assertIsNotNone(client())


if __name__ == "__main__":
    unittest.main()
