#!/usr/bin/env python3

"""
Python版本的TransferClient测试
参考C++版本的transfer_client_test.cc
使用unittest框架
"""

import sys
import os
import tempfile
import ctypes
import gc
import unittest
import weakref
from kv_cache_manager.client.pybind import kvcm_py_client


class ClientErrorCodePyTest(unittest.TestCase):
    def test_read_execution_identity(self):
        trace = kvcm_py_client.TransferTraceInfo()
        self.assertEqual(trace.read_execution_id, "")
        trace.read_execution_id = "read-attempt-unique-id"
        self.assertEqual(trace.read_execution_id, "read-attempt-unique-id")

    def test_buffer_safe_error_codes(self):
        error_codes = kvcm_py_client.ClientErrorCode
        for name, value in (
            ("ER_SDK_TIMEOUT_BUFFER_SAFE", 119),
            ("ER_SDK_ERROR_BUFFER_SAFE", 120),
        ):
            with self.subTest(name=name):
                member = getattr(error_codes, name)
                self.assertEqual(member.value, value)
                self.assertIs(error_codes(value), member)
                self.assertIs(error_codes[name], member)


class TransferClientPyTest(unittest.TestCase):
    """TransferClient Python测试类"""

    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
        print(f"Using temporary directory: {self.temp_dir}")
        
        # 准备测试数据
        self.test_data1 = b"test key1"
        self.test_data2 = b"test key2"
        
        # 创建测试文件
        self.test_file1 = os.path.join(self.temp_dir, "key1")
        self.test_file2 = os.path.join(self.temp_dir, "key2")
        
        with open(self.test_file1, 'wb') as f:
            f.write(self.test_data1)
        
        with open(self.test_file2, 'wb') as f:
            f.write(self.test_data2)
        
        # 构建客户端配置
        self.client_config = f'''{{
            "instance_group": "test_group",
            "instance_id": "test_instance",
            "block_size": 16,
            "sdk_config": {{
                "thread_num": 4,
                "queue_size": 1000,
                "sdk_config": [],
                "timeout_config": {{
                    "get_timeout_ms": 10000,
                    "put_timeout_ms": 30000
                }}
            }},
            "location_spec_infos": {{
                "tp0": 1024
            }}
        }}'''
        
        # 创建InitParams
        self.init_params = self._create_init_params("tp0")
        
        # 准备locations用于后续测试
        self.uri_str_vec = [
            f"file://test_nfs/{self.test_file1}?blkid=0&size=1024",
            f"file://test_nfs/{self.test_file2}?blkid=0&size=1024"
        ]

    def _create_init_params(self, spec_name):
        """创建初始化参数"""
        
        init_params = kvcm_py_client.InitParams()
        init_params.role_type = kvcm_py_client.RoleType.WORKER
        
        # 分配内存
        buffer_size = 1024 * 1024
        buffer = ctypes.create_string_buffer(buffer_size)
        
        # 获取缓冲区的地址
        buffer_addr = ctypes.addressof(buffer)
        
        regist_span = kvcm_py_client.RegistSpan()
        regist_span.base = buffer_addr  # 使用地址值
        regist_span.size = buffer_size
        regist_span.owner = buffer
        init_params.regist_span = regist_span
        
        init_params.self_location_spec_name = spec_name
        init_params.storage_configs = f'''[
            {{
                "type": "file",
                "global_unique_name": "test_nfs",
                "storage_spec": {{
                    "root_path": "{self.temp_dir}/",
                    "key_count_per_file": 5
                }}
            }}
        ]'''
        
        return init_params

    def test_regist_span_lifetime_survives_gc(self):
        """注册内存及其持有对象在客户端生命周期内保持有效。"""

        class BufferOwner:
            def __init__(self, size):
                self.buffer = ctypes.create_string_buffer(size)

        owner = BufferOwner(1024 * 1024)
        owner_ref = weakref.ref(owner)
        init_params = self._create_init_params("tp0")
        init_params.regist_span.base = ctypes.addressof(owner.buffer)
        init_params.regist_span.owner = owner
        del owner

        gc.collect()
        self.assertIsNotNone(owner_ref())

        captured_span = init_params.regist_span
        client = kvcm_py_client.TransferClient.Create(self.client_config, init_params)
        self.assertIsNotNone(client)
        init_params.regist_span = None
        captured_span.owner = None
        del captured_span
        del init_params
        gc.collect()
        self.assertIsNotNone(owner_ref())

        del client
        gc.collect()
        self.assertIsNone(owner_ref())

    def test_create_with_valid_shared_memory_fd(self):
        """fd、base 和 size 同时有效时使用共享内存接口。"""

        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(self.init_params.regist_span.size)
            self.init_params.regist_span.fd = shared_memory_file.fileno()
            client = kvcm_py_client.TransferClient.Create(self.client_config, self.init_params)
            self.assertIsNotNone(client)

    def test_reject_partial_shared_memory_registration(self):
        """只提供部分共享内存字段时创建失败。"""

        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(self.init_params.regist_span.size)
            self.init_params.regist_span.fd = shared_memory_file.fileno()
            self.init_params.regist_span.base = 0
            client = kvcm_py_client.TransferClient.Create(self.client_config, self.init_params)
            self.assertIsNone(client)

        self.init_params.regist_span.fd = -2
        client = kvcm_py_client.TransferClient.Create(self.client_config, self.init_params)
        self.assertIsNone(client)

    @staticmethod
    def _make_regist_span(address, owner, size, fd):
        span = kvcm_py_client.RegistSpan()
        span.base = address
        span.size = size
        span.fd = fd
        span.owner = owner
        return span

    def test_create_with_multiple_regist_spans(self):
        """regist_spans 里的每一段都随 Create 交给后端。"""

        segment_size = 4096
        owners = [ctypes.create_string_buffer(segment_size) for _ in range(2)]
        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(segment_size)
            init_params = self._create_init_params("tp0")
            init_params.regist_spans = [
                self._make_regist_span(ctypes.addressof(owner), owner, segment_size, shared_memory_file.fileno())
                for owner in owners
            ]
            client = kvcm_py_client.TransferClient.Create(self.client_config, init_params)
            self.assertIsNotNone(client)

    def test_single_segment_regist_spans_create_a_client(self):
        """只设 1 段 regist_spans：等同旧单段入口，创建路径照旧。"""

        segment_size = 4096
        owner = ctypes.create_string_buffer(segment_size)
        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(segment_size)
            init_params = self._create_init_params("tp0")
            init_params.regist_span = None
            init_params.regist_spans = [
                self._make_regist_span(ctypes.addressof(owner), owner, segment_size, shared_memory_file.fileno())
            ]
            client = kvcm_py_client.TransferClient.Create(self.client_config, init_params)
            self.assertIsNotNone(client)
            self.assertEqual(len(client._regist_spans), 1)

    def test_multiple_regist_spans_do_not_collapse_into_a_singular_span(self):
        """多段列表不合成单数（单区域后端只认显式单数或恰好 1 段）。"""

        segment_size = 4096
        owners = [ctypes.create_string_buffer(segment_size) for _ in range(2)]
        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(segment_size)
            init_params = self._create_init_params("tp0")
            init_params.regist_span = None
            init_params.regist_spans = [
                self._make_regist_span(ctypes.addressof(owner), owner, segment_size, shared_memory_file.fileno())
                for owner in owners
            ]
            client = kvcm_py_client.TransferClient.Create(self.client_config, init_params)
            self.assertIsNotNone(client)
            self.assertEqual(len(client._regist_spans), 2)

    def test_explicit_singular_span_stays_separate_from_regist_spans(self):
        """两者都设：列表驱动 host 段通道，显式单数原样保留给只认单数的后端。"""

        segment_size = 4096
        owners = [ctypes.create_string_buffer(segment_size) for _ in range(2)]
        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(segment_size)
            init_params = self._create_init_params("tp0")
            init_params.regist_spans = [
                self._make_regist_span(ctypes.addressof(owner), owner, segment_size, shared_memory_file.fileno())
                for owner in owners
            ]
            client = kvcm_py_client.TransferClient.Create(self.client_config, init_params)
            self.assertIsNotNone(client)
            self.assertEqual(len(client._regist_spans), 2)

    def test_explicit_singular_span_owner_survives_gc_with_regist_spans(self):
        """两者都设：单数那段的内存也要活到 client 销毁（它不在多段列表里）。"""

        class BufferOwner:
            def __init__(self, size):
                self.buffer = ctypes.create_string_buffer(size)

        segment_size = 4096
        singular_owner = BufferOwner(segment_size)
        singular_ref = weakref.ref(singular_owner)
        list_owners = [BufferOwner(segment_size) for _ in range(2)]
        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(segment_size)
            init_params = self._create_init_params("tp0")
            singular_span = self._make_regist_span(
                ctypes.addressof(singular_owner.buffer), singular_owner, segment_size, shared_memory_file.fileno()
            )
            init_params.regist_span = singular_span
            init_params.regist_spans = [
                self._make_regist_span(ctypes.addressof(owner.buffer), owner, segment_size, shared_memory_file.fileno())
                for owner in list_owners
            ]
            client = kvcm_py_client.TransferClient.Create(self.client_config, init_params)
            self.assertIsNotNone(client)
            self.assertEqual(len(client._regist_spans), 2)

            singular_span.owner = None
            init_params.regist_span = None
            init_params.regist_spans = []
            del init_params, list_owners, singular_owner
            gc.collect()
            self.assertIsNotNone(singular_ref())

            del client
            gc.collect()
            self.assertIsNone(singular_ref())

    def test_regist_spans_wins_over_singular_regist_span(self):
        """regist_spans 非空时忽略单数 regist_span。"""

        segment_size = 4096
        owner = ctypes.create_string_buffer(segment_size)
        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(segment_size)
            init_params = self._create_init_params("tp0")
            init_params.regist_spans = [
                self._make_regist_span(ctypes.addressof(owner), owner, segment_size, shared_memory_file.fileno())
            ]
            # 单数段是非法注册（base 为空），若仍被采用 Create 会失败。
            init_params.regist_span.base = 0
            init_params.regist_span.fd = shared_memory_file.fileno()
            client = kvcm_py_client.TransferClient.Create(self.client_config, init_params)
            self.assertIsNotNone(client)

    def test_invalid_trailing_regist_span_fails_create(self):
        """列表里靠后的段同样被校验，说明不是只取了第一段。"""

        segment_size = 4096
        owner = ctypes.create_string_buffer(segment_size)
        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(segment_size)
            init_params = self._create_init_params("tp0")
            invalid_span = self._make_regist_span(
                ctypes.addressof(owner), owner, segment_size, shared_memory_file.fileno()
            )
            # base 为空：非法段，必须让 Create 失败。
            invalid_span.base = 0
            init_params.regist_spans = [
                self._make_regist_span(ctypes.addressof(owner), owner, segment_size, shared_memory_file.fileno()),
                invalid_span,
            ]
            with self.assertRaises(ValueError) as raised:
                kvcm_py_client.TransferClient.Create(self.client_config, init_params)
            self.assertIn("regist_spans[1]", str(raised.exception))
            self.assertIn("base", str(raised.exception))

    def test_empty_regist_span_entries_are_skipped(self):
        """完全默认的条目等于"这一条没有"，其余段照常交出。"""

        segment_size = 4096
        owner = ctypes.create_string_buffer(segment_size)
        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(segment_size)
            init_params = self._create_init_params("tp0")
            init_params.regist_spans = [
                kvcm_py_client.RegistSpan(),
                self._make_regist_span(ctypes.addressof(owner), owner, segment_size, shared_memory_file.fileno()),
            ]
            client = kvcm_py_client.TransferClient.Create(self.client_config, init_params)
            self.assertIsNotNone(client)

    def test_none_regist_span_entries_are_skipped(self):
        """None 占位不算一段：有效段照常交出，Create 不因占位失败。"""

        segment_size = 4096
        owner = ctypes.create_string_buffer(segment_size)
        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(segment_size)
            valid_span = self._make_regist_span(
                ctypes.addressof(owner), owner, segment_size, shared_memory_file.fileno()
            )
            for regist_spans in ([valid_span, None], [None, valid_span]):
                init_params = self._create_init_params("tp0")
                init_params.regist_span = None
                init_params.regist_spans = regist_spans
                client = kvcm_py_client.TransferClient.Create(self.client_config, init_params)
                self.assertIsNotNone(client)
                self.assertEqual(len(client._regist_spans), 2)

    def test_missing_fd_regist_span_fails_create(self):
        """base/size 有值但 fd 未给：不能静默丢弃，必须报错并指出第几段。"""

        segment_size = 4096
        owner = ctypes.create_string_buffer(segment_size)
        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(segment_size)
            init_params = self._create_init_params("tp0")
            init_params.regist_span = None
            init_params.regist_spans = [
                self._make_regist_span(ctypes.addressof(owner), owner, segment_size, shared_memory_file.fileno()),
                self._make_regist_span(ctypes.addressof(owner), owner, segment_size, -1),
            ]
            with self.assertRaises(ValueError) as raised:
                kvcm_py_client.TransferClient.Create(self.client_config, init_params)
            self.assertIn("regist_spans[1]", str(raised.exception))
            self.assertIn("fd", str(raised.exception))

    def test_zero_size_regist_span_fails_create(self):
        """fd 有了但 size 为 0：同样必须报错。"""

        segment_size = 4096
        owner = ctypes.create_string_buffer(segment_size)
        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(segment_size)
            init_params = self._create_init_params("tp0")
            init_params.regist_span = None
            init_params.regist_spans = [
                self._make_regist_span(ctypes.addressof(owner), owner, 0, shared_memory_file.fileno()),
            ]
            with self.assertRaises(ValueError) as raised:
                kvcm_py_client.TransferClient.Create(self.client_config, init_params)
            self.assertIn("regist_spans[0]", str(raised.exception))
            self.assertIn("size", str(raised.exception))

    def test_regist_spans_owners_survive_gc(self):
        """每个段的持有对象在客户端生命周期内保持有效。"""

        class BufferOwner:
            def __init__(self, size):
                self.buffer = ctypes.create_string_buffer(size)

        segment_size = 4096
        owners = [BufferOwner(segment_size) for _ in range(2)]
        owner_refs = [weakref.ref(owner) for owner in owners]
        with tempfile.TemporaryFile() as shared_memory_file:
            shared_memory_file.truncate(segment_size)
            init_params = self._create_init_params("tp0")
            spans = [
                self._make_regist_span(
                    ctypes.addressof(owner.buffer), owner, segment_size, shared_memory_file.fileno()
                )
                for owner in owners
            ]
            init_params.regist_spans = spans
            client = kvcm_py_client.TransferClient.Create(self.client_config, init_params)
            self.assertIsNotNone(client)

            for span in spans:
                span.owner = None
            init_params.regist_spans = []
            del spans, owners
            gc.collect()
            for owner_ref in owner_refs:
                self.assertIsNotNone(owner_ref())

            del client
            gc.collect()
            for owner_ref in owner_refs:
                self.assertIsNone(owner_ref())

    def test_missing_read_proof_is_not_safe(self):
        client = kvcm_py_client.TransferClient.Create(self.client_config, self.init_params)
        self.assertIsNotNone(client)
        self.assertFalse(client.QueryReadBufferSafety("missing", 1))
        self.assertFalse(client.QueryReadBufferSafetyWithTimeout("missing", 100))
        client.DiscardReadRecovery("missing")
        self.assertFalse(client.QueryReadBufferSafetyWithTimeout("missing", 100))

    def test_read_query_timeout_validation(self):
        client = kvcm_py_client.TransferClient.Create(self.client_config, self.init_params)
        self.assertIsNotNone(client)
        for timeout in (0, -1, 60001):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                client.QueryReadBufferSafetyWithTimeout("missing", timeout)

    def tearDown(self):
        """测试后清理"""
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_create_client_success(self):
        """测试1: 正常创建客户端"""
        
        client = kvcm_py_client.TransferClient.Create(self.client_config, self.init_params)
        self.assertIsNotNone(client, "TransferClient should be created successfully")

    def test_create_client_with_invalid_config(self):
        """测试2: 使用无效配置创建客户端"""
        
        invalid_config = "{}"
        client = kvcm_py_client.TransferClient.Create(invalid_config, self.init_params)
        self.assertIsNone(client, "TransferClient should return None for invalid config")

    def test_create_client_with_empty_location_spec_name(self):
        """测试3: 使用空的location spec name创建客户端"""
        
        init_params_empty_spec = kvcm_py_client.InitParams()
        init_params_empty_spec.role_type = kvcm_py_client.RoleType.WORKER
        
        # 分配内存
        buffer_size = 1024 * 1024
        buffer = ctypes.create_string_buffer(buffer_size)
        buffer_addr = ctypes.addressof(buffer)
        
        regist_span = kvcm_py_client.RegistSpan()
        regist_span.base = buffer_addr
        regist_span.size = buffer_size
        init_params_empty_spec.regist_span = regist_span
        init_params_empty_spec.self_location_spec_name = ""
        init_params_empty_spec.storage_configs = self.init_params.storage_configs
        
        client = kvcm_py_client.TransferClient.Create(self.client_config, init_params_empty_spec)
        self.assertIsNone(client, "TransferClient should return None for empty spec name")

    def test_create_client_with_wrong_role_type(self):
        """测试4: 使用不支持的角色类型创建客户端"""
        
        init_params_wrong_role = kvcm_py_client.InitParams()
        init_params_wrong_role.role_type = kvcm_py_client.RoleType.SCHEDULER
        
        # 分配内存
        buffer_size = 1024 * 1024
        buffer = ctypes.create_string_buffer(buffer_size)
        buffer_addr = ctypes.addressof(buffer)
        
        regist_span = kvcm_py_client.RegistSpan()
        regist_span.base = buffer_addr
        regist_span.size = buffer_size
        init_params_wrong_role.regist_span = regist_span
        init_params_wrong_role.self_location_spec_name = "tp0"
        init_params_wrong_role.storage_configs = self.init_params.storage_configs
        
        client = kvcm_py_client.TransferClient.Create(self.client_config, init_params_wrong_role)
        self.assertIsNone(client, "TransferClient should return None for wrong role type")

    def test_create_with_empty_address(self):
        """测试5: 使用空地址创建客户端"""
        
        
        # 创建不包含地址信息的配置
        client_config = '''{
            "instance_group": "group",
            "instance_id": "instance",
            "block_size": 128,
            "sdk_config": {},
            "model_deployment": {
                "model_name": "test_model",
                "dtype": "FP8",
                "use_mla": false,
                "tp_size": 1,
                "dp_size": 1,
                "pp_size": 1
            },
            "location_spec_infos": {
                "tp0": 1024
            }
        }'''
        
        client = kvcm_py_client.TransferClient.Create(client_config, self.init_params)
        self.assertIsNotNone(client, "TransferClient should be created successfully with empty address")

    def test_load_kv_caches(self):
        """测试6: 加载KV缓存"""
        
        
        client = kvcm_py_client.TransferClient.Create(self.client_config, self.init_params)
        self.assertIsNotNone(client, "TransferClient should be created successfully")
        
        # 创建BlockBuffers
        block_buffers = [kvcm_py_client.BlockBuffer(), kvcm_py_client.BlockBuffer()]
        
        result = client.LoadKvCaches(self.uri_str_vec, block_buffers)
        self.assertEqual(result, kvcm_py_client.ClientErrorCode.ER_OK, 
                         "LoadKvCaches should return ER_OK")

    def test_save_kv_caches(self):
        """测试7: 保存KV缓存"""
        
        
        client = kvcm_py_client.TransferClient.Create(self.client_config, self.init_params)
        self.assertIsNotNone(client, "TransferClient should be created successfully")
        
        # 创建BlockBuffers
        block_buffers = [kvcm_py_client.BlockBuffer(), kvcm_py_client.BlockBuffer()]
        
        result = client.SaveKvCaches(self.uri_str_vec, block_buffers)
        
        self.assertEqual(result[0], kvcm_py_client.ClientErrorCode.ER_OK, 
                         "SaveKvCaches should return ER_OK")
        self.assertEqual(len(result[1]), len(self.uri_str_vec), 
                         "SaveKvCaches should return uri_str_vec size results")

    def test_empty_locations(self):
        """测试8: 空位置列表测试"""
        
        
        client = kvcm_py_client.TransferClient.Create(self.client_config, self.init_params)
        self.assertIsNotNone(client, "TransferClient should be created successfully")
        
        # 空的位置列表和缓冲区列表
        empty_locations = []
        empty_block_buffers = []
        
        # 测试LoadKvCaches
        result_load = client.LoadKvCaches(empty_locations, empty_block_buffers)
        self.assertEqual(result_load, kvcm_py_client.ClientErrorCode.ER_SDK_ERROR_BUFFER_SAFE)
        
        # 测试SaveKvCaches
        result_save = client.SaveKvCaches(empty_locations, empty_block_buffers)
        self.assertEqual(result_save[0], kvcm_py_client.ClientErrorCode.ER_SDK_ERROR_BUFFER_SAFE)
        self.assertTrue(len(result_save[1]) == 0, 
                        "SaveKvCaches should return empty results for empty uri_str_vec")

    def test_many_locations(self):
        """测试9: 大量位置列表测试"""
        
        
        client = kvcm_py_client.TransferClient.Create(self.client_config, self.init_params)
        self.assertIsNotNone(client, "TransferClient should be created successfully")
        
        # 创建大量位置和缓冲区
        uri_str_vec = []
        block_buffers = []
        
        for i in range(100):
            uri_str = f"file://test_nfs/{self.temp_dir}/key_{i}?blkid=0&size=1024"
            # 创建临时文件
            temp_file = os.path.join(self.temp_dir, f"key_{i}")
            with open(temp_file, 'wb') as f:
                f.write(f"test data for key_{i}".encode())
            
            uri_str_vec.append(uri_str)
            block_buffers.append(kvcm_py_client.BlockBuffer())
        
        # 测试SaveKvCaches
        result = client.SaveKvCaches(uri_str_vec, block_buffers)
        self.assertEqual(result[0], kvcm_py_client.ClientErrorCode.ER_OK, 
                         "SaveKvCaches should return ER_OK for many uri_str_vec")
        self.assertEqual(len(result[1]), len(uri_str_vec), 
                         "SaveKvCaches should return correct number of results")

    def test_mismatched_locations_and_buffers(self):
        """测试10: 位置和缓冲区数量不匹配测试"""
        
        
        client = kvcm_py_client.TransferClient.Create(self.client_config, self.init_params)
        self.assertIsNotNone(client, "TransferClient should be created successfully")
        
        # 创建只有一个缓冲区，但有两个位置的情况
        block_buffers = [kvcm_py_client.BlockBuffer()]  # 只有一个缓冲区
        
        result = client.LoadKvCaches(self.uri_str_vec, block_buffers)
        self.assertEqual(result, kvcm_py_client.ClientErrorCode.ER_SDK_ERROR_BUFFER_SAFE)

    def test_block_buffer_usage(self):
        """测试11: BlockBuffer使用测试"""
        
        
        client = kvcm_py_client.TransferClient.Create(self.client_config, self.init_params)
        self.assertIsNotNone(client, "TransferClient should be created successfully")
        
        # 获取测试数据长度
        len1 = len(self.test_data1)
        len2 = len(self.test_data2)
        
        # 创建内存缓冲区
        total_size = 1024 * 1024
        get_buffer = (ctypes.c_char * total_size)()
        
        # 复制测试数据到缓冲区
        ctypes.memmove(get_buffer, self.test_data1, len1)
        ctypes.memmove(ctypes.addressof(get_buffer) + len1, self.test_data2, len2)
        
        # 创建BlockBuffer
        buffer1 = kvcm_py_client.BlockBuffer()
        buffer2 = kvcm_py_client.BlockBuffer()
        
        # 配置buffer1
        iov1 = kvcm_py_client.Iov()
        iov1.type = kvcm_py_client.MemoryType.CPU
        iov1.base = ctypes.addressof(get_buffer)
        iov1.size = len1
        iov1.ignore = False
        buffer1.iovs = [iov1]  # 直接赋值列表
        
        # 配置buffer2
        iov2 = kvcm_py_client.Iov()
        iov2.type = kvcm_py_client.MemoryType.CPU
        iov2.base = ctypes.addressof(get_buffer) + len1
        iov2.size = len2
        iov2.ignore = False
        buffer2.iovs = [iov2]  # 直接赋值列表
        
        block_buffers = [buffer1, buffer2]
        
        # 加载KV缓存
        result = client.LoadKvCaches(self.uri_str_vec, block_buffers)
        self.assertEqual(result, kvcm_py_client.ClientErrorCode.ER_OK, 
                         "LoadKvCaches should return ER_OK")
        
        # 验证数据是否正确加载
        # 从缓冲区中读取数据并验证
        loaded_data1 = ctypes.string_at(get_buffer, len1)
        loaded_data2 = ctypes.string_at(ctypes.addressof(get_buffer) + len1, len2)
        
        self.assertEqual(loaded_data1, self.test_data1, 
                         f"Loaded data1 {loaded_data1} does not match original {self.test_data1}")
        self.assertEqual(loaded_data2, self.test_data2, 
                         f"Loaded data2 {loaded_data2} does not match original {self.test_data2}")
        
        # 额外验证：检查缓冲区中的数据是否与预期一致
        # 通过切片方式验证
        buffer_bytes = bytearray(get_buffer)
        original_combined = self.test_data1 + self.test_data2
        self.assertEqual(buffer_bytes[:len(original_combined)], original_combined,
                         "Combined buffer content does not match original data")


if __name__ == '__main__':
    # 运行测试
    unittest.main()
