#!/usr/bin/env python3
"""kvcm_event_sidecar 的单元测试(纯 stdlib unittest,无网络依赖)。

覆盖历次评审暴露的核心场景:
  - 不透明快照令牌(禁止数值比较,只信任 snapshot_required)      R3-2
  - 多日志事件计数累加(而非覆盖)                                R3-3/4
  - HTTP 200 但业务失败 → BusinessReject(retry_after_ms 字符串兼容) R1-P1-2
  - 响应截断 IncompleteRead → 归类为可重试传输错误(不致命)        R4-P2-1
  - 心跳载荷必须携带 heartbeat 参数(oneof 未设 → INVALID_ARGUMENT) 线上边界
  - 墓碑恢复载荷使用 EVENT_NODE_REGISTER + mediums                线上边界
  - DUPLICATE_ENTITY 时核对已注册实例配置一致性                   R2-P2-2

运行: python3 test_kvcm_event_sidecar.py -v
"""

import http.client
import importlib.util
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SIDE = os.path.join(_HERE, "kvcm_event_sidecar.py")

os.environ.setdefault("KVCM_SPILL_ROOTS", "/tmp/kvcm-sidecar-test-spill")
os.environ.setdefault("KVCM_ENGINE_LOGS", "")

spec = importlib.util.spec_from_file_location("kvcm_event_sidecar", _SIDE)
side = importlib.util.module_from_spec(spec)
spec.loader.exec_module(side)


class FakeResp:
    """urlopen 的最小替身:HTTP 200 + 可编的响应体。"""

    def __init__(self, body):
        self._body = body if isinstance(body, bytes) else body.encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _post_with_fake(mod, fake_body_or_exc):
    """把 mod 的 urlopen 替换为返回 fake 响应/抛指定异常的桩,返回调用记录。"""
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(json.loads(req.data.decode()))
        if isinstance(fake_body_or_exc, Exception):
            raise fake_body_or_exc
        return FakeResp(fake_body_or_exc)

    return calls, fake_urlopen


class ConsumeResponseTest(unittest.TestCase):
    """R3-2:committed_snapshot_version 是不透明令牌,禁止排序比较。"""

    def setUp(self):
        self.state = {"csv_version": "", "seen_csv": False}

    def test_stores_token_as_string_without_numeric_compare(self):
        # 含字母的 token:int() 会崩/丢弃,现在必须原样存字符串
        r = {"committed_snapshot_version": "a1b2c3d4"}
        self.assertFalse(side.consume_response(r, self.state))
        self.assertEqual(self.state["csv_version"], "a1b2c3d4")

    def test_numeric_regression_does_not_trigger_reset(self):
        # 纯数字"回退"(90000000 → 10000000)不得误判为服务端重置
        self.state.update({"csv_version": "90000000", "seen_csv": True})
        before = side.STATS["server_resets"]
        r = {"committed_snapshot_version": "10000000"}
        self.assertFalse(side.consume_response(r, self.state))
        self.assertEqual(side.STATS["server_resets"], before)

    def test_snapshot_required_is_the_only_reconcile_signal(self):
        before = side.STATS["server_resets"]
        r = {"snapshot_required": True, "committed_snapshot_version": ""}
        self.assertTrue(side.consume_response(r, self.state))
        self.assertEqual(side.STATS["server_resets"], before + 1)


class LogCounterTest(unittest.TestCase):
    """R3-3/4:KVCM_ENGINE_LOGS 多文件时计数累加,而非覆盖。"""

    def test_accumulates_across_logs(self):
        with tempfile.TemporaryDirectory() as td:
            a = os.path.join(td, "a.log")
            b = os.path.join(td, "b.log")
            with open(a, "w") as f:
                f.write("spilled spilled spilled restored")
            with open(b, "w") as f:
                f.write("spilled parked parked parked")
            side.ENGINE_LOGS = [a, b]
            park, spill, restore = side.count_engine_log_events()
        # a: 3 spilled / 1 restored ; b: 1 spilled / 3 parked
        self.assertEqual(spill, 4)
        self.assertEqual(restore, 1)
        self.assertEqual(park, 3)


class BlocksPayloadTest(unittest.TestCase):
    def test_uri_format_and_stable_key(self):
        files = [("/data/spill/conv-1.session", 1234)]
        blocks = side._blocks_payload(files)
        self.assertEqual(len(blocks), 1)
        b = blocks[0]
        self.assertTrue(int(b["block_key"]) > 0)
        self.assertLess(int(b["block_key"]), 2 ** 62)
        self.assertTrue(b["specs"][0]["uri"].startswith("event_report://sidecar/ssd/"))
        self.assertIn("size=1234", b["specs"][0]["uri"])
        # 稳定性:同路径同 key
        again = side._blocks_payload(files)[0]["block_key"]
        self.assertEqual(again, b["block_key"])


class PostBusinessRejectTest(unittest.TestCase):
    """R1-P1-2:HTTP 200 但 header.status 非 OK → BusinessReject。"""

    def _run_post(self, body):
        calls, fake = _post_with_fake(side, body)
        with mock.patch.object(side.urllib.request, "urlopen", fake):
            return calls, side._post(side.KVCM_META, "/api/reportEvent", {
                "instance_id": "i", "host_ip_port": "h:1",
                "storage_type": "ST_EVENT_REPORT_L2", "events": [],
            })

    def test_rate_limited_with_string_retry_after(self):
        body = json.dumps({
            "header": {"status": {"code": "SNAPSHOT_RATE_LIMITED",
                                  "message": "cooldown"}},
            "retry_after_ms": "5000",   # 线上实测:数字以字符串返回
        })
        with self.assertRaises(side.BusinessReject) as ctx:
            self._run_post(body)
        self.assertEqual(ctx.exception.code, "SNAPSHOT_RATE_LIMITED")
        self.assertEqual(ctx.exception.retry_after_ms, "5000")
        # 退避计算可兼容字符串:float("5000")/1000
        self.assertEqual(float(ctx.exception.retry_after_ms or 0) / 1000.0, 5.0)

    def test_ok_passes_through_with_opaque_token(self):
        body = json.dumps({
            "header": {"status": {"code": "OK", "message": ""}},
            "committed_snapshot_version": "f00ba12",
            "snapshot_required": False,
        })
        _, r = self._run_post(body)
        self.assertEqual(r["committed_snapshot_version"], "f00ba12")

    def test_incomplete_read_is_transport_class(self):
        # R4-P2-1:IncompleteRead 属 HTTPException 族;_post 将其转为
        # URLError(可重试传输失败),且 __cause__ 保留原始 IncompleteRead
        self.assertTrue(issubclass(http.client.IncompleteRead,
                                   http.client.HTTPException))
        try:
            _, fake = _post_with_fake(
                side, http.client.IncompleteRead("truncated"))
            with mock.patch.object(side.urllib.request, "urlopen", fake):
                side._post(side.KVCM_META, "/api/reportEvent", {
                    "instance_id": "i", "host_ip_port": "h:1",
                    "storage_type": "ST_EVENT_REPORT_L2", "events": [],
                })
            self.fail("应抛出 URLError")
        except urllib.error.URLError as e:
            self.assertIsInstance(e.__cause__, http.client.IncompleteRead)

    def test_health_swallows_incomplete_read(self):
        # R4-P2-1:kvcm_health 遇截断响应返回 None(不可达),不崩溃
        _, fake = _post_with_fake(side, http.client.IncompleteRead("truncated"))
        with mock.patch.object(side.urllib.request, "urlopen", fake):
            self.assertIsNone(side.kvcm_health())
            self.assertEqual(side.STATS["kvcm_up"], 0)


class HeartbeatPayloadTest(unittest.TestCase):
    """线上边界:EVENT_HEARTBEAT 必须携带 heartbeat 参数(oneof 未设 → INVALID_ARGUMENT)。"""

    def test_heartbeat_carries_params(self):
        calls, fake = _post_with_fake(side, json.dumps({
            "header": {"status": {"code": "OK"}}, "committed_snapshot_version": "ab12",
        }))
        with mock.patch.object(side.urllib.request, "urlopen", fake):
            side.send_heartbeat([("/x/f", 10)])
        body = calls[0]
        ev = body["events"][0]
        self.assertEqual(ev["event_type"], "EVENT_HEARTBEAT")
        self.assertIn("heartbeat", ev)                       # oneof 必须设置
        self.assertIn("files", ev["heartbeat"]["system_status"])


class NodeRegisterPayloadTest(unittest.TestCase):
    """线上边界:墓碑恢复用 EVENT_NODE_REGISTER + mediums(心跳/快照清不掉墓碑)。"""

    def test_node_register_carries_mediums(self):
        calls, fake = _post_with_fake(side, json.dumps({
            "header": {"status": {"code": "OK"}},
        }))
        with mock.patch.object(side.urllib.request, "urlopen", fake):
            side.send_node_register()
        ev = calls[0]["events"][0]
        self.assertEqual(ev["event_type"], "EVENT_NODE_REGISTER")
        self.assertIn("ssd", ev["node_register"]["mediums"])


class VerifyExistingInstanceTest(unittest.TestCase):
    """R2-P2-2:DUPLICATE_ENTITY 必须核对配置一致性,不得吞掉配置冲突。"""

    def _info(self, model, dtype, group):
        return json.dumps({
            "header": {"status": {"code": "OK"}},
            "instance_info": [{
                "instance_group_name": group,
                "instance_id": side.INSTANCE,
                "model_deployment": {"model_name": model, "dtype": dtype},
            }],
        })

    def _verify(self, body):
        _, fake = _post_with_fake(side, body)
        with mock.patch.object(side.urllib.request, "urlopen", fake):
            return side.verify_existing_instance_matches()

    def test_matching_config_is_accepted(self):
        self.assertTrue(self._verify(self._info(
            side.deployment_payload()["model_name"],
            side.deployment_payload()["dtype"], side.GROUP)))

    def test_model_mismatch_is_rejected(self):
        self.assertFalse(self._verify(self._info(
            "different-model", side.deployment_payload()["dtype"], side.GROUP)))

    def test_group_mismatch_is_rejected(self):
        self.assertFalse(self._verify(self._info(
            side.deployment_payload()["model_name"],
            side.deployment_payload()["dtype"], "other_group")))




class ItemResultsGateTest(unittest.TestCase):
    """header OK 但 item_results 项级失败 → 必须按业务拒绝处理(R1 遗留承诺)。"""

    def _run(self, body):
        calls, fake = _post_with_fake(side, json.dumps(body))
        with mock.patch.object(side.urllib.request, "urlopen", fake):
            return calls, side._post(side.KVCM_META, "/api/reportEvent", {
                "instance_id": "i", "host_ip_port": "h:1",
                "storage_type": "ST_EVENT_REPORT_L2", "events": [],
            })

    def test_item_failure_raises_even_when_header_ok(self):
        body = {
            "header": {"status": {"code": "OK"}},
            "item_results": [{"status": {"code": "NODE_NOT_REGISTERED",
                                         "message": "stale"}}],
        }
        with self.assertRaises(side.BusinessReject) as ctx:
            self._run(body)
        self.assertEqual(ctx.exception.code, "NODE_NOT_REGISTERED")

    def test_item_results_all_ok_passes(self):
        body = {
            "header": {"status": {"code": "OK"}},
            "item_results": [{"status": {"code": "OK"}}],
        }
        _, r = self._run(body)
        self.assertEqual(r["header"]["status"]["code"], "OK")


class IncrementalEventsTest(unittest.TestCase):
    """增量通道:ADD/DELETE 无快照冷却,瞬态文件一个周期内入账。"""

    def test_incremental_add_and_delete_payloads(self):
        known = {"/data/spill/old.session": 100,
                 "/data/spill/gone.session": 300}
        current = {"/data/spill/new.session": 222, "/data/spill/old.session": 100}
        adds = [(p, s) for p, s in current.items()
                if p not in known or known[p] != s]
        dels = [p for p in known if p not in current]
        self.assertEqual([p for p, _ in adds], ["/data/spill/new.session"])
        self.assertEqual(dels, ["/data/spill/gone.session"])

        calls, fake = _post_with_fake(side, json.dumps({
            "header": {"status": {"code": "OK"}}}))
        with mock.patch.object(side.urllib.request, "urlopen", fake):
            side.report_incremental(adds, dels)
        body = calls[0]
        evs = body["events"]
        self.assertEqual(evs[0]["event_type"], "EVENT_BLOCK_ADD")
        add = evs[0]["block_add"]
        self.assertEqual(add["medium"], "ssd")
        self.assertTrue(int(add["block_key"]) > 0)
        self.assertTrue(add["specs"][0]["uri"].startswith(
            "event_report://sidecar/ssd/"))
        self.assertIn("size=222", add["specs"][0]["uri"])
        self.assertEqual(evs[1]["event_type"], "EVENT_BLOCK_DELETE")
        dele = evs[1]["block_delete"]
        self.assertEqual(dele["medium"], "ssd")
        self.assertEqual(dele["spec_names"], [side.SPEC_NAME])

    def test_size_change_readds_block(self):
        # 同 key 尺寸变化 → 重新 ADD 覆盖(EventReport 同 key 语义),无需 DELETE
        known = {"/data/spill/f.session": 100}
        current = {"/data/spill/f.session": 250}
        adds = [(p, s) for p, s in current.items()
                if p not in known or known[p] != s]
        dels = [p for p in known if p not in current]
        self.assertEqual(adds, [("/data/spill/f.session", 250)])
        self.assertEqual(dels, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
