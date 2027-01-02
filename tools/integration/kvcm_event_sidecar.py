#!/usr/bin/env python3
"""kvcm_event_sidecar -- 外部引擎会话缓存 ⇄ Tair KVCache(KVCM) 账本桥 (v1.3).

职责:
  1. 扫描引擎会话缓存落盘目录(spill roots),维护文件清单;
  2. 以 EventReport 订阅者身份向 KVCM 汇报缓存状态:
     - 启动/周期对账/服务端要求时发 EVENT_BLOCK_SNAPSHOT(权威全量,有 30s 冷却);
     - 清单变化发 EVENT_BLOCK_ADD / EVENT_BLOCK_DELETE 增量(无冷却,瞬态文件
       在一个扫描周期内即可入账——快照通道做不到这一点);
     - 周期性 EVENT_HEARTBEAT(独立于目录变化;默认 EventReport 存储的 liveness
       超时 30s,快照/数据事件不刷新 reporter 存活,不发心跳会被判失活并 GC);
  3. 信任边界:
     - KVCM 的 HTTP 200 不代表业务成功——校验 header.status.code **且**
       逐项校验 item_results(部分失败时 header 可能 OK 但项级带错误码);
     - 失败时保留待发清单,按 retry_after_ms 与本地退避取大者重试;
     - committed_snapshot_version 是不透明随机令牌(禁止排序比较),只存
       字符串观测;对账只信任显式信号 snapshot_required;
  4. 墓碑恢复:reporter 失活成 liveness-cleanup 墓碑后,心跳/快照都会报
     NODE_NOT_REGISTERED——只有 EVENT_NODE_REGISTER 能清,收到该码即补发;
  5. 暴露轻量 Prometheus 指标(默认 :9402/metrics);
  6. KVCM 不可用时指数退避重试,绝不影响引擎(纯旁路)。

用法: KVCM_SPILL_ROOTS=/data/spill python3 kvcm_event_sidecar.py [--once] [--interval 1]
依赖: 仅 Python3 标准库。
"""

import argparse
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ---------------- 配置(环境变量可覆盖) ----------------
KVCM_META = os.environ.get("KVCM_META_HTTP", "http://127.0.0.1:6382")
KVCM_ADMIN = os.environ.get("KVCM_ADMIN_HTTP", "http://127.0.0.1:6492")
GROUP = os.environ.get("KVCM_GROUP", "engine_group")
INSTANCE = os.environ.get("KVCM_INSTANCE", "external-engine")
HOST_IP_PORT = os.environ.get("KVCM_HOST_IP_PORT", "127.0.0.1:8000")
STORAGE_TYPE = os.environ.get("KVCM_STORAGE_TYPE", "ST_EVENT_REPORT_L2")
SPEC_NAME = os.environ.get("KVCM_SPEC_NAME", "spill0")
MEDIUM = os.environ.get("KVCM_MEDIUM", "ssd")
BLOCK_SIZE_TOKENS = int(os.environ.get("KVCM_BLOCK_SIZE", "16"))
METRICS_PORT = int(os.environ.get("KVCM_SIDECAR_METRICS_PORT", "9402"))
HEARTBEAT_INTERVAL_S = float(os.environ.get("KVCM_HEARTBEAT_INTERVAL_S", "15"))
SNAPSHOT_PERIOD_S = float(os.environ.get("KVCM_SNAPSHOT_PERIOD_S", "300"))
SPILL_ROOTS = [p for p in os.environ.get("KVCM_SPILL_ROOTS", "").split(":") if p]
ENGINE_LOGS = [p for p in os.environ.get("KVCM_ENGINE_LOGS", "").split(":") if p]

STATS = {
    "files": 0, "bytes": 0, "events_sent": 0, "snapshots": 0,
    "adds": 0, "dels": 0, "heartbeats": 0, "kvcm_up": 0,
    "last_report_ts": 0.0, "errors": 0, "business_rejects": 0,
    "server_resets": 0, "config_errors": 0,
}


class BusinessReject(Exception):
    """KVCM 业务失败:header.status 非 OK,或 item_results 项级失败。"""

    def __init__(self, code, message, retry_after_ms=None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.retry_after_ms = retry_after_ms


# ---------------- KVCM HTTP 客户端(标准库) ----------------
_trace = [0]


def _post(base, path, payload, timeout=8):
    _trace[0] += 1
    body = json.dumps({"trace_id": f"sidecar-{_trace[0]}", **payload}).encode()
    req = urllib.request.Request(
        base + path, data=body, method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode() or "{}")
    except http.client.HTTPException as e:
        # IncompleteRead/BadStatusLine 等响应截断:可重试,统一走传输失败路径
        raise urllib.error.URLError(f"truncated/invalid response: {e}") from e
    header = data.get("header") or {}
    status = header.get("status") or {}
    code = status.get("code", "")
    if code and code != "OK":
        raise BusinessReject(code, status.get("message", ""), data.get("retry_after_ms"))
    _check_item_results(data)
    return data


def _check_item_results(data):
    """逐项闸门:header OK 也可能存在项级失败("ReportEvent partially failed")。"""
    items = data.get("item_results") or []
    for it in items:
        if not isinstance(it, dict):
            continue
        st = it.get("status") or {}
        code = st.get("code") or it.get("code") or "OK"
        if code and code != "OK":
            raise BusinessReject(code, it.get("message") or st.get("message", ""),
                                 data.get("retry_after_ms"))


def kvcm_health():
    try:
        r = _post(KVCM_ADMIN, "/api/checkHealth", {})
        STATS["kvcm_up"] = 1
        return r
    except (urllib.error.URLError, http.client.HTTPException, OSError,
            json.JSONDecodeError):
        STATS["kvcm_up"] = 0
        return None


def deployment_payload():
    """本 sidecar 声明的 model_deployment(register 与一致性核对共用)。"""
    return {
        "model_name": os.environ.get("KVCM_MODEL_NAME", "external-engine"),
        "dtype": os.environ.get("KVCM_DTYPE", "fp16"),
        "use_mla": False, "tp_size": 1, "dp_size": 1, "pp_size": 1,
        "extra": "event-report sidecar", "user_data": "",
    }


def register_instance():
    return _post(KVCM_META, "/api/registerInstance", {
        "instance_group": GROUP,
        "instance_id": INSTANCE,
        "model_deployment": deployment_payload(),
        "block_size": BLOCK_SIZE_TOKENS,
        "default_query_type": "QT_PREFIX_MATCH",
        "location_spec_infos": [{"name": SPEC_NAME, "size": 4096}],
    })


def verify_existing_instance_matches():
    """DUPLICATE_ENTITY 时核对已注册实例的配置:一致才允许继续上报。

    CacheManager 对兼容的重复注册返回 OK;DUPLICATE_ENTITY 意味着
    model/layout/group 至少一项不一致——这是配置错误,不能吞掉
    (否则权威快照会写进一个与当前配置不符的旧实例/旧配额组)。
    """
    try:
        info = _post(KVCM_META, "/api/getInstanceInfo", {"instance_id": INSTANCE})
    except (BusinessReject, urllib.error.URLError, OSError, json.JSONDecodeError):
        return False
    entry = info.get("instance_info") or {}
    if isinstance(entry, list):
        entry = entry[0] if entry else {}
    dep = entry.get("model_deployment") or {}
    mine = deployment_payload()
    group_ok = (entry.get("instance_group_name") or GROUP) == GROUP
    dtype_ok = (dep.get("dtype") or "").lower() == mine["dtype"].lower()
    model_ok = dep.get("model_name") == mine["model_name"]
    return group_ok and dtype_ok and model_ok


# ---------------- 事件载荷 ----------------
def _key_for(path):
    key = int.from_bytes(hashlib.sha1(path.encode()).digest()[:8], "big")
    return key & ((1 << 62) - 1)  # 保持正 int64


def _spec(path, size):
    uri = ("event_report://sidecar/%s/%s?size=%d&path=%s"
           % (MEDIUM, _key_for(path), size, urllib.parse.quote(path, safe="")))
    return {"name": SPEC_NAME, "uri": uri, "checksum": ""}


def _blocks_payload(items):
    """items: list of (path, size) → snapshot 的 blocks 列表。"""
    blocks = []
    for path, size in items:
        blocks.append({
            "block_key": str(_key_for(path)),
            "medium": MEDIUM,
            "specs": [_spec(path, size)],
        })
    return blocks


def report_snapshot(items):
    payload = {
        "instance_id": INSTANCE,
        "host_ip_port": HOST_IP_PORT,
        "storage_type": STORAGE_TYPE,
        "events": [{
            "event_type": "EVENT_BLOCK_SNAPSHOT",
            "block_snapshot": {"blocks": _blocks_payload(items)},
        }],
    }
    r = _post(KVCM_META, "/api/reportEvent", payload, timeout=15)
    STATS["snapshots"] += 1
    STATS["events_sent"] += 1
    return r


def report_incremental(adds, dels):
    """adds: list of (path,size);dels: list of path。一次请求批量上报。"""
    events = []
    for path, size in adds:
        events.append({
            "event_type": "EVENT_BLOCK_ADD",
            "block_add": {
                "block_key": str(_key_for(path)),
                "medium": MEDIUM,
                "specs": [_spec(path, size)],
            },
        })
    for path in dels:
        events.append({
            "event_type": "EVENT_BLOCK_DELETE",
            "block_delete": {
                "block_key": str(_key_for(path)),
                "medium": MEDIUM,
                "spec_names": [SPEC_NAME],
            },
        })
    if not events:
        return {}
    payload = {
        "instance_id": INSTANCE,
        "host_ip_port": HOST_IP_PORT,
        "storage_type": STORAGE_TYPE,
        "events": events,
    }
    r = _post(KVCM_META, "/api/reportEvent", payload, timeout=15)
    STATS["events_sent"] += 1
    STATS["adds"] += len(adds)
    STATS["dels"] += len(dels)
    return r


def send_node_register():
    """NODE_REGISTER:清除 liveness-cleanup 墓碑(proto:REGISTER is required to
    clear a same-process HOST_DOWN or liveness-cleanup tombstone)。"""
    payload = {
        "instance_id": INSTANCE,
        "host_ip_port": HOST_IP_PORT,
        "storage_type": STORAGE_TYPE,
        "events": [{
            "event_type": "EVENT_NODE_REGISTER",
            "node_register": {"mediums": [MEDIUM]},
        }],
    }
    r = _post(KVCM_META, "/api/reportEvent", payload, timeout=8)
    STATS["events_sent"] += 1
    return r


def send_heartbeat(files):
    """独立于目录变化的 reporter 心跳:liveness 不随快照/数据事件刷新。

    HeartbeatEventParams.system_status 为不透明观测数据,顺手携带清单概况。
    files 接受 {path: size} 字典或 [(path, size)] 列表。"""
    total = (sum(files.values()) if isinstance(files, dict)
             else sum(s for _, s in files))
    payload = {
        "instance_id": INSTANCE,
        "host_ip_port": HOST_IP_PORT,
        "storage_type": STORAGE_TYPE,
        "events": [{
            "event_type": "EVENT_HEARTBEAT",
            "heartbeat": {"system_status": {
                "files": str(len(files)),
                "bytes": str(total),
            }},
        }],
    }
    r = _post(KVCM_META, "/api/reportEvent", payload, timeout=8)
    STATS["heartbeats"] += 1
    STATS["events_sent"] += 1
    return r


# ---------------- 响应后处理 ----------------
def consume_response(r, state):
    """从成功响应里提取对账信号。返回 True 表示需要重发全量快照。

    committed_snapshot_version 是不透明随机令牌(禁止排序比较),只保存
    字符串观测;对账只信任显式信号 snapshot_required。"""
    csv = r.get("committed_snapshot_version")
    if csv not in (None, ""):
        state["csv_version"] = str(csv)  # 仅观测,不做任何数值/排序比较
    if r.get("snapshot_required"):
        STATS["server_resets"] += 1
        return True
    return False


# ---------------- 清单扫描 ----------------
def scan_spill_roots():
    """返回 {path: size}(含子目录;跳过内部锁文件与 .tmp 临时文件)。"""
    out = {}
    for root in SPILL_ROOTS:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                if fn.startswith(".") or fn.endswith(".tmp"):
                    continue
                fp = os.path.join(dirpath, fn)
                try:
                    st = os.stat(fp)
                    if st.st_size > 0:
                        out[fp] = st.st_size
                except OSError:
                    pass
    return out


def count_engine_log_events():
    n_park = n_spill = n_restore = 0
    for logf in ENGINE_LOGS:
        try:
            with open(logf, "rb") as f:
                try:
                    f.seek(max(0, os.path.getsize(logf) - 2_000_000))
                except OSError:
                    pass
                chunk = f.read().decode("utf-8", "ignore")
            # 多日志累加(而非覆盖),计数反映全部引擎日志
            n_spill += chunk.count("spilled")
            n_restore += chunk.count("restored")
            n_park += chunk.count("parked")
        except OSError:
            pass
    return n_park, n_spill, n_restore


# ---------------- 指标端点 ----------------
class Metrics(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/metrics":
            self.send_response(404)
            self.end_headers()
            return
        park, spill, restore = count_engine_log_events()
        lines = [
            "# HELP kvcm_sidecar_spill_files spill 落盘文件数",
            "# TYPE kvcm_sidecar_spill_files gauge",
            "kvcm_sidecar_spill_files %d" % STATS["files"],
            "# HELP kvcm_sidecar_spill_bytes spill 落盘字节量",
            "# TYPE kvcm_sidecar_spill_bytes gauge",
            "kvcm_sidecar_spill_bytes %d" % STATS["bytes"],
            "# HELP kvcm_sidecar_events_sent 已发送 ReportEvent 请求数",
            "# TYPE kvcm_sidecar_events_sent counter",
            "kvcm_sidecar_events_sent %d" % STATS["events_sent"],
            "# HELP kvcm_sidecar_snapshots 全量快照次数",
            "# TYPE kvcm_sidecar_snapshots counter",
            "kvcm_sidecar_snapshots %d" % STATS["snapshots"],
            "# HELP kvcm_sidecar_adds 增量 ADD 事件数",
            "# TYPE kvcm_sidecar_adds counter",
            "kvcm_sidecar_adds %d" % STATS["adds"],
            "# HELP kvcm_sidecar_dels 增量 DELETE 事件数",
            "# TYPE kvcm_sidecar_dels counter",
            "kvcm_sidecar_dels %d" % STATS["dels"],
            "# HELP kvcm_sidecar_heartbeats 心跳次数",
            "# TYPE kvcm_sidecar_heartbeats counter",
            "kvcm_sidecar_heartbeats %d" % STATS["heartbeats"],
            "# HELP kvcm_sidecar_business_rejects 业务拒绝次数(HTTP 200 但 status!=OK)",
            "# TYPE kvcm_sidecar_business_rejects counter",
            "kvcm_sidecar_business_rejects %d" % STATS["business_rejects"],
            "# HELP kvcm_sidecar_config_errors 配置不一致错误(实例已注册但 model/dtype/group 不符)",
            "# TYPE kvcm_sidecar_config_errors counter",
            "kvcm_sidecar_config_errors %d" % STATS["config_errors"],
            "# HELP kvcm_sidecar_server_resets 收到 snapshot_required 对账信号次数",
            "# TYPE kvcm_sidecar_server_resets counter",
            "kvcm_sidecar_server_resets %d" % STATS["server_resets"],
            "# HELP kvcm_sidecar_kvcm_up KVCM 可达性",
            "# TYPE kvcm_sidecar_kvcm_up gauge",
            "kvcm_sidecar_kvcm_up %d" % STATS["kvcm_up"],
            "# HELP strata_conv_cache_log_events 引擎日志事件计数(spilled/restored/parked)",
            "# TYPE strata_conv_cache_log_events gauge",
            'strata_conv_cache_log_events{kind="parked"} %d' % park,
            'strata_conv_cache_log_events{kind="spilled"} %d' % spill,
            'strata_conv_cache_log_events{kind="restored"} %d' % restore,
        ]
        body = ("\n".join(lines) + "\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_a):
        pass


# ---------------- 主循环 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="跑一轮登记并退出(冒烟用)")
    ap.add_argument("--interval", type=float, default=1.0, help="扫描周期秒")
    args = ap.parse_args()

    if not SPILL_ROOTS:
        print("[kvcm-sidecar] 未配置 KVCM_SPILL_ROOTS,无事可做", file=sys.stderr)
        return 2

    print("[kvcm-sidecar] group=%s instance=%s roots=%s kvcm=%s heartbeat=%.0fs "
          "snapshot_period=%.0fs" % (GROUP, INSTANCE, SPILL_ROOTS, KVCM_META,
                                     HEARTBEAT_INTERVAL_S, SNAPSHOT_PERIOD_S),
          flush=True)

    import threading
    try:
        srv = ThreadingHTTPServer(("0.0.0.0", METRICS_PORT), Metrics)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print("[kvcm-sidecar] metrics on :%d/metrics" % METRICS_PORT, flush=True)
    except OSError as e:
        print("[kvcm-sidecar] metrics port busy(%s),继续无指标运行" % e, flush=True)

    state = {"csv_version": "", "seen_csv": False}
    known = None           # 最近一次成功上报的清单 {path: size}
    pending_snapshot = True
    registered = False
    once_success = False
    once_attempts = 0
    last_hb = 0.0
    last_snap = 0.0
    backoff = 1.0

    def once_fail(reason):
        """--once 失败轮:计数+5 轮上限。返回 True 表示应退出 1。"""
        nonlocal once_attempts
        once_attempts += 1
        if once_attempts >= 5:
            print("[kvcm-sidecar] --once 连续 5 轮未成功(%s)" % reason, flush=True)
            return True
        return False

    while True:
        # ── 健康探测先行:不可达时按退避等待,且跳过 spill 扫描(故障期不加大 FS 负载)──
        if kvcm_health() is None:
            if backoff == 1.0:
                print("[kvcm-sidecar] KVCM 不可达,按退避等待(引擎不受影响)",
                      flush=True)
            pending_snapshot = True   # 恢复后重新 register + 全量
            registered = False
            if args.once:
                if once_fail("KVCM 不可达"):
                    return 1
            time.sleep(min(backoff, 30))
            backoff = min(backoff * 2, 30)
            continue

        backoff = 1.0
        current = scan_spill_roots()
        STATS["files"] = len(current)
        STATS["bytes"] = sum(current.values())

        try:
            if not registered:
                register_instance()
                registered = True
                pending_snapshot = True
                print("[kvcm-sidecar] reporter 已注册", flush=True)

            now = time.time()
            due_hb = (now - last_hb) >= HEARTBEAT_INTERVAL_S
            due_periodic = (now - last_snap) >= SNAPSHOT_PERIOD_S

            if pending_snapshot or known is None or due_periodic:
                # ── 权威全量:启动/周期对账/服务端要求 ──
                r = report_snapshot(sorted(current.items()))
                last_snap = now
                pending_snapshot = bool(consume_response(r, state))
                if pending_snapshot:
                    print("[kvcm-sidecar] 服务端要求再次对账,下轮重发全量", flush=True)
                else:
                    known = dict(current)
                print("[kvcm-sidecar] 快照: %d 文件 %.1f MiB"
                      % (len(current), STATS["bytes"]/1048576.0), flush=True)
                last_hb = now
                if args.once:
                    print("[kvcm-sidecar] --once 完成(OK)", flush=True)
                    return 0
            else:
                # ── 增量:ADD/DELETE 无快照冷却,瞬态文件也能在一个周期内入账 ──
                adds = [(p, s) for p, s in current.items()
                        if p not in known or known[p] != s]
                dels = [p for p in known if p not in current]
                if adds or dels:
                    r = report_incremental(adds, dels)
                    pending_snapshot = bool(consume_response(r, state))
                    if not pending_snapshot:
                        known = dict(current)
                    print("[kvcm-sidecar] 增量: +%d / -%d(清单 %d 文件 %.1f MiB)"
                          % (len(adds), len(dels), len(known),
                             sum(known.values())/1048576.0), flush=True)
                    last_hb = now
                elif due_hb:
                    send_heartbeat(current)
                    last_hb = now
        except BusinessReject as e:
            STATS["errors"] += 1
            STATS["business_rejects"] += 1
            pending_snapshot = True
            # reporter 丢失/实例不存在:重新注册
            if e.code in ("INSTANCE_NOT_EXIST", "REPORTER_NOT_EXIST",
                          "REPORTER_STALE", "EVENT_HOST_DOWN"):
                registered = False
            elif e.code == "DUPLICATE_ENTITY":
                # 同名实例已存在:核对配置一致才继续;不一致=配置错误
                if verify_existing_instance_matches():
                    registered = True
                    pending_snapshot = True
                    print("[kvcm-sidecar] 实例已存在且配置一致,继续上报",
                          flush=True)
                else:
                    STATS["config_errors"] += 1
                    print("[kvcm-sidecar] FATAL: 已注册实例与当前配置不一致"
                          "(model/dtype/group)——请统一 KVCM_* 配置,或更换 "
                          "KVCM_INSTANCE 换新实例 ID", flush=True)
                    if args.once:
                        return 3
                    time.sleep(60)
                    once_attempts += 1
                    continue
            wait = 0.0
            try:
                wait = float(e.retry_after_ms or 0) / 1000.0
            except (TypeError, ValueError):
                wait = 0.0
            if e.code == "NODE_NOT_REGISTERED":
                # reporter 失活成墓碑:EVENT_NODE_REGISTER 是官方清墓碑信号
                # (registerInstance/心跳都不清),补发后短间隔重试快照
                try:
                    send_node_register()
                    print("[kvcm-sidecar] reporter 失活,已发 NODE_REGISTER 清墓碑",
                          flush=True)
                    wait = max(wait, 1.0)
                except Exception as he:
                    STATS["errors"] += 1
                    print("[kvcm-sidecar] NODE_REGISTER 也失败(%s),退避重试" % he,
                          flush=True)
                    wait = max(wait, backoff)
                    backoff = min(backoff * 2, 30)
            else:
                wait = max(wait, backoff)
            print("[kvcm-sidecar] 业务拒绝(%s),%.1fs 后重试,待发清单保留"
                  % (e.code, min(wait, 30)), flush=True)
            time.sleep(min(wait, 30))
            if e.code != "NODE_NOT_REGISTERED":
                backoff = min(backoff * 2, 30)
            if args.once:
                if once_fail("业务拒绝"):
                    return 1
        except (urllib.error.HTTPError, urllib.error.URLError,
                http.client.HTTPException, OSError,
                json.JSONDecodeError) as e:
            # HTTPException 覆盖 IncompleteRead 等响应截断 → 可重试,清单保留
            STATS["errors"] += 1
            pending_snapshot = True
            print("[kvcm-sidecar] 调用失败(%s),%.1fs 后重试" % (e, backoff),
                  flush=True)
            time.sleep(min(backoff, 30))
            backoff = min(backoff * 2, 30)
            if args.once:
                if once_fail("传输失败"):
                    return 1
        else:
            backoff = 1.0

        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
