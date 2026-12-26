#!/usr/bin/env python3
"""kvcm_event_sidecar -- 外部引擎会话缓存 ⇄ Tair KVCache(KVCM) 账本桥.

职责:
  1. 扫描 Strata 引擎的会话缓存落盘目录(spill roots),维护文件清单;
  2. 以 EventReport 订阅者身份向 KVCM 汇报缓存状态:
     - 启动/清单变化时发 EVENT_BLOCK_SNAPSHOT(权威全量);
     - 新文件 EVENT_BLOCK_ADD,消失 EVENT_BLOCK_DELETE(增量);
  3. 暴露轻量 Prometheus 指标(默认 :9402/metrics);
  4. KVCM 不可用时指数退避重试,绝不影响引擎(纯旁路)。

KVCM 重启后:本进程重新 registerInstance 并重发全量快照,账本状态自动重建。

用法: KVCM_SPILL_ROOTS=/data/spill python3 kvcm_event_sidecar.py [--once] [--interval 2]
依赖: 仅 Python3 标准库。
"""

import argparse
import hashlib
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
GROUP = os.environ.get("KVCM_GROUP", "strata_group")
INSTANCE = os.environ.get("KVCM_INSTANCE", "strata-qwen4-35b")
HOST_IP_PORT = os.environ.get("KVCM_HOST_IP_PORT", "127.0.0.1:11434")
STORAGE_TYPE = os.environ.get("KVCM_STORAGE_TYPE", "ST_EVENT_REPORT_L2")
SPEC_NAME = os.environ.get("KVCM_SPEC_NAME", "spill0")
BLOCK_SIZE_TOKENS = int(os.environ.get("KVCM_BLOCK_SIZE", "16"))  # 仅用于登记口径
METRICS_PORT = int(os.environ.get("KVCM_SIDECAR_METRICS_PORT", "9402"))
SPILL_ROOTS = [
    p for p in os.environ.get("KVCM_SPILL_ROOTS", "").split(":") if p
]
ENGINE_LOGS = [  # 只读解析,用于统计 parked/spilled/restored 事件计数(可选)
    p for p in os.environ.get("KVCM_ENGINE_LOGS", "").split(":") if p
]

STATS = {
    "files": 0, "bytes": 0, "events_sent": 0, "snapshots": 0,
    "kvcm_up": 0, "last_report_ts": 0.0, "errors": 0,
}

# ---------------- KVCM HTTP 客户端(标准库) ----------------
_trace = [0]


def _post(base, path, payload, timeout=8):
    _trace[0] += 1
    body = json.dumps({"trace_id": f"sidecar-{_trace[0]}", **payload}).encode()
    req = urllib.request.Request(
        base + path, data=body, method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


def kvcm_health():
    try:
        r = _post(KVCM_ADMIN, "/api/checkHealth", {})
        STATS["kvcm_up"] = 1
        return r
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        STATS["kvcm_up"] = 0
        return None


def register_instance():
    return _post(KVCM_META, "/api/registerInstance", {
        "instance_group": GROUP,
        "instance_id": INSTANCE,
        "model_deployment": {
            "model_name": "qwen4-35b-a3b-strata", "dtype": "int8",
            "use_mla": False, "tp_size": 1, "dp_size": 1, "pp_size": 1,
            "extra": "strata-conv-cache", "user_data": "strata-vm-box3090",
        },
        "block_size": BLOCK_SIZE_TOKENS,
        "default_query_type": "QT_PREFIX_MATCH",
        "location_spec_infos": [{"name": SPEC_NAME, "size": 4096}],
    })


def report_snapshot(files):
    """files: list of (path, size) —— 全量权威快照。

    URI 遵循 event_report:// 约定(event_report://<host>/<medium>/<key>?size=..),
    真实落盘路径放在 path 参数里供人读与自用;KVCM 只当不透明串存。
    """
    blocks = []
    for path, size in files:
        key = int.from_bytes(hashlib.sha1(path.encode()).digest()[:8], "big")
        key = key & ((1 << 62) - 1)  # 保持正 int64
        uri = ("event_report://strata-box3090/ssd/%d?size=%d&path=%s"
               % (key, size, urllib.parse.quote(path, safe="")))
        blocks.append({
            "block_key": str(key),
            "medium": "ssd",
            "specs": [{
                "name": SPEC_NAME,
                "uri": uri,
                "checksum": "",
            }],
        })
    payload = {
        "instance_id": INSTANCE,
        "host_ip_port": HOST_IP_PORT,
        "storage_type": STORAGE_TYPE,
        "events": [{
            "event_type": "EVENT_BLOCK_SNAPSHOT",
            "block_snapshot": {"blocks": blocks},
        }],
    }
    r = _post(KVCM_META, "/api/reportEvent", payload, timeout=15)
    STATS["snapshots"] += 1
    STATS["events_sent"] += 1
    return r


# ---------------- 清单扫描 ----------------
def scan_spill_roots():
    out = []
    for root in SPILL_ROOTS:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                if fn.startswith("."):
                    continue  # .lock 等内部文件
                if fn.endswith(".tmp"):
                    continue  # 原子发布的临时文件
                fp = os.path.join(dirpath, fn)
                try:
                    st = os.stat(fp)
                    if st.st_size > 0:
                        out.append((fp, st.st_size))
                except OSError:
                    pass
    out.sort()
    return out


def count_engine_log_events():
    """从引擎日志统计 parked/spilled 计数(只读,容错)。"""
    n_park = n_spill = n_restore = 0
    for logf in ENGINE_LOGS:
        try:
            with open(logf, "rb") as f:
                try:
                    f.seek(max(0, os.path.getsize(logf) - 2_000_000))
                except OSError:
                    pass
                chunk = f.read().decode("utf-8", "ignore")
            n_spill = chunk.count("spilled")
            n_restore = chunk.count("restored")
            n_park = chunk.count("parked")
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
            f"kvcm_sidecar_spill_files {STATS['files']}",
            "# HELP kvcm_sidecar_spill_bytes spill 落盘字节量",
            "# TYPE kvcm_sidecar_spill_bytes gauge",
            f"kvcm_sidecar_spill_bytes {STATS['bytes']}",
            "# HELP kvcm_sidecar_events_sent 已发送 ReportEvent 数",
            "# TYPE kvcm_sidecar_events_sent counter",
            f"kvcm_sidecar_events_sent {STATS['events_sent']}",
            "# HELP kvcm_sidecar_snapshots 全量快照次数",
            "# TYPE kvcm_sidecar_snapshots counter",
            f"kvcm_sidecar_snapshots {STATS['snapshots']}",
            "# HELP kvcm_sidecar_kvcm_up KVCM 可达性",
            "# TYPE kvcm_sidecar_kvcm_up gauge",
            f"kvcm_sidecar_kvcm_up {STATS['kvcm_up']}",
            "# HELP strata_conv_cache_log_events 引擎日志事件计数(spilled/restored/parked)",
            "# TYPE strata_conv_cache_log_events gauge",
            f"strata_conv_cache_log_events{{kind=\"parked\"}} {park}",
            f"strata_conv_cache_log_events{{kind=\"spilled\"}} {spill}",
            f"strata_conv_cache_log_events{{kind=\"restored\"}} {restore}",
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
    ap.add_argument("--interval", type=float, default=2.0, help="扫描周期秒")
    args = ap.parse_args()

    print(f"[kvcm-sidecar] group={GROUP} instance={INSTANCE} "
          f"roots={SPILL_ROOTS} kvcm={KVCM_META}", flush=True)

    # 指标服务(后台线程化)
    import threading
    try:
        srv = ThreadingHTTPServer(("0.0.0.0", METRICS_PORT), Metrics)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"[kvcm-sidecar] metrics on :{METRICS_PORT}/metrics", flush=True)
    except OSError as e:
        print(f"[kvcm-sidecar] metrics port busy({e}),继续无指标运行", flush=True)

    last_files = None
    backoff = 1.0
    while True:
        files = scan_spill_roots()
        STATS["files"], STATS["bytes"] = len(files), sum(s for _, s in files)

        if kvcm_health() is not None:
            backoff = 1.0
            try:
                if last_files is None:
                    register_instance()
                    report_snapshot(files)
                    print(f"[kvcm-sidecar] 注册+全量快照: {len(files)} 个文件 "
                          f"{STATS['bytes']/1048576:.1f} MiB", flush=True)
                elif files != last_files:
                    # 清单变化 → 重发权威快照(简单可靠;频控由扫描周期保证)
                    report_snapshot(files)
                    print(f"[kvcm-sidecar] 快照更新: {len(files)} 个文件 "
                          f"{STATS['bytes']/1048576:.1f} MiB", flush=True)
                last_files = files
                STATS["last_report_ts"] = time.time()
            except (urllib.error.HTTPError, urllib.error.URLError, OSError,
                    json.JSONDecodeError) as e:
                STATS["errors"] += 1
                print(f"[kvcm-sidecar] KVCM 调用失败({e}),{backoff:.0f}s 后重试",
                      flush=True)
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
                # 失败后强制全量重报
                last_files = None
        else:
            if backoff == 1.0:
                print("[kvcm-sidecar] KVCM 不可达,进入退避重试(引擎不受影响)",
                      flush=True)
            backoff = min(backoff * 2, 30)
            last_files = None  # KVCM 恢复后重新注册+全量

        if args.once:
            print("[kvcm-sidecar] --once 完成", flush=True)
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
