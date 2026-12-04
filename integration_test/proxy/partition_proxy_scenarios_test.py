"""Independent live scenarios with two proxies, four Masters and a private Redis."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

import grpc
from google.protobuf import json_format
from src.master.protocol.protobuf import meta_service_pb2_grpc
import partition_proxy_test as base


def http(port, method, data, expected_status=200):
    conn = HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request("POST", "/api/" + method, json.dumps(data), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        body = reply.read()
        assert reply.status == expected_status, (method, reply.status, body[:500])
        return json.loads(body)
    finally:
        conn.close()


def ok(port, method, data):
    result = http(port, method, data)
    assert base.code(result) == "OK", (method, result.get("header"))
    return result


def run(binary, root, stack):
    results = []

    def record(name, fn):
        begin = time.monotonic()
        try:
            detail = fn()
            results.append(dict(name=name, passed=True, seconds=round(time.monotonic() - begin, 3), detail=detail))
        except Exception as error:
            results.append(dict(name=name, passed=False, seconds=round(time.monotonic() - begin, 3), error=str(error)[:1500]))
        print(json.dumps(results[-1]), flush=True)
        (root / "results.json").write_text(json.dumps(results, indent=2))

    with contextlib.ExitStack() as reserve:
        ports = []
        for _ in range(21):
            sock = reserve.enter_context(socket.socket())
            sock.bind(("0.0.0.0", 0))
            ports.append(sock.getsockname()[1])
    proxies = [ports[:2], ports[2:4]]
    masters = [ports[4 + i * 4:8 + i * 4] for i in range(4)]
    redis_binary = os.environ["KVCM_PROXY_TEST_REDIS_SERVER"]
    redis_log = stack.enter_context((root / "redis.log").open("w"))
    redis = subprocess.Popen([redis_binary, "--bind", "127.0.0.1", "--port", str(ports[20]),
                              "--save", "", "--appendonly", "no", "--dir", str(root)],
                             stdout=redis_log, stderr=subprocess.STDOUT)

    def stop_redis():
        if redis.poll() is None:
            redis.send_signal(signal.SIGCONT)
            redis.terminate()
        redis.wait(timeout=10)
    stack.callback(stop_redis)
    cli = str(Path(redis_binary).with_name("redis-cli"))

    def command(*args):
        return subprocess.check_output([cli, "-p", str(ports[20]), "-n", "9", *args], text=True).strip()

    def redis_ready():
        try:
            return command("PING") == "PONG"
        except subprocess.CalledProcessError:
            return False
    base.eventually(redis_ready, [redis])
    for db in (9, 10, 11):
        assert subprocess.check_output([cli, "-p", str(ports[20]), "-n", str(db), "DBSIZE"], text=True).strip() == "0"
    print("Private Redis DBs 9, 10 and 11 verified empty", flush=True)
    uri = f"redis://127.0.0.1:{ports[20]}?db=9&cluster_name=scenarios"
    common = {"kvcm.service.io_thread_num": 1, "kvcm.service.worker_thread_num": 4,
              "kvcm.metrics.reporter_type": "logging", "kvcm.service.worker_queue_capacity": 256}
    proxy_configs = [dict(common, **{"kvcm.service.worker_type": "proxy", "kvcm.service.rpc_port": p[0],
                                     "kvcm.service.http_port": p[1]}) for p in proxies]
    proxy_dirs = [root / f"proxy-{i}" for i in range(2)]
    proxy_procs = [base.start(binary, d, cfg, stack) for d, cfg in zip(proxy_dirs, proxy_configs)]
    discovery = "static://" + ",".join(f"127.0.0.1:{p[0]}" for p in proxies)
    configs = []
    for i in range(2):
        storage = root / f"storage-{i}"
        storage.mkdir()
        startup = root / f"startup-{i}.json"
        startup.write_text(json.dumps({
            "storage_config": {"type": "file", "global_unique_name": f"disk-{i}",
                               "storage_spec": {"root_path": str(storage), "key_count_per_file": 8}},
            "instance_group": {"name": "group", "storage_candidates": [f"disk-{i}"],
                "global_quota_group_name": "group", "max_instance_count": 64, "version": 1,
                "quota": {"capacity": 1073741824, "quota_config": [{"storage_type": "file", "capacity": 1073741824}]},
                "cache_config": {"reclaim_strategy": {"reclaim_policy": 1, "trigger_strategy": {"used_percentage": 0.8},
                    "delay_before_delete_ms": 1000}, "cache_prefer_strategy": 2,
                    "meta_indexer_config": {"max_key_count": 20000, "mutex_shard_num": 16, "batch_key_size": 64,
                        "meta_storage_backend_config": {"storage_type": "redis",
                            "storage_uri": f"redis://127.0.0.1:{ports[20]}?db={10 + i}"}}}}}))
    for i, p in enumerate(masters):
        configs.append(dict(common, **{
            "kvcm.service.rpc_port": p[0], "kvcm.service.http_port": p[1],
            "kvcm.service.admin_rpc_port": p[2], "kvcm.service.admin_http_port": p[3],
            "kvcm.registry_storage.uri": f"redis://127.0.0.1:{ports[20]}?db=9&cluster_name=registry-{i % 2}",
            "kvcm.coordination.uri": uri, "kvcm.startup_config": root / f"startup-{i % 2}.json",
            "kvcm.proxy.discovery_uri": discovery, "kvcm.leader_elector.lease_ms": 3000,
            "kvcm.leader_elector.loop_interval_ms": 100}))
    master_procs = [base.start(binary, root / f"master-{i}", cfg, stack, allow_kill=True)
                    for i, cfg in enumerate(configs)]
    (root / "processes.json").write_text(json.dumps({"redis": redis.pid,
        "proxies": [p.pid for p in proxy_procs], "masters": [p.pid for p in master_procs],
        "proxy_ports": proxies, "master_ports": masters, "redis_port": ports[20]}, indent=2))
    for p in masters:
        base.eventually(lambda: base.code(http(p[3], "checkHealth", {})) == "OK", master_procs)
        assert not http(p[3], "checkHealth", {}).get("is_leader")
    for p in proxies:
        base.eventually(lambda: base.code(http(p[1], "getClusterInfo", {})) == "OK", proxy_procs)
    print("Unassigned proxy GetClusterInfo=OK; business readiness must be checked separately", flush=True)

    def assignment():
        def assign(i):
            http(masters[i][3], "setPartitionTarget", {"part_id": i % 2, "part_count": 2})
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(assign, [0, 1, 2, 3] * 4))
        assert command("GET", "kvcm_scenarios_kv:_TAIR_KVCM_PARTITION_COUNT/scenarios") == "2"
        assert command("TTL", "kvcm_scenarios_kv:_TAIR_KVCM_PARTITION_COUNT/scenarios") == "-1"
        for i in range(4):
            http(masters[i][3], "setPartitionTarget", {"part_id": i % 2, "part_count": 3}, 409)
        return "16 concurrent assignments; fixed count persisted without expiry; conflicting count rejected"
    record("concurrent_control_assignment", assignment)
    register = {"instance_id": "alpha", "instance_group": "group", "block_size": 16,
                "model_deployment": {"model_name": "test", "dtype": "FP16", "tp_size": 1, "dp_size": 1, "pp_size": 1},
                "location_spec_infos": [{"name": "tp0", "size": 32}]}
    for instance in ("alpha", "beta"):
        base.eventually(lambda: base.code(http(proxies[0][1], "registerInstance", dict(register, instance_id=instance))) == "OK",
                        master_procs + proxy_procs)

    def snapshot(i=0):
        files = sorted((proxy_dirs[i] / "logs" / f"proxy-routes-{proxies[i][0]}").glob("*.json"))
        return json.loads(files[-1].read_text()) if files else {}

    def leaders():
        parts = snapshot().get("partitions", [])
        return {p["part_id"]: next(i for i, ports in enumerate(masters)
                                  if p.get("leader", "").endswith(":" + str(ports[0])))
                for p in parts if p["state"] == "ready"}
    base.eventually(lambda: len(leaders()) == 2 and sum(len(p["replicas"]) for p in snapshot()["partitions"]) == 4,
                    master_procs + proxy_procs)

    def roundtrip(index):
        key = dict(instance_id="alpha", session_id=f"session-{index}", trace_id=f"load-{index}")
        blocks = [10000 + index]
        started = ok(proxies[index % 2][1], "startWriteCache", dict(key, block_keys=blocks, write_timeout_seconds=30))
        ok(proxies[1 - index % 2][1], "finishWriteCache", dict(key, write_session_id=started["write_session_id"],
                                                               success_blocks={"bool_masks": {"values": [True]}}))
        query = dict(key, block_keys=blocks, query_type="QT_PREFIX_MATCH")
        for p in proxies:
            assert int(ok(p[1], "getCacheLocationLen", query)["cache_location_len"]) == 1
            assert int(ok(p[1], "getCacheLocationLen", dict(query, instance_id="beta")).get("cache_location_len", 0)) == 0
        return query

    saved = []
    def concurrency():
        with ThreadPoolExecutor(max_workers=12) as pool:
            saved.extend(pool.map(roundtrip, range(80)))
        return "80 writes, 80 cross-proxy finishes, 320 queries; instance isolation retained"
    record("concurrent_cross_proxy_writes", concurrency)

    def batch_locations_by_backend():
        written = roundtrip(80)
        hit = written["block_keys"][0]
        query = dict(written, block_keys=[hit, 900000, hit], query_type="QT_BATCH_GET",
                     backend_selectors=[{"backend_type": "ST_NFS", "strategy": "LSS_WEIGHTED_RANDOM"}])
        method = "getCacheLocationsByBackend"
        direct = [http(masters[i][1], method, query) for i in leaders().values()]
        owners = [reply for reply in direct if base.code(reply) == "OK"]
        assert len(owners) == 1, [base.code(reply) for reply in direct]
        expected = json_format.ParseDict(owners[0], base.meta.GetCacheLocationsByBackendResponse()).key_locations
        assert [len(row.locations) for row in expected] == [1, 0, 1]
        request = json_format.ParseDict(query, base.meta.GetCacheLocationsByBackendRequest())
        for rpc_port, http_port in proxies:
            response = json_format.ParseDict(ok(http_port, method, query), base.meta.GetCacheLocationsByBackendResponse())
            assert response.key_locations == expected
            with grpc.insecure_channel(f"127.0.0.1:{rpc_port}") as channel:
                reply = meta_service_pb2_grpc.MetaServiceStub(channel).GetCacheLocationsByBackend(request, timeout=5)
            assert reply.header.status.code == base.meta.OK, reply.header
            assert reply.key_locations == expected
        return "both proxies matched the owning Master over HTTP and gRPC for a hit, a miss and a repeated key"
    record("batch_locations_by_backend", batch_locations_by_backend)

    def large_response():
        req = dict(register, instance_id="large", location_spec_infos=[
            {"name": f"spec-{i}-" + "x" * 128, "size": 32} for i in range(32)])
        ok(proxies[0][1], "registerInstance", req)
        key = dict(instance_id="large", session_id="large-response", block_keys=list(range(1000)),
                   write_timeout_seconds=60)
        owner = next(i for i in leaders().values()
                     if base.code(http(masters[i][1], "getCacheLocationLen",
                                       dict(instance_id="large", session_id=key["session_id"], block_keys=[0],
                                            query_type="QT_PREFIX_MATCH"))) == "OK")
        started = ok(masters[owner][1], "startWriteCache", key)
        ok(masters[owner][1], "finishWriteCache", dict(instance_id="large", session_id=key["session_id"],
            write_session_id=started["write_session_id"], success_blocks={"bool_masks": {"values": [True] * 1000}}))
        query = dict(instance_id="large", session_id=key["session_id"], block_keys=key["block_keys"], query_type="QT_PREFIX_MATCH")
        direct = ok(masters[owner][1], "getCacheLocation", query)
        message = json_format.ParseDict(direct, base.meta.GetCacheLocationResponse())
        assert message.ByteSize() > 4 * 1024 * 1024, message.ByteSize()
        for p in proxies:
            via = ok(p[1], "getCacheLocation", query)
            assert via["locations"] == direct["locations"]
        return dict(response_bytes=message.ByteSize(), locations=len(direct["locations"]))
    record("large_backend_response", large_response)

    def paused_leader():
        before = leaders()
        old = before[0]
        started = time.monotonic()
        master_procs[old].send_signal(signal.SIGSTOP)
        try:
            base.eventually(lambda: leaders().get(0) not in (None, old), master_procs + proxy_procs)
            for query in saved:
                assert int(ok(proxies[1][1], "getCacheLocationLen", query)["cache_location_len"]) == 1
        finally:
            master_procs[old].send_signal(signal.SIGCONT)
        base.eventually(lambda: not http(masters[old][3], "checkHealth", {}).get("is_leader"), master_procs)
        return dict(seconds_to_recover=round(time.monotonic() - started, 3), old=old, new=leaders()[0],
                    persisted_queries=len(saved))
    record("paused_leader_failover_with_persisted_metadata", paused_leader)

    def outage():
        redis.send_signal(signal.SIGSTOP)
        try:
            time.sleep(5)
            statuses = [base.code(http(p[1], "getCacheLocationLen", saved[0])) for p in proxies]
            assert all(s != "OK" for s in statuses), statuses
        finally:
            redis.send_signal(signal.SIGCONT)
        for p in proxies:
            base.eventually(lambda: base.code(http(p[1], "getCacheLocationLen", saved[0])) == "OK",
                            master_procs + proxy_procs)
        for query in saved:
            assert int(ok(proxies[0][1], "getCacheLocationLen", query)["cache_location_len"]) == 1
        return dict(during_outage=statuses, recovered_queries=len(saved))
    if saved:
        record("redis_pause_and_recovery", outage)

    def restart_proxies():
        for process in proxy_procs:
            process.terminate()
        for process in proxy_procs:
            assert process.wait(timeout=45) == 0
        for i in range(2):
            proxy_dirs[i] = root / f"proxy-restart-{i}"
            proxy_procs[i] = base.start(binary, proxy_dirs[i], proxy_configs[i], stack)
        for p in proxies:
            base.eventually(lambda: base.code(http(p[1], "getCacheLocationLen", saved[0])) == "OK",
                            master_procs + proxy_procs)
        for i in range(2):
            base.eventually(lambda: len(snapshot(i).get("partitions", [])) == 2
                            and all(p["state"] == "ready" for p in snapshot(i)["partitions"]),
                            master_procs + proxy_procs)
        for query in saved:
            assert int(ok(proxies[0][1], "getCacheLocationLen", query)["cache_location_len"]) == 1
        return dict(recovered_queries=len(saved))
    if saved:
        record("simultaneous_proxy_restart", restart_proxies)
    assert all(row["passed"] for row in results), [row for row in results if not row["passed"]]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        root = Path(tmp)
        try:
            run(str(Path(sys.argv[1]).resolve()), root, stack)
        finally:
            output = os.getenv("TEST_UNDECLARED_OUTPUTS_DIR")
            if output:
                import shutil
                for file in root.rglob("*"):
                    if file.is_file() and (file.name in ("results.json", "processes.json", "redis.log", "output")
                                           or file.suffix == ".json" and "proxy-routes-" in str(file)):
                        target = Path(output) / file.relative_to(root)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(file, target)
