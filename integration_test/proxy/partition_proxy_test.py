"""Exercise control, forwarding, snapshots and failover with two proxies and two replicated columns."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import grpc
from kv_cache_manager.protocol.protobuf import meta_service_pb2 as meta
from kv_cache_manager.protocol.protobuf import meta_service_pb2_grpc as rpc


from kv_cache_manager.protocol.protobuf import proxy_control_service_pb2 as control
from kv_cache_manager.protocol.protobuf import proxy_control_service_pb2_grpc as control_rpc


def http(port, method, data, expected_status=200):
    connection = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request("POST", "/api/" + method, json.dumps(data), {"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == expected_status, (method, response.status, response.read())
        return json.loads(response.read())
    finally:
        connection.close()


def code(response):
    return response["header"]["status"]["code"]


def eventually(check, processes):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        assert all(p.poll() is None for p in processes), [p.poll() for p in processes]
        try:
            if check():
                return
        except (OSError, HTTPException):
            pass
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for check at line {check.__code__.co_firstlineno}")


def start(binary, directory, options, stack):
    directory.mkdir()
    logfile = stack.enter_context((directory / "output").open("w"))
    args = [binary]
    for key, value in options.items():
        args.extend(["-e", f"{key}={value}"])
    process = subprocess.Popen(args, cwd=directory, stdout=logfile, stderr=subprocess.STDOUT)

    def stop():
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
        if process.returncode != 0:
            service_log = directory / "logs/kv_cache_manager.log"
            if service_log.exists():
                print(directory.name, service_log.read_text(errors="replace")[-3000:], file=sys.stderr)
            raise AssertionError((directory, process.returncode))
    stack.callback(stop)
    return process


def check_event_routing(proxies, backends, register):
    for ports in backends:
        admin = ports[3]
        storage = {"global_unique_name": "events", "storage_type": "ST_EVENT_REPORT_L2",
                   "event_report": {"heartbeat_timeout_ms": 30000, "cleanup_grace_ms": 300000,
                                    "liveness_check_interval_ms": 5000}, "check_storage_available_when_open": False}
        reply = http(admin, "addStorage", {"storage": storage})
        assert code(reply) == "OK", reply
        group = http(admin, "getInstanceGroup", {"name": "group"})["instance_group"]
        group["cache_config"]["reclaim_strategy"]["storage_unique_name"] = group["storage_candidates"][0]
        group.update(name="events", event_report_storage_candidates=["events"])
        reply = http(admin, "createInstanceGroup", {"instance_group": group})
        assert code(reply) == "OK", reply
    req = dict(register, instance_id="event-instance", instance_group="events")
    assert code(http(proxies[0][1], "registerInstance", req)) == "OK"
    query = {"instance_id": "event-instance", "query_type": "QT_PREFIX_MATCH", "block_cache_keys": [42], "medium": ["mem"]}
    seen = set()
    for idx in range(1, 16):
        host = f"127.0.0.{idx}:32000"
        events = [{"event_type": "EVENT_NODE_REGISTER", "node_register": {"mediums": ["mem"]}},
                  {"event_type": "EVENT_BLOCK_ADD", "block_add": {"block_key": "42", "medium": "mem",
                   "specs": [{"name": "tp0", "uri": f"event_report://{host}/mem"}]}}]
        reply = http(proxies[0][1], "reportEvent", {"instance_id": "event-instance", "host_ip_port": host,
                     "storage_type": "ST_EVENT_REPORT_L2", "events": events})
        assert code(reply) == "OK" and not reply.get("item_results"), reply
        seen.add(host)
        local = [{row["host_ip_port"] for row in http(p[1], "getHostCacheState", query).get("hosts", [])}
                 for p in backends]
        if all(local):
            break
    assert all(local) and local[0].isdisjoint(local[1]), local
    reply = http(proxies[1][1], "getHostCacheState", query)
    assert code(reply) == "OK" and {row["host_ip_port"] for row in reply["hosts"]} == seen, reply


def start_coordination(root, port, stack):
    redis_binary = os.getenv("KVCM_PROXY_TEST_REDIS_SERVER")
    if not redis_binary:
        return f"file://{root}/coordination?cluster_name=test"
    data = root / "redis"
    data.mkdir()
    logfile = stack.enter_context((data / "redis.log").open("w"))
    server = subprocess.Popen([redis_binary, "--bind", "127.0.0.1", "--port", str(port),
                               "--dir", str(data), "--save", "", "--appendonly", "no"],
                              stdout=logfile, stderr=subprocess.STDOUT)
    def stop_redis():
        if server.poll() is None:
            server.terminate()
        server.wait(timeout=10)
    stack.callback(stop_redis)
    cli = str(Path(redis_binary).with_name("redis-cli"))
    def db_is_empty():
        result = subprocess.run([cli, "-p", str(port), "-n", "9", "DBSIZE"],
                                capture_output=True, text=True)
        if result.returncode:
            return False
        assert result.stdout.strip() == "0", "test Redis DB 9 is not empty"
        return True
    eventually(db_is_empty, [server])
    print("Private Redis DB 9 verified empty", flush=True)
    return f"redis://127.0.0.1:{port}?db=9&cluster_name=test"


def run(binary, root, stack):
    with contextlib.ExitStack() as reservations:
        ports = []
        for _ in range(21):
            sock = reservations.enter_context(socket.socket())
            sock.bind(("0.0.0.0", 0))
            ports.append(sock.getsockname()[1])
    proxies = [ports[:2], ports[2:4]]
    backends = [ports[4:8], ports[8:12]]
    standbys = [ports[12:16], ports[16:20]]
    uri = start_coordination(root, ports[20], stack)
    common = {"kvcm.service.io_thread_num": 1, "kvcm.service.worker_thread_num": 2,
              "kvcm.metrics.reporter_type": "logging"}
    proxy_configs = [dict(common, **{"kvcm.service.worker_type": "proxy",
                                     "kvcm.service.rpc_port": rpc_port, "kvcm.service.http_port": http_port})
                     for rpc_port, http_port in proxies]
    discovery = "static://" + ",".join(f"127.0.0.1:{p[0]}" for p in proxies)
    manager_configs = []
    for i, (rpc_port, http_port, admin_rpc, admin_http) in enumerate(backends):
        storage_root = root / f"storage-{i}"
        storage_root.mkdir()
        startup = root / f"startup-{i}.json"
        startup.write_text(json.dumps({
            "storage_config": {"type": "file", "global_unique_name": f"local-{i}", "storage_spec": {
                "root_path": str(storage_root), "key_count_per_file": 8}},
            "instance_group": {"name": "group", "storage_candidates": [f"local-{i}"], "global_quota_group_name": "group",
                "max_instance_count": 64, "version": 1,
                "quota": {"capacity": 1048576, "quota_config": [{"storage_type": "file", "capacity": 1048576}]},
                "cache_config": {"reclaim_strategy": {"reclaim_policy": 1, "trigger_strategy": {"used_percentage": 0.8},
                                                      "delay_before_delete_ms": 1000}, "cache_prefer_strategy": 2,
                    "meta_indexer_config": {"max_key_count": 1000, "mutex_shard_num": 16, "batch_key_size": 16,
                        "meta_storage_backend_config": {"storage_type": "local", "storage_uri": ""}}}}}))
        registry_uri = (f"redis://127.0.0.1:{ports[20]}?db=9&cluster_name=registry-{i}"
                        if uri.startswith("redis://") else f"local://{root}/registry-{i}.json")
        options = dict(common, **{"kvcm.registry_storage.uri": registry_uri,
                                  "kvcm.coordination.uri": uri,
                                  "kvcm.startup_config": startup,
                                  "kvcm.proxy.discovery_uri": discovery, "kvcm.service.rpc_port": rpc_port,
                                  "kvcm.service.http_port": http_port, "kvcm.service.admin_rpc_port": admin_rpc,
                                  "kvcm.service.admin_http_port": admin_http})
        manager_configs.append(options)
    for i, standby_ports in enumerate(standbys):
        options = dict(manager_configs[i])
        for setting, port in zip(("rpc_port", "http_port", "admin_rpc_port", "admin_http_port"), standby_ports):
            options["kvcm.service." + setting] = port
        manager_configs.append(options)
    # A missing discovery URI preserves normal election. An explicitly invalid one fails startup.
    ordinary = dict(manager_configs[0])
    ordinary.pop("kvcm.proxy.discovery_uri")
    ordinary["kvcm.coordination.uri"] = f"file://{root}/ordinary-lock"
    ordinary["kvcm.registry_storage.uri"] = f"local://{root}/ordinary-registry.json"
    unpartitioned = start(binary, root / "ordinary", ordinary, stack)
    eventually(lambda: http(backends[0][3], "checkHealth", {}).get("is_leader"), [unpartitioned])
    unpartitioned.terminate()
    assert unpartitioned.wait(timeout=45) == 0
    for i, invalid in enumerate(("", "static://missing-port")):
        directory = root / f"invalid-uri-{i}"
        directory.mkdir()
        bad_options = dict(manager_configs[0], **{"kvcm.proxy.discovery_uri": invalid})
        args = [binary]
        for k, v in bad_options.items():
            args.extend(["-e", f"{k}={v}"])
        failed = subprocess.run(args, cwd=directory, capture_output=True, timeout=10)
        assert failed.returncode != 0, (invalid, failed.stdout)
    masters = [start(binary, root / f"manager-{i}", options, stack) for i, options in enumerate(manager_configs[:2])]
    master_ports = backends + standbys
    def assign(i, count=2, status=200):
        return http(master_ports[i][3], "setPartitionTarget", {"part_id": i % 2, "part_count": count}, status)
    for master in backends:
        eventually(lambda: code(http(master[3], "checkHealth", {})) == "OK", masters)
        assert not http(master[3], "checkHealth", {}).get("is_leader")
    for invalid in ({}, {"part_id": 0}, {"part_id": -1, "part_count": 2}, {"part_id": 2, "part_count": 2},
                    {"part_id": 0, "part_count": 0}, {"part_id": 0.5, "part_count": 2},
                    {"part_id": "0", "part_count": 2}, {"part_id": 0, "part_count": 2, "extra": 1}):
        http(backends[0][3], "setPartitionTarget", invalid, 400)
    # Elect both leaders while both proxies are offline. Replayed assignments are idempotent.
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(assign, [0, 1, 0, 1, 0, 1]))
    for master in backends:
        eventually(lambda: http(master[3], "checkHealth", {}).get("is_leader"), masters)
    http(backends[0][3], "setPartitionTarget", {"part_id": 1, "part_count": 2}, 409)
    if uri.startswith("redis://"):
        cli = str(Path(os.environ["KVCM_PROXY_TEST_REDIS_SERVER"]).with_name("redis-cli"))
        def redis(*command):
            return subprocess.check_output([cli, "-p", str(ports[20]), "-n", "9", "--raw", *command], text=True).strip()
        key = "kvcm_test_kv:_TAIR_KVCM_PARTITION_COUNT/test"
        assert redis("GET", key) == "2" and redis("TTL", key) == "-1"
        for i in range(2):
            assert redis("EXISTS", f"kvcm_test_lock:_TAIR_KVCM_LEADER_KEY/test/{i}") == "1"

    processes = [start(binary, root / f"proxy-{i}", options, stack) for i, options in enumerate(proxy_configs)] + masters

    register = {"trace_id": "register", "instance_id": "alpha", "instance_group": "group", "block_size": 16,
                "model_deployment": {"model_name": "test", "dtype": "FP16", "tp_size": 1, "dp_size": 1, "pp_size": 1},
                "location_spec_infos": [{"name": "tp0", "size": 32}]}
    for instance in ("alpha", "beta"):
        req = dict(register, instance_id=instance)
        eventually(lambda: code(http(proxies[0][1], "registerInstance", req)) == "OK", processes)
        configs = json.loads(http(proxies[1][1], "registerInstance", req)["storage_configs"])
        assert {cfg["global_unique_name"] for cfg in configs} == {"local-0", "local-1"}, configs

    lookup = {"instance_id": "alpha", "query_type": "QT_PREFIX_MATCH", "block_keys": [123]}
    assert code(http(proxies[0][1], "getCacheLocationLen", lookup)) == "INVALID_ARGUMENT"
    conflict = dict(register, instance_id="conflicting")
    assert code(http(backends[1][1], "registerInstance", dict(conflict, block_size=32))) == "OK"
    assert code(http(proxies[0][1], "registerInstance", conflict)) == "DUPLICATE_ENTITY"
    assert code(http(proxies[1][1], "getInstanceInfo", {"instance_id": "conflicting"})) == "OK"
    check_event_routing(proxies, backends, register)
    # Local registries load their file at process startup. Redis-backed replicas read shared state on promotion.
    for i in (2, 3):
        master = start(binary, root / f"manager-{i}", manager_configs[i], stack)
        masters.append(master)
        processes.append(master)
        eventually(lambda: code(http(master_ports[i][3], "checkHealth", {})) == "OK", processes)
    assign(2, 3, 409)
    assign(2, 1, 409)
    assign(2)
    assign(3)
    for i, master in enumerate(standbys):
        eventually(lambda: http(master[1], "getClusterInfo", {}).get("leader_endpoint", {}).get("meta_rpc_port")
                   == backends[i][0], processes)
    if uri.startswith("redis://"):
        assert code(http(proxies[0][1], "registerInstance", dict(register, instance_id="after-standby"))) == "OK"

    sessions = {}
    for i in range(32):
        session = f"session-{i}"
        query = dict(lookup, session_id=session)
        results = [code(http(p[1], "getCacheLocationLen", query)) for p in backends]
        assert sorted(results) == ["OK", "SERVICE_NOT_READY"], results
        owner = results.index("OK")
        assert code(http(backends[owner][1], "getCacheLocationLen", dict(query, instance_id="beta"))) == "OK"
        assert code(http(backends[owner][1], "getCacheLocationLen", dict(query, instance_id="event-instance"))) == "OK"
        assert code(http(backends[owner][1], "getCacheLocationLen", dict(lookup, emb_key=session))) == "OK"
        sessions[owner] = session
        if len(sessions) == 2:
            break
    assert len(sessions) == 2
    key = {"instance_id": "alpha", "session_id": sessions[0], "trace_id": "cross-proxy"}
    direct = stack.enter_context(grpc.insecure_channel(f"127.0.0.1:{backends[0][0]}"))
    stale = rpc.MetaServiceStub(direct).GetInstanceInfo(
        meta.GetInstanceInfoRequest(instance_id="alpha", trace_id="cross-proxy"), timeout=5, metadata=(("kvcm-route-version", "6"), ("kvcm-partition", "0")))
    assert stale.header.status.code == meta.SERVICE_NOT_READY and stale.header.request_id.startswith("cross-proxy_"), stale
    eventually(lambda: code(http(proxies[1][1], "getCacheLocationLen", dict(lookup, session_id=sessions[0]))) == "OK", processes)
    for rpc_port, http_port in proxies:
        reply = http(http_port, "getClusterInfo", {"trace_id": "discovery"})
        assert reply["header"]["request_id"].startswith("discovery_"), reply
        info = reply["leader_endpoint"]
        assert info["meta_http_port"] == http_port and info["meta_rpc_port"] == rpc_port, info
        advertised = stack.enter_context(grpc.insecure_channel(f"{info['host']}:{rpc_port}"))
        discovered = rpc.MetaServiceStub(advertised).GetClusterInfo(meta.GetClusterInfoRequest(), timeout=5)
        assert discovered.header.status.code == meta.OK, discovered
    assert not {"cluster", "version"}.intersection(control.ReplicaReport.DESCRIPTOR.fields_by_name)
    def snapshots(i):
        return sorted((root / f"proxy-{i}" / "logs" / f"proxy-routes-{proxies[i][0]}").glob("*.json"))
    def latest(i):
        files = snapshots(i)
        return json.loads(files[-1].read_text()) if files else {}
    def all_replicas(i):
        return sum(len(p["replicas"]) for p in latest(i).get("partitions", [])) == 4
    for i in range(2):
        eventually(lambda: all_replicas(i), processes)
    previous = [snapshots(i) for i in range(2)]
    time.sleep(3)
    assert previous == [snapshots(i) for i in range(2)], "renewals generated duplicate snapshots"
    for i, (port, _) in enumerate(proxies):
        channel = stack.enter_context(grpc.insecure_channel(f"127.0.0.1:{port}"))
        control_rpc.ProxyControlServiceStub(channel).ReportReplica(control.ReplicaReport(
            target=control.PartitionTarget(partition=0), process_id="bad-standby", sequence=1,
            grpc_endpoint="127.0.0.1:1", partition_count=3), timeout=5)
        assert code(http(proxies[i][1], "registerInstance", register)) == "SERVICE_NOT_READY"
        assert code(http(proxies[i][1], "getCacheLocationLen", dict(lookup, session_id=sessions[0]))) == "SERVICE_NOT_READY"
        eventually(lambda: latest(i).get("count_conflict"), processes)
        assert latest(i)["partition_count"] == 2
        assert any(r["process_id"] == "bad-standby" and r["partition_count"] == 3
                   for p in latest(i)["partitions"] for r in p["replicas"])
    for i in range(2):
        eventually(lambda: code(http(proxies[i][1], "registerInstance", register)) == "OK", processes)
    print("2 proxies and 4 masters: assignment, shared RPC, snapshots, conflicting standby and lease recovery passed", flush=True)
    started = http(proxies[0][1], "startWriteCache", dict(key, block_keys=[123], write_timeout_seconds=30))
    assert code(started) == "OK" and started["write_session_id"] and started["locations"], started
    processes[0].terminate()
    assert processes[0].wait(timeout=45) == 0
    channel = stack.enter_context(grpc.insecure_channel(f"127.0.0.1:{proxies[1][0]}"))
    stub = rpc.MetaServiceStub(channel)
    finished = stub.FinishWriteCache(meta.FinishWriteCacheRequest(
        **key, write_session_id=started["write_session_id"], success_blocks={"bool_masks": {"values": [True]}}), timeout=5)
    assert finished.header.status.code == meta.OK, finished
    matched = http(proxies[1][1], "getCacheLocationLen", dict(key, query_type="QT_PREFIX_MATCH", block_keys=[123]))
    assert code(matched) == "OK" and int(matched["cache_location_len"]) == 1, matched
    # Partition failure cannot redirect to an unrelated healthy KVCM.
    masters[2].terminate()
    assert masters[2].wait(timeout=45) == 0
    processes[2].terminate()
    assert processes[2].wait(timeout=45) == 0
    eventually(lambda: code(http(proxies[1][1], "getInstanceInfo", key)) == "SERVICE_NOT_READY",
               [processes[1], processes[3]])
    assert code(http(proxies[1][1], "registerInstance", register)) == "SERVICE_NOT_READY"
    assert code(http(proxies[1][1], "getCacheLocationLen", dict(lookup, session_id=sessions[1]))) == "OK"

    missing = {"first": 0, "last": 0, "state": "no_leader"}
    eventually(lambda: missing in latest(1).get("unreported_ranges", []), [processes[1], masters[1], masters[3]])
    original = next(p["leader"] for p in latest(1)["partitions"] if p["part_id"] == 1)
    processes[3].terminate()
    assert processes[3].wait(timeout=45) == 0
    eventually(lambda: code(http(proxies[1][1], "getCacheLocationLen", dict(lookup, session_id=sessions[1]))) == "OK",
               [processes[1], masters[3]])
    def new_leader():
        return any(p["part_id"] == 1 and p["state"] == "ready" and p["leader"].endswith(f":{standbys[1][0]}")
                   for p in latest(1).get("partitions", []))
    eventually(new_leader, [processes[1], masters[3]])
    if uri.startswith("redis://"):
        assert code(http(proxies[1][1], "getCacheLocationLen",
                         dict(lookup, instance_id="after-standby", session_id=sessions[1]))) == "OK"
    assert any(original == p["leader"] for f in snapshots(1) for p in json.loads(f.read_text())["partitions"])
    print("Missing column, cross-proxy write completion and same-column failover passed", flush=True)
    for process in (processes[1], masters[3]):
        process.terminate()
        assert process.wait(timeout=45) == 0
    # The stored count survives a complete restart of all active workers.
    proxy = start(binary, root / "proxy-restart", proxy_configs[0], stack)
    master = start(binary, root / "master-restart", manager_configs[0], stack)
    eventually(lambda: code(http(backends[0][3], "checkHealth", {})) == "OK", [master, proxy])
    assign(0, 3, 409)
    assign(0, 1, 409)
    assign(0)
    eventually(lambda: code(http(proxies[0][1], "getCacheLocationLen", dict(lookup, session_id=sessions[0]))) == "OK",
               [master, proxy])
    assert code(http(proxies[0][1], "registerInstance", register)) == "SERVICE_NOT_READY"
    print("Full worker restart retained the registered count", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        root = Path(tmp)
        try:
            run(str(Path(sys.argv[1]).resolve()), root, stack)
        except BaseException:
            for logfile in root.glob("*/output"):
                print(logfile.parent.name, logfile.read_text(errors="replace")[-1500:], file=sys.stderr)
            raise
