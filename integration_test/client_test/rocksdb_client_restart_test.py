#!/usr/bin/env python3
"""Native C++ Client + Master + local RocksDB/file restart regression."""

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


class RestartCase:
    def __init__(self, master, client, root, asynchronous):
        self.master = master
        self.client = client
        self.root = root
        self.root.mkdir(mode=0o700)
        self.process = None
        self.log = None
        self.term = 0
        self.sockets = []
        self.steps = []
        self.report = {
            "result": "RUNNING",
            "rocksdb_async": asynchronous,
            "scope": "native C++ Client and Master with CPU file payloads",
            "proxy": "not included",
            "steps": self.steps,
        }
        try:
            for _ in range(4):
                listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sockets.append(listener)
                listener.bind(("127.0.0.1", 0))
            self.ports = [listener.getsockname()[1] for listener in self.sockets]
            self.configure(asynchronous)
        except BaseException:
            self.close()
            raise

    def configure(self, asynchronous):
        data_root = self.root / "data"
        data_root.mkdir()
        storage = {
            "type": "file",
            "global_unique_name": "restart-file",
            "storage_spec": {"root_path": str(data_root), "key_count_per_file": 8},
        }
        group = {
            "name": "rocks-client-restart",
            "storage_candidates": ["restart-file"],
            "global_quota_group_name": "restart-quota",
            "max_instance_count": 2,
            "version": 1,
            "user_data": "",
            "quota": {
                "capacity": 16777216,
                "quota_config": [{"storage_type": "file", "capacity": 16777216}],
            },
            "cache_config": {
                "reclaim_strategy": {
                    "reclaim_policy": 1,
                    "trigger_strategy": {"used_percentage": 0.8},
                    "delay_before_delete_ms": 0,
                },
                "cache_prefer_strategy": 2,
                "meta_indexer_config": {
                    "max_key_count": 1000,
                    "mutex_shard_num": 16,
                    "batch_key_size": 16,
                    "meta_storage_backend_config": {
                        "storage_type": "cached",
                        "memory_primary": True,
                        "storage_uri": (
                            f"rocksdb://{self.root / 'metadata'}?persistent_type=rocksdb"
                            f"&cache_type=local&capacity=32&rocksdb_async={asynchronous}"
                        ),
                    },
                },
            },
        }
        write_json(self.root / "startup.json", {"storage_config": storage, "instance_group": group})
        self.config = self.root / "server.conf"
        values = {
            "kvcm.registry_storage.uri": f"local://{self.root / 'registry.json'}",
            "kvcm.coordination.uri": "memory://",
            "kvcm.startup_config": self.root / "startup.json",
            "kvcm.service.advertised_host": "127.0.0.1",
            "kvcm.service.rpc_port": self.ports[0],
            "kvcm.service.http_port": self.ports[1],
            "kvcm.service.admin_rpc_port": self.ports[2],
            "kvcm.service.admin_http_port": self.ports[3],
            "kvcm.service.io_thread_num": 1,
            "kvcm.service.worker_thread_num": 2,
            "kvcm.service.grpc_max_threads": 2,
            "kvcm.service.grpc_cq_thread_num": 1,
            "kvcm.service.worker_shutdown_mode": "drain",
            "kvcm.leader_elector.lease_ms": 10000,
            "kvcm.leader_elector.loop_interval_ms": 100,
            "kvcm.metrics.reporter_type": "dummy",
            # Isolate persistence/restart from background payload-existence GC.
            "kvcm.cache_gc.enabled": "false",
        }
        self.config.write_text(
            "".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8"
        )
        for instance in ("a", "b"):
            write_json(self.root / f"client-{instance}.json", {
                "instance_group": group["name"],
                "instance_id": f"restart-instance-{instance}",
                "address": [f"127.0.0.1:{self.ports[0]}"],
                "block_size": 128,
                "location_spec_infos": {"tp0": 4096},
                "meta_channel_config": {"call_timeout": 2000},
                "sdk_config": {},
                "model_deployment": {
                    "model_name": "restart-model",
                    "dtype": "FP8",
                    "use_mla": False,
                    "tp_size": 1,
                    "dp_size": 1,
                    "pp_size": 1,
                    "pp_infos": ["layer0"],
                },
            })
        self.report.update(
            ports=self.ports, master_sha256=sha256(self.master), client_sha256=sha256(self.client)
        )
        self.save_report()

    def save_report(self):
        write_json(self.root / "report.json", self.report)

    def request(self, path, payload):
        connection = http.client.HTTPConnection("127.0.0.1", self.ports[1], timeout=2)
        try:
            connection.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
            response = connection.getresponse()
            value = json.loads(response.read())
            require(response.status == 200, f"{path}: HTTP status {response.status}")
            return value
        finally:
            connection.close()

    def wait_ready(self, allow_missing=False, timeout=30):
        pending = {"a", "b"}
        last_responses = {}
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            require(self.process.poll() is None, f"Master exited: see master-{self.term}.log")
            for instance in sorted(pending):
                try:
                    # GetCacheLocation can return INSTANCE_NOT_EXIST before admission
                    # when its per-instance metrics collector is missing.
                    probe = {"trace_id": "client-restart-ready", "instance_id": f"restart-instance-{instance}"}
                    response = self.request("/api/getInstanceInfo", probe)
                    if not allow_missing and response.get("header", {}).get("status", {}).get("code") == "OK":
                        response = self.request("/api/getCacheLocation", {
                            **probe, "query_type": "QT_PREFIX_MATCH", "block_keys": [100000],
                        })
                except (OSError, http.client.HTTPException) as error:
                    last_responses[instance] = str(error)
                    continue
                last_responses[instance] = response
                status = response.get("header", {}).get("status", {})
                code = status.get("code")
                if code == ("INSTANCE_NOT_EXIST" if allow_missing else "OK"):
                    pending.remove(instance)
                elif code in ("SERVICE_NOT_READY", "SERVER_NOT_LEADER"):
                    continue
                else:
                    raise AssertionError(f"Master readiness rejected for {instance}: {response}")
            if not pending:
                return
            time.sleep(0.05)
        raise AssertionError(f"Master readiness timed out: {last_responses}")

    def start(self):
        self.term += 1
        for listener in self.sockets:
            listener.close()
        self.sockets = []
        environment = {
            key: value for key, value in os.environ.items()
            if not key.lower().startswith(("kvcm.", "kvcm_"))
        }
        environment.update(KVCM_LOG_TO_CONSOLE="1", KVCM_LOG_LEVEL="INFO")
        self.log = (self.root / f"master-{self.term}.log").open("wb")
        self.process = subprocess.Popen(
            [str(self.master), "-c", str(self.config)], cwd=self.root,
            env=environment, stdout=self.log, stderr=subprocess.STDOUT
        )
        # Election precedes the request gate; cached reads retain persistent fallback during recovery.
        self.wait_ready(allow_missing=self.term == 1)

    def stop(self):
        require(self.process is not None and self.process.poll() is None, "Master exited before shutdown")
        self.process.send_signal(signal.SIGTERM)
        code = self.process.wait(timeout=30)
        self.log.close()
        self.log = None
        self.process = None
        require(code == 0, f"Master graceful shutdown returned {code}")

    def probe(self, instance, phase, seed, key_base=100000):
        require(self.process.poll() is None, "Master exited before Client request")
        output = self.root / f"client-{len(self.steps):02d}-{phase}.log"
        command = [
            str(self.client), "--config", str(self.root / f"client-{instance}.json"),
            "--phase", phase, "--seed", str(seed), "--key-base", str(key_base)
        ]
        with output.open("wb") as stream:
            result = subprocess.run(
                command, cwd=self.root, stdout=stream, stderr=subprocess.STDOUT, timeout=45
            )
        require(result.returncode == 0,
                f"Client {phase}/{instance} failed: see {output.name}\n{output.read_text(errors='replace')[-4096:]}")
        receipts = []
        for line in output.read_text(errors="replace").splitlines():
            try:
                receipt = json.loads(line)
                if receipt.get("status") == "PASS":
                    receipts.append(receipt)
            except (json.JSONDecodeError, AttributeError):
                pass
        require(len(receipts) == 1 and receipts[0].get("phase") == phase, "missing exact Client receipt")
        receipt = receipts[0]
        expected_bytes = 16384 if phase in ("write", "read") else 0
        require(receipt.get("verified_bytes") == expected_bytes and receipt.get("seed") == seed,
                "unexpected Client verification extent")
        self.steps.append({
            "term": self.term, "instance": instance, "phase": phase,
            "key_base": key_base, "receipt": receipt, "log": output.name
        })
        self.save_report()

    def run(self):
        try:
            self.start()
            self.probe("a", "register", 17)
            self.probe("b", "register", 29)
            self.wait_ready()
            self.probe("a", "write", 17)
            self.probe("b", "miss", 29)
            self.probe("b", "write", 29)
            self.probe("a", "read", 17)
            self.stop()
            require((self.root / "registry.json").is_file(), "file registry was not persisted")
            require(len(list((self.root / "metadata").glob("instance-*/CURRENT"))) == 2,
                    "expected two independent persistent Instance databases")
            self.start()
            self.probe("a", "read", 17)
            self.probe("b", "read", 29)
            self.probe("a", "write", 37, key_base=200000)
            self.probe("a", "read", 17)
            self.probe("b", "read", 29)
            self.probe("a", "remove", 17)
            self.probe("a", "miss", 17)
            self.probe("a", "read", 37, key_base=200000)
            self.probe("b", "read", 29)
            self.stop()
            self.start()
            self.probe("a", "miss", 17)
            self.probe("a", "read", 37, key_base=200000)
            self.probe("b", "read", 29)
            self.stop()
            self.report["result"] = "PASS"
            self.report["verified_bytes"] = sum(step["receipt"]["verified_bytes"] for step in self.steps)
            self.save_report()
            print(
                f"PASS native Client/Master rocksdb_async={self.report['rocksdb_async']}, "
                f"{len(self.steps)} Client processes, {self.report['verified_bytes']} verified bytes",
                flush=True
            )
        except BaseException as error:
            self.report.update(result="FAIL", error=str(error))
            self.save_report()
            raise
        finally:
            self.close()

    def close(self):
        for listener in self.sockets:
            listener.close()
        self.sockets = []
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        if self.log is not None:
            self.log.close()
            self.log = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", required=True, type=Path)
    parser.add_argument("--client", required=True, type=Path)
    parser.add_argument("--workdir", type=Path)
    args = parser.parse_args()
    master, client = args.master.resolve(), args.client.resolve()
    require(master.is_file() and client.is_file(), "both real binaries must exist")
    if args.workdir:
        root = args.workdir.resolve()
        root.mkdir(mode=0o700)
    else:
        parent = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR", os.environ.get("TEST_TMPDIR"))
        root = Path(tempfile.mkdtemp(prefix="native-client-rocks-", dir=parent))
    print(f"Evidence: {root}", flush=True)
    for mode in ("true", "false"):
        RestartCase(master, client, root / f"async-{mode}", mode).run()
    print("NATIVE_CLIENT_ROCKSDB_RESTART_PASS (direct Client/Master; no Proxy or GPU)", flush=True)


if __name__ == "__main__":
    main()
