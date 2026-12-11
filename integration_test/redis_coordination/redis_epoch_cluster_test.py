import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from integration_test.testlib.redis_server import RedisServer


def run(driver):
    binary = os.environ.get("REDIS_SERVER_BIN") or shutil.which("valkey-server") or shutil.which("redis-server")
    if not binary:
        raise RuntimeError("Set REDIS_SERVER_BIN to a Redis/Valkey server supporting cluster mode")
    with tempfile.TemporaryDirectory() as directory:
        server = RedisServer(directory)
        # Redis 6 uses port + 10000 for the cluster bus.
        while server.port > 55535:
            server.stop()
            server = RedisServer(directory)
        try:
            server.port_socket.close()
            server.port_socket = None
            with open(Path(directory) / "redis.log", "w+") as log:
                server.process = subprocess.Popen([
                    binary, "--bind", "127.0.0.1", "--port", str(server.port),
                    "--dir", directory, "--save", "", "--appendonly", "no",
                    "--cluster-enabled", "yes", "--cluster-config-file", "nodes.conf",
                ], stdout=log, stderr=subprocess.STDOUT)
                server._wait_until_ready()
                # One isolated cluster node owns every slot. It still rejects
                # cross-slot Lua scripts, while all ordinary commands reach it.
                server.command("CLUSTER", "ADDSLOTS", *range(16384))
                deadline = time.monotonic() + 10
                while "cluster_state:ok" not in server.command("CLUSTER", "INFO"):
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Redis Cluster did not become ready")
                    time.sleep(0.1)
                try:
                    server.command("EVAL", "return 1", 2, "{a}", "{b}")
                except RuntimeError as error:
                    assert "CROSSSLOT" in str(error), error
                else:
                    raise AssertionError("Test server accepted a cross-slot script")
                env = dict(os.environ, KVCM_EPOCH_CLUSTER_URI=server.uri + "?db=0")
                subprocess.run([driver], env=env, check=True, timeout=60)
        finally:
            server.stop()


if __name__ == "__main__":
    run(str(Path(sys.argv[1]).resolve()))
