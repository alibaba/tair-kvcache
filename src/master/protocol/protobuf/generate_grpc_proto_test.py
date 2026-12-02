import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.master.protocol.protobuf import create_grpc_proto


class GenerateGrpcProtoTest(unittest.TestCase):
    def test_generated_imports_are_repository_relative(self):
        for repository in (".", "external/example~1.0"):
            with self.subTest(repository=repository), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                proto = Path(repository) / "sample" / "echo.proto"
                (root / proto).parent.mkdir(parents=True, exist_ok=True)
                (root / proto).write_text(
                    'syntax = "proto3"; package sample; '
                    'message Text { string value = 1; } '
                    'service Echo { rpc Repeat(Text) returns (Text); }'
                )
                output = root / "output" / repository
                output.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [sys.executable, create_grpc_proto.__file__, str(proto), str(output), repository],
                    cwd=root,
                    check=True,
                )
                env = os.environ.copy()
                env["PYTHONPATH"] = os.pathsep.join([str(output), *sys.path])
                subprocess.run(
                    [sys.executable, "-c", "from sample.echo_pb2 import Text; "
                     "from sample.echo_pb2_grpc import EchoStub; "
                     "assert Text.FromString(Text(value='ok').SerializeToString()).value == 'ok'"],
                    cwd=root,
                    env=env,
                    check=True,
                )


if __name__ == "__main__":
    unittest.main()
