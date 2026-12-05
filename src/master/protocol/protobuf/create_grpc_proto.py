# create_grpc_proto.py
import subprocess
import sys


def main():
    if len(sys.argv) not in (3, 4):
        print("Usage: create_grpc_proto.py <proto_file> <output_dir> [proto_root]")
        sys.exit(1)

    proto_file = sys.argv[1]
    output_dir = sys.argv[2]
    proto_root = sys.argv[3] if len(sys.argv) == 4 else "."

    subprocess.run(
        [
            sys.executable,
            "-m",
            "grpc_tools.protoc",
            f"-I{proto_root}",
            f"--python_out={output_dir}",
            f"--grpc_python_out={output_dir}",
            proto_file,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
