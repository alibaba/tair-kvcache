"""Check real connector wheels in standalone or embedding workspaces."""

import argparse
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wheels", nargs="+")
    parser.add_argument("--hf3fs", action="store_true")
    args = parser.parse_args()
    for wheel in args.wheels:
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
            libraries = [name for name in names if PurePosixPath(name).name == "libhf3fs_api_shared.so"]
            assert len(libraries) == int(args.hf3fs), (wheel, libraries)
            if args.hf3fs:
                assert libraries == ["kv_cache_manager/client/pybind/hf3fs.libs/libhf3fs_api_shared.so"], libraries
                assert archive.getinfo(libraries[0]).file_size > 0
                # A fresh process must load from the installed wheel layout, not
                # from Bazel runfiles or a library loaded by the preceding wheel.
                with tempfile.TemporaryDirectory() as directory:
                    archive.extractall(directory)
                    extension = Path(directory) / "kv_cache_manager/client/pybind/kvcm_py_client.so"
                    subprocess.run(
                        [sys.executable, "-c", "import ctypes, sys; ctypes.CDLL(sys.argv[1])", str(extension)],
                        cwd=directory,
                        check=True,
                    )
            assert any(name.endswith("/kvcm_py_client.so") for name in names), wheel
            assert not any(PurePosixPath(name).name.startswith(("libcuda", "libnuma")) for name in names), wheel


if __name__ == "__main__":
    main()
