"""Preload the ASan runtime linked by the extension before starting Python."""

import os
import re
import subprocess
import sys


def preload_libraries(extension):
    # GCC Toolset's unversioned libasan.so can be a linker script.
    dynamic = subprocess.check_output(["readelf", "-d", extension], text=True)
    needed = re.findall(r"\(NEEDED\).*\[([^]]+)\]", dynamic)
    # ASan must load first, with __cxa_throw available before Python imports the extension.
    libraries = []
    for prefix in ("libasan.so.", "libstdc++.so."):
        matches = [name for name in needed if name.startswith(prefix)]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {prefix} dependency in {extension}, found {matches}")
        libraries.append(matches[0])
    return ":".join(libraries)


if __name__ == "__main__":
    extension, suppressions, script, *args = sys.argv[1:]
    if "ASAN_OPTIONS" in os.environ:
        os.environ["LD_PRELOAD"] = preload_libraries(extension)
        os.environ["LSAN_OPTIONS"] = f"suppressions={os.path.abspath(suppressions)}"
    os.execv(sys.executable, [sys.executable, script, *args])
