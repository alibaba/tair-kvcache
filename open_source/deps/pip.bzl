"""Python dependencies selected explicitly by the root WORKSPACE."""

load("@rules_python//python:pip.bzl", "pip_parse")

_DEFAULT_INDEX_URL = "https://mirrors.aliyun.com/pypi/simple/"

def _pip_args(index_url):
    return [
        "--cache-dir=~/.cache/pip",
        "--index-url=" + index_url,
        "--verbose",
    ]

# Keep the download override out of the generated lock file.
PIP_EXTRA_ARGS = _pip_args(_DEFAULT_INDEX_URL)

def pip_deps(requirements_lock = Label("//open_source/deps:requirements_lock_cpu.txt"), extra_pip_args = None):
    if extra_pip_args == None:
        extra_pip_args = _pip_args("${BAZEL_PIP_INDEX_URL:-%s}" % _DEFAULT_INDEX_URL)
    pip_parse(
        name = "pip_cpu",
        requirements_lock = requirements_lock,
        extra_pip_args = extra_pip_args,
        envsubst = ["BAZEL_PIP_INDEX_URL"],
        timeout = 3600,
    )
