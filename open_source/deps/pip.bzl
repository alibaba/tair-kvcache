"""Python dependencies selected explicitly by the root WORKSPACE."""

load("@rules_python//python:pip.bzl", "pip_parse")

PIP_EXTRA_ARGS = [
    "--cache-dir=~/.cache/pip",
    "--index-url=https://mirrors.aliyun.com/pypi/simple/",
    "--verbose",
    "--log=/tmp/bazel-pip-timings.log",
]

def pip_deps(requirements_lock = Label("//open_source/deps:requirements_lock_cpu.txt"), extra_pip_args = PIP_EXTRA_ARGS):
    pip_parse(
        name = "pip_cpu",
        requirements_lock = requirements_lock,
        extra_pip_args = extra_pip_args,
        timeout = 3600,
    )
