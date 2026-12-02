load("@rules_python//python:pip.bzl", "compile_pip_requirements")
load(":pip.bzl", "PIP_EXTRA_ARGS")

package(default_visibility = ["//visibility:public"])

exports_files([
    "requirements_base.txt",
    "requirements_cpu.txt",
    "requirements_lock_cpu.txt",
])

compile_pip_requirements(
    name = "requirements_cpu",
    src = "requirements_cpu.txt",
    extra_args = PIP_EXTRA_ARGS,
    extra_data = [
        ":requirements_base.txt",
        "//package/kvcm_ops:requirements.txt",
    ],
    requirements_txt = "requirements_lock_cpu.txt",
    tags = ["manual"],
)
