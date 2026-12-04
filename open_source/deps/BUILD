load("@rules_python//python:pip.bzl", "compile_pip_requirements")
load(":pip.bzl", "PIP_EXTRA_ARGS")

package(default_visibility = ["//visibility:public"])

exports_files([
    "requirements_base.txt",
    "requirements_cpu.txt",
    "requirements_kvcm_ops.txt",
    "requirements_lock_cpu.txt",
])

compile_pip_requirements(
    name = "requirements_cpu",
    src = "requirements_cpu.txt",
    data = [
        ":requirements_base.txt",
        ":requirements_kvcm_ops.txt",
    ],
    extra_args = PIP_EXTRA_ARGS,
    requirements_txt = "requirements_lock_cpu.txt",
    tags = ["manual"],
)
