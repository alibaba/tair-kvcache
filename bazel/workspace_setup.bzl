"""Shared WORKSPACE setup for standalone and embedding builds.

Call after declaring the pinned repositories. Dependency definitions belong to
the host workspace; this stage initializes their toolchains and generated repos.
"""

load("//thirdparty/cuda_config:cuda_configure.bzl", "cuda_configure")
load("//thirdparty/gpus:musa_configure.bzl", "musa_configure")
load("//thirdparty/py:python_configure.bzl", "declare_python_abi", "declare_python_platform", "python_configure")
load("//bazel/python:pip.bzl", "pip_deps")
load("@rules_pkg//toolchains:rpmbuild_configure.bzl", "find_system_rpmbuild")
load("@hedron_compile_commands//:workspace_setup.bzl", "hedron_compile_commands_setup")
load("@rules_cuda//cuda:repositories.bzl", "register_detected_cuda_toolchains", "rules_cuda_dependencies")

def workspace_setup(pip_setup = pip_deps):
    cuda_configure(name = "local_config_cuda")
    musa_configure(name = "local_config_musa")
    python_configure(name = "local_config_python")
    pip_setup()
    declare_python_abi(name = "python_abi", python_version = "3")
    declare_python_platform(name = "python_platform", python_version = "3")
    find_system_rpmbuild(name = "rules_pkg_rpmbuild")
    hedron_compile_commands_setup()
    rules_cuda_dependencies()
    register_detected_cuda_toolchains()
