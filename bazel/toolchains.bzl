"""Configure the standalone or embedding workspace's installed SDKs."""

load("@rules_cuda//cuda:repositories.bzl", "register_detected_cuda_toolchains", "rules_cuda_dependencies")
load("@rules_pkg//toolchains:rpmbuild_configure.bzl", "find_system_rpmbuild")
load("//3rdparty/cuda_config:cuda_configure.bzl", "cuda_configure")
load("//3rdparty/gpus:musa_configure.bzl", "musa_configure")
load("//3rdparty/py:python_configure.bzl", "declare_python_abi", "declare_python_platform", "python_configure")

def public_toolchains():
    if not native.existing_rule("local_config_cuda"):
        cuda_configure(name = "local_config_cuda")
    if not native.existing_rule("local_config_musa"):
        musa_configure(name = "local_config_musa")
    if not native.existing_rule("local_config_python"):
        python_configure(name = "local_config_python")
    if not native.existing_rule("python_abi"):
        declare_python_abi(name = "python_abi", python_version = "3")
    if not native.existing_rule("python_platform"):
        declare_python_platform(name = "python_platform", python_version = "3")
    if not native.existing_rule("rules_pkg_rpmbuild"):
        find_system_rpmbuild(name = "rules_pkg_rpmbuild")
    if not native.existing_rule("local_cuda"):
        rules_cuda_dependencies()
    register_detected_cuda_toolchains()
