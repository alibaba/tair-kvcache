load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")
load("@rules_python//python:packaging.bzl", "py_package", "py_wheel")
load("@python_abi//:abi.bzl", "python_abi")
load("@python_platform//:platform.bzl", "python_platform")

py_library(
    name = "sglang_connector",
    srcs = ["connector.py"],
    deps = ["//kv_cache_manager/py_connector/common:common",
            "//kv_cache_manager/client/pybind:kvcm_py_client_lib"]
)


py_package(
    name = "sglang_connector_pkg",
    visibility = ["//visibility:private"],
    deps = [
        ":sglang_connector",
    ],
    packages = [
        "kv_cache_manager",
        "tair_kvcache_plugins",
        "open_source.tair_kvcache_plugins",
        "_solib_k8/_U_S_Sthirdparty_S3fs_Chf3fs___Uthirdparty_S3fs"
        # Do not include cuda library & libnuma, use the system-installed dynamic libraries.
    ]
)

py_wheel(
    strip_path_prefixes = ["open_source"],
    name = "kvcm_sglang_connector_wheel",
    visibility = ["//visibility:public"],
    abi = python_abi(),
    classifiers = [
        "Programming Language :: Python :: 3",
    ],
#    description_file = "DESCRIPTION.md",
    distribution = "kvcm_sglang_connector",
#    extra_distinfo_files = {
#        "//:LICENSE": "LICENSE",
#    },
    python_requires = ">=3.9",
    python_tag = python_abi(),
    stamp = 1,
    version = "{STABLE_KVCM_VERSION}+{STABLE_BUILD_TIMESTAMP}.{STABLE_GIT_COMMIT}",
    deps = [
        ":sglang_connector_pkg",
    ],
    platform = select({
        "@bazel_tools//src/conditions:windows_x64": "win_amd64",
        "@bazel_tools//src/conditions:windows_arm64": "win_arm64",
        "@bazel_tools//src/conditions:darwin_x86_64": "macosx_14_0_x86_64",
        "@bazel_tools//src/conditions:darwin_arm64": "macosx_14_0_arm64",
        "@bazel_tools//src/conditions:linux_x86_64": python_platform() + "_x86_64",
        "@bazel_tools//src/conditions:linux_aarch64": python_platform() + "_aarch64",
    }),
)
