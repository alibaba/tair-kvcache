load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")
load("@rules_python//python:packaging.bzl", "py_package", "py_wheel")
load("@python_abi//:abi.bzl", "python_abi")
load("@python_platform//:platform.bzl", "python_platform")


cc_library(
    name = "py_host_registration",
    hdrs = ["py_host_registration.h"],
    deps = [
        "//kv_cache_manager/client:common",
    ],
)

pybind_extension(
    name = "kvcm_py_client",
    srcs = [
        "kv_meta_object_native_api.h",
        "py_client_binding.cc",
        "python_client_owner.h",
    ],
    deps = [
        ":py_host_registration",
        "//kv_cache_manager/client:client",
        "//kv_cache_manager/common:logger",
    ],
    visibility = ["//visibility:public"],
)

cc_test(
    name = "PyHostRegistrationTest",
    srcs = ["py_host_registration_test.cc"],
    deps = [
        ":py_host_registration",
        "//kv_cache_manager/common:unittest",
    ],
)

pybind_extension(
    name = "kvcm_owner_lifetime_test",
    srcs = ["owner_lifetime_test.cc", "python_client_owner.h"],
)

py_library(
    name = "owner_lifetime_test_lib",
    data = [":kvcm_owner_lifetime_test.so"],
    imports = ["."],
    visibility = ["//kv_cache_manager/client/test:__pkg__"],
)

py_library(
    name = "kvcm_py_client_lib",
    data = [
        "//kv_cache_manager/client/pybind:kvcm_py_client.so",
    ],
    imports = ["."],
    visibility = ["//visibility:public"],
)

py_package(
    name = "kvcm_py_client_lib_pkg",
    visibility = ["//visibility:private"],
    deps = [
        ":kvcm_py_client_lib",
        "//kv_cache_manager/client:kv_meta_object_py_client",
    ],
)

py_wheel(
    name = "kvcm_py_client_lib_wheel",
    abi = python_abi(),
    classifiers = [
        "Programming Language :: Python :: 3",
    ],
#    description_file = "DESCRIPTION.md",
    distribution = "kvcm_py_client",
#    extra_distinfo_files = {
#        "//:LICENSE": "LICENSE",
#    },
    python_requires = ">=3.9",
    python_tag = python_abi(),
    stamp = 1,
    version = "{STABLE_KVCM_VERSION}+{STABLE_BUILD_TIMESTAMP}.{STABLE_GIT_COMMIT}",
    deps = [
        ":kvcm_py_client_lib_pkg",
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

py_test(
    name = "KvMetaObjectPythonWheelTest",
    size = "small",
    srcs = ["kv_meta_object_client_wheel_test.py"],
    args = ["$(location :kvcm_py_client_lib_wheel)"],
    data = [":kvcm_py_client_lib_wheel"],
    main = "kv_meta_object_client_wheel_test.py",
)
