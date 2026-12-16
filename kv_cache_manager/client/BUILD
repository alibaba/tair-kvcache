load("@rules_python//python:py_library.bzl", "py_library")

package(default_visibility = ["//visibility:public"])

filegroup(
    name = "object_python_sources",
    srcs = ["__init__.py", "kv_meta_object_client.py"],
)

py_library(
    name = "kv_meta_object_py_client",
    srcs = [":object_python_sources"],
    deps = [
        "//kv_cache_manager/client/pybind:kvcm_py_client_lib",
    ],
)

cc_binary(
    name = "kv_cache_manager_client.so",
    srcs = [],
    copts = [],
    linkshared = True,
    visibility = ["//visibility:public"],
    deps = [
        ":client",
    ],
)

filegroup(
    name = "include",
    srcs = glob(["include/*.h"]),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "client",
    deps = [
        ":client_impl",
        ":kv_meta_client_impl",
        ":kv_meta_object_client_impl",
        ":kv_meta_transfer_client_impl",
    ],
    alwayslink = True,
)

########################################################################

cc_library(
    name = "common",
    hdrs = [
        "include/common.h",
    ],
    strip_include_prefix = "include",
    alwayslink = True,
)

cc_library(
    name = "client_api",
    hdrs = [
        "include/kv_meta_client.h",
        "include/kv_meta_object_client.h",
        "include/kv_meta_transfer_client.h",
        "include/manager_client.h",
        "include/meta_client.h",
        "include/rtp_llm_client.h",
        "include/transfer_client.h",
    ],
    strip_include_prefix = "include",
    deps = [
        ":common",
        "//src/master/common:kv_meta_constants",
    ],
    alwayslink = True,
)

cc_library(
    name = "kv_meta_client_impl",
    srcs = ["src/kv_meta_client_impl.cc"],
    hdrs = ["src/kv_meta_client_impl.h"],
    deps = [
        ":client_api",
        "//src/master/common:logger",
        "//src/master/data_storage:common_define",
        "//src/master/protocol/protobuf:service_cc_grpc",
    ],
    alwayslink = True,
)

cc_library(
    name = "kv_meta_transfer_client_impl",
    srcs = ["src/kv_meta_transfer_client_impl.cc"],
    hdrs = ["src/kv_meta_transfer_client_impl.h"],
    deps = [
        ":client_api",
        "//kv_cache_manager/client/src/internal/config",
        "//kv_cache_manager/client/src/internal/sdk",
        "//src/master/common:logger",
        "//src/master/data_storage:common_define",
    ],
    alwayslink = True,
)

cc_library(
    name = "kv_meta_object_client_impl",
    srcs = ["src/kv_meta_object_client_impl.cc"],
    hdrs = ["src/kv_meta_object_client_impl.h"],
    deps = [
        ":client_api",
        ":kv_meta_client_impl",
        ":kv_meta_transfer_client_impl",
        "//src/master/common:logger",
        "//src/master/data_storage:common_define",
    ],
    alwayslink = True,
)

cc_library(
    name = "client_impl",
    srcs = [
        "src/manager_client_impl.cc",
        "src/meta_client_impl.cc",
        "src/rtp_llm_client_impl.cc",
        "src/transfer_client_impl.cc",
    ],
    hdrs = [
        "src/manager_client_impl.h",
        "src/meta_client_impl.h",
        "src/rtp_llm_client_impl.h",
        "src/transfer_client_impl.h",
    ],
    deps = [
        ":client_api",
        "//kv_cache_manager/client/src/internal/config",
        "//kv_cache_manager/client/src/internal/sdk",
        "//kv_cache_manager/client/src/internal/stub:grpc_stub",
        "//src/master/common:env_util",
        "//src/master/common:string_util",
    ],
    alwayslink = True,
)
