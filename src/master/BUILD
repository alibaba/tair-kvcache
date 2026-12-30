load("@hedron_compile_commands//:refresh_compile_commands.bzl", "refresh_compile_commands")
load("@rules_python//python:py_test.bzl", "py_test")
load("//bazel:arch_select.bzl", "requirement")
load("//bazel:bundle.bzl", "bundle_files")
load("//bazel:layer_deps.bzl", "layer_deps_test")

package(default_visibility = ["//visibility:public"])

# ---------------------------------------------------------------------------
# Unidirectional server dependency chain visibility guardrails
#
# Core server chain (see AGENTS.md and docs/design/module_architecture.md):
#     service -> manager -> meta -> config -> data_storage -> common
#
# Each package_group keeps "public" for external embedding workspaces and
# non-server tooling while excluding lower/unrelated repo-local layers via
# Bazel negative package specifications (repo-scoped in Bazel 6.4+).
# Narrow documented exceptions are declared per-target in the owning BUILD.
# ---------------------------------------------------------------------------

package_group(
    name = "layer_service_visibility",
    packages = [
        "public",
        "-//kv_cache_manager/client/...",
        "-//kv_cache_manager/py_connector/...",
        "-//src/master/common/...",
        "-//src/master/config/...",
        "-//src/master/data_storage/...",
        "-//src/master/event/...",
        "-//src/master/manager/...",
        "-//src/master/meta/...",
        "-//src/master/metrics/...",
        "-//src/master/optimizer/...",
        "-//src/master/protocol/...",
    ],
)

package_group(
    name = "layer_manager_visibility",
    packages = [
        "public",
        "-//kv_cache_manager/client/...",
        "-//kv_cache_manager/py_connector/...",
        "-//src/master/common/...",
        "-//src/master/config/...",
        "-//src/master/data_storage/...",
        "-//src/master/event/...",
        "-//src/master/meta/...",
        "-//src/master/metrics/...",
        "-//src/master/optimizer/...",
        "-//src/master/protocol/...",
    ],
)

package_group(
    name = "layer_meta_visibility",
    packages = [
        "public",
        "-//kv_cache_manager/client/...",
        "-//kv_cache_manager/py_connector/...",
        "-//src/master/common/...",
        "-//src/master/config/...",
        "-//src/master/data_storage/...",
        "-//src/master/event/...",
        "-//src/master/metrics/...",
        "-//src/master/optimizer/...",
        "-//src/master/protocol/...",
    ],
)

package_group(
    name = "layer_config_visibility",
    packages = [
        "public",
        "-//src/master/common/...",
        "-//src/master/data_storage/...",
        "-//src/master/event/...",
        "-//src/master/protocol/...",
    ],
)

package_group(
    name = "layer_data_storage_visibility",
    packages = [
        "public",
        "-//src/master/common/...",
        "-//src/master/event/...",
        "-//src/master/metrics/...",
        "-//src/master/protocol/...",
    ],
)

package_group(
    name = "layer_event_visibility",
    packages = [
        "public",
        "-//kv_cache_manager/client/...",
        "-//kv_cache_manager/py_connector/...",
        "-//src/master/common/...",
        "-//src/master/config/...",
        "-//src/master/data_storage/...",
        "-//src/master/meta/...",
        "-//src/master/metrics/...",
        "-//src/master/protocol/...",
    ],
)

package_group(
    name = "layer_metrics_visibility",
    packages = [
        "public",
        "-//kv_cache_manager/client/...",
        "-//kv_cache_manager/py_connector/...",
        "-//src/master/common/...",
        "-//src/master/config/...",
        "-//src/master/data_storage/...",
        "-//src/master/event/...",
        "-//src/master/protocol/...",
    ],
)

package_group(
    name = "layer_optimizer_visibility",
    packages = [
        "public",
        "-//kv_cache_manager/client/...",
        "-//kv_cache_manager/py_connector/...",
        "-//src/master/common/...",
        "-//src/master/config/...",
        "-//src/master/data_storage/...",
        "-//src/master/event/...",
        "-//src/master/manager/...",
        "-//src/master/meta/...",
        "-//src/master/metrics/...",
        "-//src/master/protocol/...",
        "-//src/master/service/...",
    ],
)

# Hosts linking a private static TLS implementation can hide its symbols from
# dynamically loaded clients without replacing either server binary target.
config_setting(
    name = "hide_tls_symbols",
    values = {"define": "server_hide_tls_symbols=true"},
)

SERVER_LINK_FEATURES = select({
    ":hide_tls_symbols": ["-supports_start_end_lib"],
    "//conditions:default": [],
})
SERVER_LINKOPTS = select({
    ":hide_tls_symbols": ["-Wl,--exclude-libs,libssl.a:libcrypto.a:libssl.pic.a:libcrypto.pic.a"],
    "//conditions:default": [],
})


cc_binary(
    name = "main",
    features = SERVER_LINK_FEATURES,
    linkopts = SERVER_LINKOPTS,
    srcs = [
        "main.cpp",
    ],
    deps = [
        "//src/master/service",
    ],
)

cc_binary(
    name = "kv_cache_manager_bin",
    features = SERVER_LINK_FEATURES,
    linkopts = SERVER_LINKOPTS,
    srcs = [
        "main.cpp",
    ],
    deps = [
        "//src/master/service",
    ],
)

bundle_files(
    name = "kv_cache_manager_package",
    srcs = [
        ":kv_cache_manager_bin",
    ],
    prefix = "usr/local/bin",
    tags = [
        "manual",
        "no-remote-exec",
    ],
    visibility = ["//visibility:public"],
    deps = [],
)

requirement([
    "grpcio-tools",
    "setuptools",
])

refresh_compile_commands(
    name = "refresh_compile_commands",
    #    exclude_headers = "all",
    # exclude_headers = "external",
    # exclude_external_sources = True,
    targets = {
        "//src/master/...": "",
        "//kv_cache_manager/...": "",
        "//integration_test/client_test/...": "",
    },
)

layer_deps_test(
    name = "layer_deps_test",
    size = "small",
    targets = [
        "//kv_cache_manager/client:client",
        "//kv_cache_manager/client:kv_meta_object_client_impl",
        "//src/master:main",
        "//src/master/common:common",
        "//src/master/config:config",
        "//src/master/data_storage:data_storage",
        "//src/master/event:optimizer_event_publisher",
        "//src/master/manager:cache_manager",
        "//src/master/manager:kv_meta_manager",
        "//src/master/meta:meta",
        "//src/master/metrics:metrics_reporter_factory",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/metrics:redis_health_metrics",
        "//src/master/optimizer:lite_hit_main",
        "//src/master/optimizer:online_optimizer_server_main",
        "//src/master/optimizer:optimizer_main",
        "//src/master/service:server",
        "//src/master/service/grpc_service:grpc_service",
        "//src/master/service/grpc_service:optimizer_event_service_grpc",
        "//src/master/service/http_service:http_service",
        "//src/master/service/replication:metadata_replication",
        "//src/master/service/util:manager_message_proto_util",
        "//src/master/service/util:service_call_guard",
    ],
)

py_test(
    name = "layer_deps_checker_test",
    size = "small",
    srcs = ["//bazel:check_layer_deps_test.py"],
    main = "//bazel:check_layer_deps_test.py",
    deps = ["//bazel:check_layer_deps_lib"],
)
