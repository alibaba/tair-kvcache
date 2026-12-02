load("@hedron_compile_commands//:refresh_compile_commands.bzl", "refresh_compile_commands")
load("//bazel:arch_select.bzl", "requirement")
load("//bazel:bundle.bzl", "bundle_files")

package(default_visibility = ["//visibility:public"])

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
