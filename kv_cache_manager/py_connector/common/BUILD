load("//bazel:version.bzl", "version_info_py")

package(default_visibility = ["//visibility:public"])

label_flag(
    name = "discovery_extension",
    build_setting_default = "//open_source/tair_kvcache_plugins:common",
)

version_info_py(name = "gen_version_info")

py_library(
    name = "common",
    srcs = glob(["*.py"]) + [":gen_version_info"],
    imports = ["../../.."],
    deps = [
        ":discovery_extension",
        "@pip_cpu//orjson",
        "@pip_cpu//pyzmq",
        "@pip_cpu//requests",
    ],
)

# Keep the standalone Manager client dependency surface intentionally small.
# In particular, do not pull types.py or tp_coordinator.py into its wheel: those
# modules add torch/attrs/zmq dependencies that the HTTP client does not need.
py_library(
    name = "manager_client",
    srcs = [
        "logger.py",
        "manager_client.py",
        "service_discovery.py",
        "service_discovery_factory.py",
        "static_service_discovery.py",
        ":gen_version_info",
    ],
    imports = ["../../.."],
    deps = [
        ":discovery_extension",
        "@pip_cpu//requests",
    ],
)
