package(default_visibility = ["//integration_test:__subpackages__"])

config_setting(
    name = "asan_enabled",
    values = {"copt": "-DADDRESS_SANITIZER"},
)

py_test(
    name = "service_dispatch_smoke",
    srcs = ["service_dispatch_smoke.py"],
    args = [
        "--binary",
        "$(location //src/master:kv_cache_manager_bin)",
    ] + select({
        # LeakSanitizer scans the heap after the service has already stopped.
        ":asan_enabled": ["--exit-timeout=60"],
        "//conditions:default": [],
    }),
    data = ["//src/master:kv_cache_manager_bin"],
    tags = ["no-remote-exec"],
    deps = [
        "//integration_test/testlib:ranged_port_util",
        "//src/master/protocol/protobuf:admin_service_py_proto",
        "//src/master/protocol/protobuf:meta_service_py_proto",
        "@pip_cpu//grpcio",
        "@pip_cpu//protobuf",
    ],
)
