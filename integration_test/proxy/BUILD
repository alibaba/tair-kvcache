package(default_visibility = ["//integration_test:__subpackages__"])

py_test(
    name = "deployment_test",
    size = "medium",
    srcs = ["deployment_test.py"],
    args = ["$(location //src/master:kv_cache_manager_bin)"],
    data = [
        "//src/master:kv_cache_manager_bin",
        "//package/etc:default_server_confs",
        "//package/script:start_server_script",
    ],
    tags = ["no-remote-exec"],
    deps = ["//package/kvcm_ops:kvcm_ops_lib"],
)

# The injected fault runs inside an actual Master, before its business gate opens.
cc_binary(
    name = "promotion_fault_master",
    testonly = True,
    srcs = ["promotion_fault_master.cc"],
    linkopts = ["-Wl,--wrap=_ZN16kv_cache_manager12CacheManager26StartCacheGarbageCollectorEv"],
    deps = ["//src/master/service"],
)

py_test(
    name = "partition_proxy_test",
    srcs = ["partition_proxy_test.py"],
    args = ["$(location //src/master:kv_cache_manager_bin)", "$(location :promotion_fault_master)"],
    data = ["//src/master:kv_cache_manager_bin", ":promotion_fault_master"],
    tags = ["no-remote-exec"],
    deps = [
        "//src/master/protocol/protobuf:meta_service_py_proto",
        "//src/master/protocol/protobuf:proxy_control_service_py_proto",
        "@pip_cpu//grpcio",
        "@pip_cpu//protobuf",
    ],
)

py_test(
    name = "partition_proxy_scenarios_test",
    size = "large",
    srcs = ["partition_proxy_scenarios_test.py", "partition_proxy_test.py"],
    main = "partition_proxy_scenarios_test.py",
    args = ["$(location //src/master:kv_cache_manager_bin)"],
    data = ["//src/master:kv_cache_manager_bin"],
    tags = ["manual", "no-remote-exec"],
    deps = [
        "//src/master/protocol/protobuf:meta_service_py_proto",
        "//src/master/protocol/protobuf:proxy_control_service_py_proto",
        "@pip_cpu//grpcio",
        "@pip_cpu//protobuf",
    ],
)
