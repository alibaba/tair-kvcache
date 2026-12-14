package(default_visibility = ["//visibility:private"])

cc_test(
    name = "LruEvictionPolicyTest",
    srcs = [
        "lru_eviction_policy_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/config",
        "//src/master/optimizer/eviction_policy",
        "//src/master/meta:cache_location",
        "//src/master/data_storage:common_define",
    ],
)

cc_test(
    name = "TtlEvictionPolicyTest",
    srcs = [
        "ttl_eviction_policy_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/config",
        "//src/master/optimizer/eviction_policy",
        "//src/master/manager:cache_location_view",
        "//src/master/data_storage:common_define",
    ],
)

cc_test(
    name = "RadixTreeIndexTest",
    srcs = [
        "radix_tree_index_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/config",
        "//src/master/optimizer/eviction_policy",
        "//src/master/optimizer/index",
        "//src/master/meta:cache_location",
        "//src/master/data_storage:common_define",
    ],
)

cc_test(
    name = "OptEvictionManagerTest",
    srcs = [
        "eviction_manager_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/config",
        "//src/master/optimizer/eviction_policy",
        "//src/master/optimizer/manager",
        "//src/master/meta:cache_location",
        "//src/master/data_storage:common_define",
    ],
)

cc_test(
    name = "OptIndexerManagerTest",
    srcs = [
        "indexer_manager_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/analysis",
        "//src/master/optimizer/config",
        "//src/master/optimizer/eviction_policy",
        "//src/master/optimizer/index",
        "//src/master/optimizer/manager",
        "//src/master/meta:cache_location",
        "//src/master/data_storage:common_define",
    ],
)

cc_test(
    name = "StandardTraceLoaderTest",
    srcs = [
        "standard_trace_loader_test.cc",
    ],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/trace_loader",
    ],
)

cc_test(
    name = "OptimizerManagerTest",
    srcs = [
        "optimizer_manager_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/config",
        "//src/master/optimizer/manager",
        "//src/master/meta:cache_location",
        "//src/master/data_storage:common_define",
    ],
)

py_binary(
    name = "asan_runner",
    srcs = ["asan_runner.py"],
    visibility = ["//visibility:private"],
)

py_test(
    name = "MultiInstanceReplayPyTest",
    srcs = [
        "multi_instance_replay_py_test.py",
    ],
    main = "multi_instance_replay_py_test.py",
    deps = [
        "//src/master/optimizer/analysis/script:multi_instance_replay_lib",
    ],
)

py_test(
    name = "optimizer_manager_py_test",
    size = "small",
    main = "asan_runner.py",
    srcs = [
        "asan_runner.py",
        "optimizer_manager_py_test.py",
    ],
    deps = [
        "//src/master/optimizer/pybind:kvcm_py_optimizer_lib",
    ],
    data = ["testdata/optimizer_startup_config_load.json",
            "testdata/event_publisher.log",
            "lsan_suppressions.txt"],
    args = [
        "$(location lsan_suppressions.txt)",     # → argv[1]
        "$(location optimizer_manager_py_test.py)", # → argv[2]
        # 后续可加 --test_arg="--verbose" 等，会传给真实测试
    ],
)

cc_test(
    name = "LruCacheIndexerTest",
    srcs = [
        "lru_cache_indexer_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/index:cache_indexer",
    ],
)

cc_test(
    name = "LiteHitTest",
    srcs = [
        "lite_hit_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/liteHit:dynamic_fenwick_tree",
        "//src/master/optimizer/liteHit:hit_curve",
        "//src/master/optimizer/liteHit:lite_hit",
        "//src/master/optimizer/liteHit:request_preprocess",
    ],
)

cc_test(
    name = "LiteHitTtlTest",
    srcs = [
        "lite_hit_ttl_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/liteHit:hit_curve",
        "//src/master/optimizer/liteHit:lite_hit",
    ],
)

cc_test(
    name = "LiteHitOfflineRunnerTest",
    srcs = [
        "lite_hit_offline_runner_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/config:optimizer_lite_hit_config",
        "//src/master/optimizer/config:optimizer_registry_manager",
        "//src/master/optimizer/liteHit:facts_csv",
        "//src/master/optimizer/liteHit:facts_query",
        "//src/master/optimizer/manager:lite_hit_offline_runner",
        "//src/master/optimizer/manager:online_optimizer_manager",
    ],
)

cc_test(
    name = "TtlCacheIndexerWrapperTest",
    srcs = [
        "ttl_cache_indexer_wrapper_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/index:cache_indexer",
        "//src/master/optimizer/index:cache_indexer_factory",
        "//src/master/optimizer/index:ttl_cache_indexer_wrapper",
    ],
)

cc_test(
    name = "OnlineOptimizerManagerTest",
    srcs = [
        "online_optimizer_manager_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/manager:online_optimizer_manager",
        "//src/master/optimizer/config",
        "//src/master/optimizer/config:optimizer_registry_manager",
    ],
)

cc_test(
    name = "OptimizerConfigTest",
    srcs = [
        "optimizer_config_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/config",
    ],
)

cc_test(
    name = "OptimizerServiceImplTest",
    srcs = [
        "optimizer_service_impl_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/event:event_publisher",
        "//src/master/event/spec_events",
        "//src/master/optimizer/manager:online_optimizer_manager",
        "//src/master/optimizer:optimizer_service_impl",
        "//src/master/optimizer/config",
        "//src/master/optimizer/config:optimizer_registry_manager",
        "//src/master/protocol/protobuf:service_cc_proto",
    ],
)


cc_test(
    name = "MrcWindowTest",
    srcs = ["mrc_window_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/liteHit:hit_curve",
        "//src/master/optimizer/metrics:mrc_window",
    ],
)

cc_test(
    name = "ReuseIntervalTest",
    srcs = ["reuse_interval_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer/metrics:reuse_interval",
    ],
)

cc_test(
    name = "OnlineOptimizerServerConfigTest",
    srcs = [
        "online_optimizer_server_config_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:env_util",
        "//src/master/common:unittest",
        "//src/master/optimizer:online_optimizer_server_config",
    ],
)

cc_test(
    name = "KvcmEventSubscriberTest",
    srcs = [
        "kvcm_event_subscriber_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:service_discovery",
        "//src/master/common:static_service_discovery",
        "//src/master/common:unittest",
        "//src/master/metrics:metrics_registry",
        "//src/master/optimizer:kvcm_event_subscriber",
        "//src/master/optimizer:online_optimizer_server_config",
        "//src/master/optimizer/metrics:optimizer_metrics_reporter",
        "//src/master/optimizer:optimizer_service_impl",
        "//src/master/optimizer/config:online_optimizer_config",
        "//src/master/optimizer/config:optimizer_registry_manager",
        "//src/master/optimizer/manager:online_optimizer_manager",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "@grpc//:grpc++",
    ],
)

cc_test(
    name = "OnlineOptimizerServerEventSubscriptionTest",
    srcs = [
        "online_optimizer_server_event_subscription_test.cc",
    ],
    copts = [
        "-fno-access-control",
        "-std=c++20",
        "-fcoroutines",
    ],
    deps = [
        "//src/master/common:unittest",
        "//src/master/event:event_publisher",
        "//src/master/optimizer:kvcm_event_subscriber",
        "//src/master/optimizer:online_optimizer_server",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "@grpc//:grpc++",
        "@yalantinglibs//:ylt",
    ],
)
