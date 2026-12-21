package(default_visibility = ["//visibility:private"])

cc_test(
    name = "CacheReclaimerTest",
    srcs = [
        "cache_reclaimer_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/manager:cache_reclaimer",
        "//kv_cache_manager/manager:migration_manager",
        "//kv_cache_manager/meta:meta_local_backend",
        "//kv_cache_manager/meta:meta_storage_backend_manager",
        "@cpp_stub",
    ],
)

cc_test(
    name = "CacheGarbageCollectorTest",
    srcs = [
        "cache_garbage_collector_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/manager:cache_garbage_collector",
        "//kv_cache_manager/manager:migration_manager",
        "@cpp_stub",
    ],
)

cc_test(
    name = "EventReportCleanupUtilTest",
    srcs = ["event_report_cleanup_util_test.cc"],
    linkstatic = True,
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/data_storage",
        "//kv_cache_manager/manager:cache_garbage_collector",
        "//kv_cache_manager/meta:cache_location",
    ],
)

cc_test(
    name = "DataStorageSelectorTest",
    srcs = [
        "data_storage_selector_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/manager:data_storage_selector",
        "@cpp_stub",
    ],
)

cc_test(
    name = "SchedulePlanExecutorTest",
    srcs = [
        "schedule_plan_executor_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/data_storage",
        "//kv_cache_manager/data_storage:common_define",
        "//kv_cache_manager/manager:schedule_plan_executor",
        "@cpp_stub",
    ],
)

cc_test(
    name = "MigrationManagerTest",
    srcs = [
        "migration_manager_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/event:event_publisher",
        "//kv_cache_manager/manager:migration_manager",
        "@cpp_stub",
    ],
)

cc_test(
    name = "ReplicationTriggerTest",
    srcs = [
        "replication_trigger_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/event:event_publisher",
        "//kv_cache_manager/manager:migration_manager",
        "//kv_cache_manager/manager:replication_trigger",
        "@cpp_stub",
    ],
)

cc_test(
    name = "MetaSearcherTest",
    srcs = [
        "meta_searcher_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/config:instance_info",
        "//kv_cache_manager/manager:meta_searcher",
        "//kv_cache_manager/meta",
        "//kv_cache_manager/meta:cache_location",
        "//kv_cache_manager/meta:meta_local_backend",
    ],
)

cc_test(
    name = "GetHostCacheStateBenchmark",
    srcs = ["get_host_cache_state_benchmark.cc"],
    copts = ["-fno-access-control"],
    tags = ["manual"],
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/config",
        "//kv_cache_manager/manager:meta_searcher",
        "//kv_cache_manager/meta",
    ],
)

cc_test(
    name = "MetaSearcherManagerTest",
    srcs = [
        "meta_searcher_manager_test.cc",
    ],
    copts = [
        "-fno-access-control",
    ],
    data = [],
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/manager:meta_searcher",
    ],
)

cc_test(
    name = "CacheManagerTest",
    srcs = [
        "cache_manager_test.cc",
    ],
    copts = [
        "-fno-access-control",
    ],
    data = [],
    linkstatic = True,
    shard_count = 10,
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/manager:cache_manager",
        "//kv_cache_manager/metrics:metrics_reporter",
        "//kv_cache_manager/metrics:prometheus_exporter",
        "//kv_cache_manager/service:meta_service_metrics_base",
        "@cpp_stub",
    ],
)

cc_test(
    name = "StartupConfigLoaderTest",
    srcs = [
        "startup_config_loader_test.cc",
    ],
    copts = [
        "-fno-access-control",
    ],
    data = [
        "testdata/test_startup_config_load.json",
    ],
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/manager:cache_manager",
    ],
)

cc_test(
    name = "MetaSearcherRedisTest",
    srcs = [
        "meta_searcher_redis_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    tags = [
        "manual",
        "redis",
    ],
    deps = [
        "//kv_cache_manager/common/test:redis_test_environment",
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/manager:meta_searcher",
        "//kv_cache_manager/meta",
        "//kv_cache_manager/meta:cache_location",
    ],
)

cc_test(
    name = "WriteLocationManagerTest",
    srcs = [
        "write_location_manager_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    shard_count = 3,
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/manager:write_location_manager",
    ],
)

cc_test(
    name = "SelectLocationPolicyTest",
    srcs = [
        "selection_location_policy_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//kv_cache_manager/common:string_util",
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/data_storage:common_define",
        "//kv_cache_manager/manager:select_location_policy",
    ],
)

cc_test(
    name = "FilterWriteCacheTest",
    srcs = [
        "filter_write_cache_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//kv_cache_manager/common:string_util",
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/data_storage:common_define",
        "//kv_cache_manager/manager:select_location_policy",
    ],
)

cc_test(
    name = "ReclaimerTaskSupervisorTest",
    srcs = [
        "reclaimer_task_supervisor_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/manager:reclaimer_task_supervisor",
        "@cpp_stub",
    ],
)

cc_test(
    name = "WriteLocationManagerPerf",
    srcs = [
        "write_location_manager_perf.cc",
    ],
    copts = ["-fno-access-control"],
    tags = ["manual"],
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/manager:write_location_manager",
    ],
)

cc_test(
    name = "CacheManagerMetricsRecorderTest",
    srcs = [
        "cache_manager_metrics_recorder_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/manager:cache_manager_metrics_recorder",
        "//kv_cache_manager/metrics:metrics_lifecycle",
    ],
)

cc_test(
    name = "sub_block_test",
    srcs = ["sub_block_test.cc"],
    copts = ["-fno-access-control"],
    linkstatic = True,
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/config",
        "//kv_cache_manager/data_storage",
        "//kv_cache_manager/data_storage:common_define",
        "//kv_cache_manager/manager:cache_manager",
        "//kv_cache_manager/manager:cache_reclaimer",
        "//kv_cache_manager/manager:hash_util",
        "//kv_cache_manager/manager:startup_config_loader",
        "//kv_cache_manager/manager:sub_block_util",
        "//kv_cache_manager/meta",
        "//kv_cache_manager/meta:meta_local_backend",
        "//kv_cache_manager/meta:meta_storage_backend_manager",
        "//kv_cache_manager/metrics:metrics_registry",
        "//kv_cache_manager/metrics:revisit_interval_histogram",
    ],
)
