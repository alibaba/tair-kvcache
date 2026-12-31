package(default_visibility = ["//visibility:private"])

cc_test(
    name = "CacheManagerHotReplicaTest",
    srcs = ["cache_manager_hot_replica_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:request_context",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:meta_cache_sizing",
        "//src/master/data_storage",
        "//src/master/manager:cache_manager",
        "//src/master/manager:hash_util",
        "//src/master/manager:meta_searcher",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_indexer_manager",
        "//src/master/meta:metadata_replica_store",
        "//src/master/meta:utils",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_test(
    name = "PrimaryEpochFencingTest",
    srcs = ["primary_epoch_fencing_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:request_context",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/manager:migration_manager",
        "//src/master/manager:primary_epoch_guard",
        "//src/master/manager:schedule_plan_executor",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_indexer_manager",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_test(
    name = "CacheReclaimerTest",
    srcs = [
        "cache_reclaimer_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        "//src/master/common/cache",
        "//src/master/config:meta_cache_sizing",
        "//src/master/common:unittest",
        "//src/master/config:instance_info",
        "//src/master/manager:cache_reclaimer",
        "//src/master/manager:migration_manager",
        "//src/master/meta:meta_local_backend",
        "//src/master/meta:meta_storage_backend_manager",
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
        "//src/master/common:unittest",
        "//src/master/config:instance_info",
        "//src/master/manager:cache_garbage_collector",
        "//src/master/manager:migration_manager",
        "@cpp_stub",
    ],
)

cc_test(
    name = "EventReportCleanupUtilTest",
    srcs = ["event_report_cleanup_util_test.cc"],
    linkstatic = True,
    deps = [
        "//src/master/common:unittest",
        "//src/master/data_storage",
        "//src/master/manager:cache_garbage_collector",
        "//src/master/meta:cache_location",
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
        "//src/master/common:unittest",
        "//src/master/manager:data_storage_selector",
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
        "//src/master/common:unittest",
        "//src/master/data_storage",
        "//src/master/data_storage:common_define",
        "//src/master/manager:schedule_plan_executor",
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
        "//src/master/common:env_util",
        "//src/master/common:unittest",
        "//src/master/data_storage",
        "//src/master/event:event_publisher",
        "//src/master/manager:data_storage_selector",
        "//src/master/manager:migration_manager",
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
        "//src/master/common:unittest",
        "//src/master/data_storage:location_spec_storage_api",
        "//src/master/event:event_publisher",
        "//src/master/manager:migration_manager",
        "//src/master/manager:replication_trigger",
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
    linkstatic = True,
    deps = [
        "//src/master/common:unittest",
        "//src/master/config:instance_info",
        "//src/master/manager:meta_searcher",
        "//src/master/meta",
        "//src/master/meta:cache_location",
        "//src/master/meta:meta_local_backend",
        "@cpp_stub",
    ],
)

cc_test(
    name = "GetHostCacheStateBenchmark",
    srcs = ["get_host_cache_state_benchmark.cc"],
    copts = ["-fno-access-control"],
    tags = ["manual"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/manager:meta_searcher",
        "//src/master/meta",
    ],
)

cc_test(
    name = "ReplicationDedupBenchmark",
    srcs = ["replication_dedup_benchmark.cc"],
    copts = ["-fno-access-control"],
    tags = ["manual"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/data_storage",
        "//src/master/manager:migration_manager",
        "//src/master/manager:replication_trigger",
        "//src/master/metrics:metrics_registry",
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
        "//src/master/common:unittest",
        "//src/master/manager:meta_searcher",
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
    data = ["//package/etc:default_server_confs"],
    linkstatic = True,
    shard_count = 10,
    deps = [
        "//src/master/common/cache",
        "//src/master/config:meta_cache_sizing",
        "//src/master/common:unittest",
        "//src/master/manager:cache_manager",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/metrics:metrics_reporter",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/service:meta_service_metrics_base",
        "@cpp_stub",
    ],
)

cc_test(
    name = "KvMetaManagerTest",
    srcs = ["kv_meta_manager_test.cc"],
    copts = ["-fno-access-control"],
    linkstatic = True,
    data = ["//package/etc:default_server_confs"],
    deps = [
        "//src/master/common/cache",
        "//src/master/config:meta_cache_sizing",
        "//src/master/common:unittest",
        "//src/master/config:instance_info",
        "//src/master/data_storage",
        "//src/master/manager:cache_manager",
        "//src/master/manager:cache_manager_metrics_recorder",
        "//src/master/manager:kv_meta_manager",
    ],
)

cc_test(
    name = "KvMetaManagerRedisTest",
    srcs = ["kv_meta_manager_test.cc"],
    copts = ["-fno-access-control"],
    linkstatic = True,
    local_defines = ["KVCM_REAL_REDIS_TEST"],
    data = ["//package/etc:default_server_confs"],
    tags = [
        "manual",
        "redis",
    ],
    deps = [
        "//src/master/common/cache",
        "//src/master/common/test:redis_test_environment",
        "//src/master/common:unittest",
        "//src/master/config:instance_info",
        "//src/master/config:meta_cache_sizing",
        "//src/master/data_storage",
        "//src/master/manager:cache_manager",
        "//src/master/manager:cache_manager_metrics_recorder",
        "//src/master/manager:kv_meta_manager",
        "//src/master/meta",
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
        "//src/master/common:unittest",
        "//src/master/manager:cache_manager",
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
        "//src/master/common:unittest",
        "//src/master/common/test:redis_test_environment",
        "//src/master/manager:meta_searcher",
        "//src/master/meta",
        "//src/master/meta:cache_location",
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
        "//src/master/common:unittest",
        "//src/master/manager:write_location_manager",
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
        "//src/master/common:string_util",
        "//src/master/common:unittest",
        "//src/master/data_storage:common_define",
        "//src/master/manager:select_location_policy",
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
        "//src/master/common:string_util",
        "//src/master/common:unittest",
        "//src/master/data_storage:common_define",
        "//src/master/manager:select_location_policy",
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
        "//src/master/common:unittest",
        "//src/master/manager:reclaimer_task_supervisor",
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
        "//src/master/common:unittest",
        "//src/master/manager:write_location_manager",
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
        "//src/master/common:unittest",
        "//src/master/manager:cache_manager_metrics_recorder",
        "//src/master/metrics:metrics_lifecycle",
    ],
)
