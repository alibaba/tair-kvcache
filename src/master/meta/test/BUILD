package(default_visibility = ["//visibility:private"])

cc_binary(
    name = "metadata_replication_benchmark",
    testonly = True,
    srcs = ["metadata_replication_benchmark.cc"],
    tags = ["manual"],
    deps = [
        "//src/master/meta:metadata_replication",
        "//src/master/meta:utils",
    ],
)

cc_test(
    name = "metadata_hot_replication_test",
    srcs = ["metadata_hot_replication_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:request_context",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_indexer_manager",
        "//src/master/meta:metadata_encoding_pipeline",
        "//src/master/meta:metadata_replica_store",
        "//src/master/meta:utils",
    ],
)

cc_test(
    name = "metadata_hot_adoption_test",
    srcs = ["metadata_hot_adoption_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:request_context",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_indexer_manager",
        "//src/master/meta:meta_local_backend",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/meta:metadata_replica_store",
        "//src/master/meta:metadata_store_runtime",
        "//src/master/meta:utils",
    ],
)

cc_test(
    name = "metadata_replication_source_test",
    srcs = ["metadata_replication_source_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:request_context",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_indexer_manager",
        "//src/master/meta:metadata_encoding_pipeline",
        "//src/master/meta:metadata_replication",
        "//src/master/meta:utils",
        "@rocksdb",
    ],
)

cc_test(
    name = "metadata_replication_test",
    srcs = ["metadata_replication_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/meta:metadata_replication",
        "//src/master/meta:utils",
    ],
)

cc_test(
    name = "meta_storage_backend_replication_test",
    srcs = [
        "meta_storage_backend_replication_test.cc",
        "metadata_encoding_test_util.h",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/meta:cache_location",
        "//src/master/meta:common",
        "//src/master/meta:meta_local_backend",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/meta:meta_storage_backend_manager",
        "//src/master/meta:metadata_encoding_pipeline",
        "//src/master/meta:metadata_replication",
        "//src/master/meta:utils",
        "@rocksdb",
    ],
)

cc_test(
    name = "metadata_replica_store_test",
    srcs = ["metadata_replica_store_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/meta:metadata_replica_store",
        "//src/master/meta:utils",
        "@rocksdb",
    ],
)

cc_test(
    name = "MetaDeleteConfirmationTest",
    srcs = ["meta_delete_confirmation_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/meta:meta_local_backend",
        "//src/master/meta:meta_storage_backend_manager",
    ],
)

cc_binary(
    name = "recovery_memory_probe",
    testonly = True,
    srcs = ["recovery_memory_probe.cc"],
    copts = ["-fno-access-control"],
    linkopts = ["-rdynamic"],
    deps = [
        "//src/master/common:env_util",
        "//src/master/meta:meta_local_backend",
        "//src/master/meta:meta_storage_backend_manager",
        "//src/master/meta:utils",
    ],
)

py_test(
    name = "recovery_memory_test",
    size = "large",
    srcs = ["recovery_memory_test.py"],
    data = [":recovery_memory_probe"],
    tags = [
        "jemalloc",
        "manual",
    ],
)

cc_test(
    name = "query_executor_test",
    srcs = ["query_executor_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/meta:query_executor",
    ],
)

cc_library(
    name = "meta_indexer_testlib",
    testonly = True,
    srcs = [
        "meta_indexer_test_base.cc",
    ],
    hdrs = [
        "meta_indexer_test_base.h",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/meta",
        "@com_google_googletest//:gtest",
    ],
)

cc_test(
    name = "meta_indexer_test",
    srcs = [
        "meta_indexer_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        ":meta_indexer_testlib",
        "//src/master/common:env_util",
        "//src/master/common:unittest",
        "//src/master/meta:meta_async_redis_backend",
        "//src/master/meta:meta_redis_backend",
        "//src/master/metrics:metrics_collector",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_test(
    name = "CacheLocationTest",
    srcs = [
        "cache_location_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/meta:cache_location",
    ],
)

cc_test(
    name = "meta_indexer_manager_test",
    srcs = [
        "meta_indexer_manager_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/meta",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_library(
    name = "meta_storage_backend_testlib",
    testonly = True,
    srcs = [
        "meta_storage_backend_test_base.cc",
    ],
    hdrs = [
        "meta_storage_backend_test_base.h",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/meta:common",
        "//src/master/meta:meta_cache_base_backend",
        "//src/master/meta:meta_redis_backend",
        "//src/master/meta:meta_storage_backend",
        "@com_google_googletest//:gtest",
    ],
)

cc_test(
    name = "meta_dummy_backend_test",
    srcs = [
        "meta_dummy_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        ":meta_storage_backend_testlib",
        "//src/master/common:unittest",
        "//src/master/meta:meta_dummy_backend",
    ],
)

cc_test(
    name = "meta_local_backend_test",
    srcs = [
        "meta_local_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        ":meta_storage_backend_testlib",
        "//src/master/common:standard_uri",
        "//src/master/common:unittest",
        "//src/master/config:meta_cache_sizing",
        "//src/master/meta:meta_local_backend",
    ],
)

cc_test(
    name = "meta_redis_backend_test",
    srcs = [
        "meta_redis_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        ":meta_storage_backend_testlib",
        "//src/master/common:unittest",
        "//src/master/common/test:redis_client_testlib",
        "//src/master/meta:meta_redis_backend",
    ],
)

cc_test(
    name = "meta_redis_backend_real_service_test",
    srcs = [
        "meta_redis_backend_real_service_test.cc",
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
        "//src/master/meta:meta_redis_backend",
    ],
)

cc_test(
    name = "meta_indexer_redis_test",
    srcs = [
        "meta_indexer_redis_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    tags = [
        "manual",
        "redis",
    ],
    deps = [
        ":meta_indexer_testlib",
        "//src/master/common:unittest",
        "//src/master/common/test:redis_test_environment",
    ],
)

cc_test(
    name = "meta_storage_backend_manager_test",
    srcs = [
        "meta_storage_backend_manager_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common/cache",
        ":meta_storage_backend_testlib",
        "//src/master/common:env_util",
        "//src/master/common:standard_uri",
        "//src/master/common:unittest",
        "//src/master/config:meta_cache_sizing",
        "//src/master/meta:cache_location",
        "//src/master/meta:common",
        "//src/master/meta:meta_dummy_backend",
        "//src/master/meta:meta_local_backend",
        "//src/master/meta:meta_redis_backend",
        "//src/master/meta:meta_storage_backend",
        "//src/master/meta:meta_storage_backend_manager",
        "//src/master/meta:types",
    ],
)

cc_test(
    name = "mpsc_write_queue_test",
    srcs = [
        "mpsc_write_queue_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/meta:mpsc_write_queue",
    ],
)

cc_test(
    name = "meta_async_redis_backend_test",
    srcs = [
        "meta_async_redis_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        ":meta_storage_backend_testlib",
        "//src/master/common:env_util",
        "//src/master/common:unittest",
        "//src/master/common/test:redis_client_testlib",
        "//src/master/meta:meta_async_redis_backend",
        "//src/master/meta:utils",
        "@cpp_stub",
    ],
)

cc_test(
    name = "gc_recover_real_redis_test",
    srcs = ["gc_recover_real_redis_test.cc"],
    copts = ["-fno-access-control"],
    tags = [
        "manual",
        "redis",
    ],
    deps = [
        "//src/master/common:env_util",
        "//src/master/common:redis_client",
        "//src/master/common:unittest",
        "//src/master/common/test:redis_test_environment",
        "//src/master/meta:meta_async_redis_backend",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_redis_backend",
    ],
)

cc_test(
    name = "meta_storage_backend_manager_real_redis_test",
    srcs = [
        "meta_storage_backend_manager_real_redis_test.cc",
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
        "//src/master/meta:cache_location",
        "//src/master/meta:common",
        "//src/master/meta:meta_storage_backend",
        "//src/master/meta:meta_storage_backend_manager",
        "//src/master/meta:types",
    ],
)

cc_test(
    name = "meta_rocks_codec_test",
    srcs = ["meta_rocks_codec_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/meta:cache_location",
        "//src/master/meta:meta_rocks_codec",
        "@rocksdb",
    ],
)

cc_test(
    name = "meta_rocks_backend_test",
    srcs = ["meta_rocks_backend_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/meta:cache_location",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/meta:utils",
        "@rocksdb",
    ],
)

cc_test(
    name = "meta_rocks_process_lifecycle_test",
    srcs = ["meta_rocks_process_lifecycle_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/meta:meta_rocks_backend",
    ],
)

cc_test(
    name = "meta_indexer_rocks_recovery_test",
    srcs = ["meta_indexer_rocks_recovery_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:env_util",
        "//src/master/common:request_context",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:meta_cache_sizing",
        "//src/master/meta:common",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_local_backend",
        "//src/master/meta:meta_rocks_backend",
    ],
)

cc_test(
    name = "metadata_encoding_pipeline_test",
    srcs = [
        "metadata_encoding_pipeline_test.cc",
        "metadata_encoding_test_util.h",
    ],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/meta:cache_location",
        "//src/master/meta:common",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/meta:metadata_encoding_pipeline",
        "//src/master/meta:metadata_replication",
        "//src/master/meta:utils",
        "@rocksdb",
    ],
)

cc_test(
    name = "metadata_recovery_test",
    srcs = ["metadata_recovery_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/meta:metadata_recovery",
        "//src/master/meta:metadata_replica_store",
        "//src/master/meta:utils",
    ],
)

cc_test(
    name = "meta_cache_sizing_test",
    srcs = ["meta_cache_sizing_test.cc"],
    linkstatic = True,
    deps = [
        "//src/master/common/cache",
        "//src/master/common:cgroup_memory",
        "//src/master/common:env_util",
        "//src/master/common:standard_uri",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:meta_cache_sizing",
        "//src/master/meta:meta_local_backend",
    ],
)
