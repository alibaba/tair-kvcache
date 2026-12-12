package(default_visibility = ["//visibility:public"])

cc_test(
    name = "SimpleKVCacheChargeTest",
    srcs = ["simple_kv_cache_charge_test.cc"],
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/meta/simple:simple_kv_cache_backend",
    ],
)

cc_test(
    name = "MetaDeleteConfirmationTest",
    srcs = ["meta_delete_confirmation_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/meta:meta_local_backend",
        "//kv_cache_manager/meta:meta_storage_backend_manager",
    ],
)

cc_binary(
    name = "recovery_memory_probe",
    testonly = True,
    srcs = ["recovery_memory_probe.cc"],
    copts = ["-fno-access-control"],
    linkopts = ["-rdynamic"],
    deps = [
        "//kv_cache_manager/meta:meta_local_backend",
        "//kv_cache_manager/meta:meta_storage_backend_manager",
        "//kv_cache_manager/meta:utils",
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
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/meta:query_executor",
    ],
)

cc_library(
    name = "meta_indexer_testlib",
    srcs = [
        "meta_indexer_test_base.cc",
    ],
    hdrs = [
        "meta_indexer_test_base.h",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//kv_cache_manager/meta",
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
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/metrics:metrics_collector",
        "//kv_cache_manager/metrics:metrics_registry",
    ],
)

cc_test(
    name = "CacheLocationTest",
    srcs = [
        "cache_location_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/meta:cache_location",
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
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/meta",
        "//kv_cache_manager/metrics:metrics_registry",
    ],
)

cc_library(
    name = "meta_storage_backend_testlib",
    srcs = [
        "meta_storage_backend_test_base.cc",
    ],
    hdrs = [
        "meta_storage_backend_test_base.h",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//kv_cache_manager/meta:common",
        "//kv_cache_manager/meta:meta_cache_base_backend",
        "//kv_cache_manager/meta:meta_redis_backend",
        "//kv_cache_manager/meta:meta_storage_backend",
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
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/meta:meta_dummy_backend",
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
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/meta:meta_local_backend",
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
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/common/test:redis_client_testlib",
        "//kv_cache_manager/meta:meta_redis_backend",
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
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/common/test:redis_test_environment",
        "//kv_cache_manager/meta:meta_redis_backend",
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
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/common/test:redis_test_environment",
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
        "//kv_cache_manager/meta/simple:simple_kv_cache_backend",
        ":meta_storage_backend_testlib",
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/meta:cache_location",
        "//kv_cache_manager/meta:common",
        "//kv_cache_manager/meta:meta_dummy_backend",
        "//kv_cache_manager/meta:meta_local_backend",
        "//kv_cache_manager/meta:meta_redis_backend",
        "//kv_cache_manager/meta:meta_storage_backend",
        "//kv_cache_manager/meta:meta_storage_backend_manager",
        "//kv_cache_manager/meta:types",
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
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/meta:mpsc_write_queue",
    ],
)

cc_test(
    name = "meta_async_redis_backend_test",
    srcs = [
        "meta_async_redis_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        ":meta_storage_backend_testlib",
        "//kv_cache_manager/common:env_util",
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/common/test:redis_client_testlib",
        "//kv_cache_manager/meta:meta_async_redis_backend",
        "//kv_cache_manager/meta:utils",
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
        "//kv_cache_manager/common:redis_client",
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/common/test:redis_test_environment",
        "//kv_cache_manager/meta:meta_async_redis_backend",
        "//kv_cache_manager/meta:meta_indexer",
        "//kv_cache_manager/meta:meta_redis_backend",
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
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/common/test:redis_test_environment",
        "//kv_cache_manager/meta:cache_location",
        "//kv_cache_manager/meta:common",
        "//kv_cache_manager/meta:meta_indexer",
        "//kv_cache_manager/meta:meta_storage_backend",
        "//kv_cache_manager/meta:meta_storage_backend_manager",
        "//kv_cache_manager/meta:types",
    ],
)
