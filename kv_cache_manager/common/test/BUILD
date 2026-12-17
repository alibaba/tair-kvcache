package(default_visibility = ["//visibility:private"])

cc_test(
    name = "bounded_parallel_test",
    srcs = ["bounded_parallel_test.cc"],
    deps = [
        "//kv_cache_manager/common:bounded_parallel",
        "//kv_cache_manager/common:unittest",
        "@cpp_stub",
    ],
)

cc_test(
    name = "redis_connection_concurrency_test",
    srcs = ["redis_connection_concurrency_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//kv_cache_manager/common:env_util",
        "//kv_cache_manager/common:redis_client",
        "//kv_cache_manager/common:unittest",
        "@havenask//aios/autil:thread",
    ],
)

cc_test(
    name = "scoped_jemalloc_arena_rotation_test",
    srcs = ["scoped_jemalloc_arena_rotation_test.cc"],
    deps = [
        "//kv_cache_manager/common:scoped_jemalloc_arena_rotation",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "scoped_jemalloc_arena_rotation_static_provider_test",
    srcs = ["scoped_jemalloc_arena_rotation_static_provider_test.cc"],
    linkopts = ["-rdynamic"],
    deps = [
        "//kv_cache_manager/common:scoped_jemalloc_arena_rotation",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "EnvUtilTest",
    srcs = [
        "env_util_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//kv_cache_manager/common:env_util",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "LoggerTest",
    srcs = [
        "logger_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//kv_cache_manager/common:logger",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "CrashHandlerTest",
    srcs = [
        "crash_handler_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkopts = [
        "-rdynamic",
    ],
    deps = [
        "//kv_cache_manager/common:crash_handler",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "JsonizableTest",
    srcs = [
        "jsonizable_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//kv_cache_manager/common:jsonizable",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "LruCacheTest",
    srcs = [
        "lru_cache_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//kv_cache_manager/common:lru_cache",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "RequestContextTest",
    srcs = [
        "request_context_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//kv_cache_manager/common:request_context",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "LoopThreadTest",
    srcs = [
        "loop_thread_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//kv_cache_manager/common:loop_thread",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "StandardUriTest",
    srcs = [
        "standard_uri_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//kv_cache_manager/common:standard_uri",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_library(
    name = "redis_client_testlib",
    srcs = [
        "redis_test_base.cc",
    ],
    hdrs = [
        "mock_redis_client.h",
        "redis_test_base.h",
    ],
    copts = ["-fno-access-control"],
    visibility = ["//kv_cache_manager/meta/test:__pkg__"],
    deps = [
        "//kv_cache_manager/common:redis_client",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "redis_test_environment",
    testonly = True,
    hdrs = ["redis_test_environment.h"],
    visibility = [
        "//kv_cache_manager/config/test:__pkg__",
        "//kv_cache_manager/manager/test:__pkg__",
        "//kv_cache_manager/meta/test:__pkg__",
    ],
)

cc_test(
    name = "redis_client_test",
    srcs = [
        "redis_client_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        ":redis_client_testlib",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "redis_client_ext_test",
    srcs = [
        "redis_client_ext_test.cc",
    ],
    deps = [
        ":redis_client_testlib",
        "//kv_cache_manager/common:redis_client_ext",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "redis_client_randomkey_batch_num_test",
    srcs = [
        "redis_client_randomkey_batch_num_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        ":redis_client_testlib",
        "//kv_cache_manager/common:redis_client",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "redis_client_real_service_test",
    srcs = [
        "redis_client_real_service_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    tags = [
        "manual",
        "redis",
    ],
    deps = [
        ":redis_test_environment",
        "//kv_cache_manager/common:redis_client",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "client_pool_test",
    srcs = [
        "client_pool_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//kv_cache_manager/common:client_pool",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "service_discovery_factory_test",
    srcs = [
        "service_discovery_factory_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//kv_cache_manager/common:service_discovery",
        "//kv_cache_manager/common:service_discovery_factory",
        "//kv_cache_manager/common:static_service_discovery",
        "//kv_cache_manager/common:unittest",
        "//stub_source/kv_cache_manager/common:spectrum_service_discovery",
    ],
)

cc_test(
    name = "service_discovery_test",
    srcs = [
        "service_discovery_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//kv_cache_manager/common:service_discovery",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "string_util_test",
    srcs = [
        "string_util_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//kv_cache_manager/common:string_util",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "LockFreeThreadPoolTest",
    srcs = ["lock_free_thread_pool_test.cc"],
    deps = [
        "//kv_cache_manager/common:lock_free_thread_pool",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "TimestampUtilTest",
    srcs = ["timestamp_util_test.cc"],
    deps = [
        "//kv_cache_manager/common:timestamp_util",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "MemoryUtilTest",
    srcs = ["memory_util_test.cc"],
    deps = [
        "//kv_cache_manager/common:memory_util",
        "//kv_cache_manager/common:unittest",
    ],
)
