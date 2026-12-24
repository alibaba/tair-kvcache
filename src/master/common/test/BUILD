package(default_visibility = ["//visibility:private"])

cc_test(
    name = "lite_thread_pool_test",
    srcs = ["lite_thread_pool_test.cc"],
    deps = [
        "//src/master/common:lite_thread_pool",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "bounded_parallel_test",
    srcs = ["bounded_parallel_test.cc"],
    deps = [
        "//src/master/common:bounded_parallel",
        "//src/master/common:unittest",
        "@cpp_stub",
    ],
)

cc_test(
    name = "redis_connection_concurrency_test",
    srcs = ["redis_connection_concurrency_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:env_util",
        "//src/master/common:redis_client",
        "//src/master/common:unittest",
        "@havenask//aios/autil:thread",
    ],
)

cc_test(
    name = "scoped_jemalloc_arena_rotation_test",
    srcs = ["scoped_jemalloc_arena_rotation_test.cc"],
    deps = [
        "//src/master/common:scoped_jemalloc_arena_rotation",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "scoped_jemalloc_arena_rotation_static_provider_test",
    srcs = ["scoped_jemalloc_arena_rotation_static_provider_test.cc"],
    linkopts = ["-rdynamic"],
    deps = [
        "//src/master/common:scoped_jemalloc_arena_rotation",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "DistributionProfileTest",
    srcs = [
        "distribution_profile_test.cc",
    ],
    deps = [
        "//src/master/common:distribution_profile",
        "//src/master/common:env_util",
        "//src/master/common:unittest",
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
        "//src/master/common:env_util",
        "//src/master/common:unittest",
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
        "//src/master/common:logger",
        "//src/master/common:unittest",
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
        "//src/master/common:crash_handler",
        "//src/master/common:distribution_profile",
        "//src/master/common:unittest",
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
        "//src/master/common:jsonizable",
        "//src/master/common:unittest",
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
        "//src/master/common:lru_cache",
        "//src/master/common:unittest",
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
        "//src/master/common:request_context",
        "//src/master/common:unittest",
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
        "//src/master/common:loop_thread",
        "//src/master/common:unittest",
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
        "//src/master/common:standard_uri",
        "//src/master/common:unittest",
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
    visibility = ["//src/master/meta/test:__pkg__"],
    deps = [
        "//src/master/common:redis_client",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "redis_test_environment",
    testonly = True,
    hdrs = ["redis_test_environment.h"],
    visibility = [
        "//src/master/config/test:__pkg__",
        "//src/master/manager/test:__pkg__",
        "//src/master/meta/test:__pkg__",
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
        "//src/master/common:unittest",
    ],
)

cc_test(
    name = "redis_client_ext_test",
    srcs = [
        "redis_client_ext_test.cc",
    ],
    deps = [
        ":redis_client_testlib",
        "//src/master/common:redis_client_ext",
        "//src/master/common:unittest",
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
        "//src/master/common:redis_client",
        "//src/master/common:unittest",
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
        "//src/master/common:redis_client",
        "//src/master/common:unittest",
    ],
)

cc_test(
    name = "client_pool_test",
    srcs = [
        "client_pool_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:client_pool",
        "//src/master/common:unittest",
    ],
)

cc_test(
    name = "service_discovery_factory_test",
    srcs = [
        "service_discovery_factory_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:service_discovery",
        "//src/master/common:service_discovery_factory",
        "//src/master/common:static_service_discovery",
        "//src/master/common:unittest",
    ],
)

cc_test(
    name = "service_discovery_test",
    srcs = [
        "service_discovery_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:service_discovery",
        "//src/master/common:unittest",
    ],
)

cc_test(
    name = "string_util_test",
    srcs = [
        "string_util_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:string_util",
        "//src/master/common:unittest",
    ],
)

cc_test(
    name = "LockFreeThreadPoolTest",
    srcs = ["lock_free_thread_pool_test.cc"],
    deps = [
        "//src/master/common:lock_free_thread_pool",
        "//src/master/common:unittest",
    ],
)

cc_test(
    name = "TimestampUtilTest",
    srcs = ["timestamp_util_test.cc"],
    deps = [
        "//src/master/common:timestamp_util",
        "//src/master/common:unittest",
    ],
)

cc_test(
    name = "MemoryUtilTest",
    srcs = ["memory_util_test.cc"],
    deps = [
        "//src/master/common:memory_util",
        "//src/master/common:unittest",
    ],
)
