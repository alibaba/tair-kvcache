package(default_visibility = ["//visibility:private"])

cc_test(
    name = "GrpcStubTest",
    srcs = [
        "grpc_stub_test.cc",
    ],
    copts = ["-fno-access-control"],
    shard_count = 10,
    deps = [
        "//kv_cache_manager/client/src/internal/stub:grpc_stub",
        "//src/master/common:logger",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:coordination_backend",
        "//src/master/config:leader_elector_base",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:metrics_reporter_factory",
        "//src/master/service/grpc_service",
        "//src/master/service:service_request_executor",
    ],
)
