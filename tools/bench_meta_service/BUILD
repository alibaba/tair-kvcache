package(default_visibility = ["//visibility:public"])

cc_binary(
    name = "bench_meta_service",
    srcs = ["bench_meta_service.cpp"],
    deps = [
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/service:grpc_wrapper",
    ],
    linkopts = ["-pthread"],
)
