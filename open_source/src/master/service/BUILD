package(default_visibility = ["//bazel:layer_service_visibility"])

cc_library(
    name = "process_extension",
    srcs = ["process_extension.cc"],
    deps = ["@kv_cache_manager//src/master/service:process_extension"],
)

cc_library(
    name = "worker_factory",
    srcs = ["worker_factory.cc"],
    deps = ["//src/master/service:server", "//src/master/service:worker_api"],
)
