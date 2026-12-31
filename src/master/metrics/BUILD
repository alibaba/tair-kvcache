package(default_visibility = ["//bazel:layer_metrics_visibility"])

label_flag(
    name = "reporter_extension",
    build_setting_default = "//open_source/src/master/metrics:reporter",
    # Default target depends on metrics_reporter (transitively manager); restrict to service layer.
    visibility = [
        "//bazel:layer_service_visibility",
        "//src/master/metrics/test:__pkg__",
    ],
)

cc_library(
    name = "metrics_registry",
    srcs = [
        "metrics_registry.cc",
    ],
    hdrs = [
        "metrics_registry.h",
    ],
    # In-process gRPC stub test constructs a local MetricsRegistry.
    visibility = [
        "//kv_cache_manager/client/src/internal/stub/test:__pkg__",
        "//bazel:layer_metrics_visibility",
    ],
)

cc_library(
    name = "metrics_lifecycle",
    hdrs = [
        "metrics_lifecycle.h",
    ],
)

cc_library(
    name = "metrics_collector",
    srcs = [
        "metrics_collector.cc",
    ],
    hdrs = [
        "metrics_collector.h",
    ],
    # Documented reverse edge: common:request_context records per-request metrics.
    visibility = [
        "//bazel:layer_metrics_visibility",
        "//src/master/common:__pkg__",
    ],
    deps = [
        ":metrics_registry",
        "//src/master/common:logger",
        "//src/master/common:timestamp_util",
    ],
)


cc_library(
    name = "metrics_reporter",
    srcs = [
        "local_metrics_reporter.cc",
        "logging_metrics_reporter.cc",
    ],
    hdrs = [
        "dummy_metrics_reporter.h",
        "metrics_extension.h",
        "local_metrics_reporter.h",
        "logging_metrics_reporter.h",
        "metrics_reporter.h",
    ],
    # Depends on manager:cache_manager; keep visible only to service layer and tests.
    visibility = [
        "//bazel:layer_service_visibility",
        "//src/master/manager/test:__pkg__",
        "//src/master/metrics/test:__pkg__",
    ],
    deps = [
        ":metrics_lifecycle",
        ":metrics_registry",
        ":metrics_collector",
        ":node_status_metrics",
        "//src/master/common:utils",
        "//src/master/common:logger",
        "//src/master/manager:cache_manager",
    ],
)


cc_library(
    name = "node_status_metrics",
    srcs = [
        "node_status_metrics.cc",
    ],
    hdrs = [
        "node_status_metrics.h",
    ],
    # Depends on config:leader_elector_base; keep visible only to service layer and tests.
    visibility = [
        "//bazel:layer_service_visibility",
        "//src/master/metrics/test:__pkg__",
    ],
    deps = [
        ":metrics_registry",
        "//src/master/config:leader_elector_base",
    ],
)

cc_library(
    name = "prometheus_exporter",
    srcs = [
        "prometheus_exporter.cc",
    ],
    hdrs = [
        "prometheus_exporter.h",
    ],
    deps = [
        ":metrics_registry",
    ],
)

cc_library(
    name = "revisit_interval_histogram",
    srcs = [
        "revisit_interval_histogram.cc",
    ],
    hdrs = [
        "revisit_interval_histogram.h",
    ],
    deps = [
        ":metrics_registry",
    ],
)

cc_library(
    name = "metrics_reporter_factory",
    srcs = [
        "metrics_reporter_factory.cc",
    ],
    hdrs = [
        "metrics_reporter_factory.h",
    ],
    # Transitively depends on manager via metrics_reporter; restrict to service layer + tests.
    visibility = [
        "//bazel:layer_service_visibility",
        "//kv_cache_manager/client/src/internal/stub/test:__pkg__",
        "//src/master/metrics/test:__pkg__",
    ],
    deps = [
        ":metrics_registry",
        ":metrics_reporter",
        ":reporter_extension",
        "//src/master/common:logger",
    ],
)

cc_library(
    name = "redis_health_metrics",
    srcs = ["redis_health_metrics.cc"],
    hdrs = ["redis_health_metrics.h"],
    # Depends on meta:meta_indexer_manager and config; keep visible only to service layer and tests.
    visibility = [
        "//bazel:layer_service_visibility",
        "//src/master/metrics/test:__pkg__",
    ],
    deps = [
        ":metrics_lifecycle",
        ":metrics_registry",
        "//src/master/common:standard_uri",
        "//src/master/config",
        "//src/master/meta:meta_indexer_manager",
        "@hiredis",
    ],
)
