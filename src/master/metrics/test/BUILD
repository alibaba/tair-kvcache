package(default_visibility = ["//visibility:private"])

cc_test(
    name = "MetricsCollectorTest",
    srcs = [
        "metrics_collector_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/metrics:metrics_collector",
        "//src/master/metrics:metrics_registry",
    ],
)


cc_test(
    name = "MetricsReporterFactoryTest",
    srcs = [
        "metrics_reporter_factory_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:metrics_reporter",
        "//src/master/metrics:metrics_reporter_factory",
    ],
)

cc_test(
    name = "LocalMetricsReporterTest",
    srcs = [
        "local_metrics_reporter_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        "//src/master/common:unittest",
        "//src/master/config:meta_cache_sizing",
        "//src/master/metrics:metrics_reporter",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/service/util:service_call_guard",
        "@cpp_stub",
    ],
)


cc_test(
    name = "NodeStatusMetricsTest",
    srcs = [
        "node_status_metrics_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        "//src/master/common:unittest",
        "//src/master/config:leader_elector_base",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:node_status_metrics",
        "//src/master/metrics:prometheus_exporter",
    ],
)

cc_test(
    name = "LoggingMetricsReporterTest",
    srcs = [
        "logging_metrics_reporter_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        "//src/master/common:unittest",
        "//src/master/metrics:metrics_reporter",
        "@cpp_stub",
    ],
)


cc_test(
    name = "DummyMetricsReporterTest",
    srcs = [
        "dummy_metrics_reporter_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/metrics:metrics_reporter",
    ],
)

cc_test(
    name = "PrometheusExporterTest",
    srcs = [
        "prometheus_exporter_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/metrics:metrics_collector",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:prometheus_exporter",
    ],
)

cc_test(
    name = "MetricsRegistryTest",
    srcs = [
        "metrics_registry_test.cc",
    ],
    copts = [
        "-fno-access-control",
    ],
    deps = [
        "//src/master/common:unittest",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_test(
    name = "RevisitIntervalHistogramTest",
    srcs = [
        "revisit_interval_histogram_test.cc",
    ],
    copts = [
        "-fno-access-control",
    ],
    deps = [
        "//src/master/common:unittest",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:revisit_interval_histogram",
    ],
)

cc_test(
    name = "RedisHealthMetricsTest",
    copts = ["-fno-access-control"],
    srcs = ["redis_health_metrics_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_indexer_manager",
        "//src/master/metrics:metrics_lifecycle",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/metrics:redis_health_metrics",
        "@hiredis",
    ],
)
