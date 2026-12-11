package(default_visibility = ["//visibility:private"])

cc_test(
    name = "BinaryEventWriterTest",
    srcs = [
        "binary_event_writer_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/event:binary_event_writer",
        "//src/master/event/spec_events",
        "@com_google_protobuf//:protobuf",
        "@zstd_lib//:zstd",
    ],
)

cc_test(
    name = "BaseEventTest",
    srcs = [
        "base_event_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/event:event_publisher",
    ],
)

cc_test(
    name = "EventPublisherTest",
    srcs = [
        "event_publisher_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/event:event_publisher",
    ],
)

cc_test(
    name = "LogEventPublisherTest",
    srcs = [
        "log_event_publisher_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/event:event_publisher",
    ],
)

cc_test(
    name = "EventManagerTest",
    srcs = [
        "event_manager_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/event:event_publisher",
    ],
)

cc_test(
    name = "MigrationEventTest",
    srcs = [
        "migration_event_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/event/spec_events:spec_events",
    ],
)

cc_test(
    name = "OptimizerQueryHitEventTest",
    srcs = [
        "optimizer_query_hit_event_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/event/spec_events:spec_events",
    ],
)

cc_test(
    name = "EventPublishersConfigTest",
    srcs = [
        "event_publishers_config_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/event:event_publishers_config",
    ],
)

cc_test(
    name = "SubscriptionEventSinkTest",
    srcs = [
        "subscription_event_sink_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/event:event_publishers_config",
        "//src/master/event/optimizer_stream:subscription_event_sink",
        "//src/master/protocol/protobuf:service_cc_proto",
    ],
)

cc_test(
    name = "OptimizerEventPublisherTest",
    srcs = [
        "optimizer_event_publisher_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/event:event_publishers_config",
        "//src/master/event:optimizer_event_publisher",
        "//src/master/event/spec_events",
        "//src/master/protocol/protobuf:service_cc_proto",
    ],
)
