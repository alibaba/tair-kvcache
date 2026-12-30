package(default_visibility = ["//src/master:layer_event_visibility"])

cc_library(
    name = "event_sink",
    hdrs = [
        "event_sink.h",
    ],
)

cc_library(
    name = "subscription_event_sink",
    srcs = [
        "subscription_event_sink.cc",
    ],
    hdrs = [
        "subscription_event_sink.h",
    ],
    deps = [
        ":event_sink",
        "//src/master/common:logger",
        "//src/master/event:event_publishers_config",
        "//src/master/protocol/protobuf:service_cc_proto",
    ],
)
