package(default_visibility = ["//visibility:public"])

cc_library(
    name = "location_spec_storage_api",
    hdrs = ["location_spec_storage.h"],
)

label_flag(
    name = "spec_storage_extension",
    build_setting_default = "//open_source/src/master/meta/spec_storage:spec_storage_extension",
)

cc_library(
    name = "location_spec_storage",
    srcs = [
        "location_spec_storage.cc",
        "event_report_spec_storage.cc",
        "event_report_spec_storage.h",
    ],
    deps = [
        ":location_spec_storage_api",
        ":spec_storage_extension",
        "//src/master/common:standard_uri",
    ],
)
