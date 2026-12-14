package(default_visibility = ["//visibility:public"])

cc_library(
    name = "routing",
    srcs = ["routing_table.cc"],
    hdrs = ["routing_table.h"],
    deps = ["//src/master/common:logger", "//src/master/common/hash", "@rapidjson"],
)

cc_test(
    name = "RoutingTableTest",
    srcs = ["routing_table_test.cc"],
    deps = [
        ":routing",
        "//src/master/common:unittest",
    ],
)
