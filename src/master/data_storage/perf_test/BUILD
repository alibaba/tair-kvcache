cc_test(
    name = "MooncakeBackendTest",
    srcs = [
        "mooncake_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    tags = ["manual"],
    target_compatible_with = select({
        "//src/master/data_storage:enable_mooncake": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//src/master/common:unittest",
        "//src/master/data_storage",
    ],
)
