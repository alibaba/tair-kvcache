package(default_visibility = [
    "//bazel:layer_service_visibility",
    "//src/master/service/replication:__subpackages__",
])

cc_library(
    name = "metadata_replication",
    srcs = [
        "metadata_bootstrap.cc",
        "metadata_replication.cc",
        "metadata_replication_grpc.cc",
    ],
    hdrs = [
        "metadata_bootstrap.h",
        "metadata_replication.h",
        "metadata_replication_codec.h",
        "metadata_replication_grpc.h",
        "metadata_volume.h",
    ],
    deps = [
        "//src/master/common",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/meta:metadata_replication",
        "//src/master/meta:metadata_store_runtime",
        "//src/master/meta:query_executor",
        "//src/master/meta:utils",
        "//src/master/protocol/protobuf:metadata_replication_grpc",
        "//src/master/service:grpc_wrapper",
    ],
)
