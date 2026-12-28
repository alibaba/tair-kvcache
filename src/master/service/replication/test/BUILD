package(default_visibility = ["//visibility:private"])

cc_test(
    name = "MetadataReplicationGRpcTest",
    srcs = ["metadata_replication_grpc_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/meta:cache_location",
        "//src/master/meta:common",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/meta:meta_storage_backend_manager",
        "//src/master/meta:metadata_replica_store",
        "//src/master/meta:metadata_replication",
        "//src/master/meta:utils",
        "//src/master/protocol/protobuf:metadata_replication_grpc",
        "//src/master/service:grpc_wrapper",
        "//src/master/service/replication:metadata_replication",
        "@rocksdb",
    ],
)

cc_test(
    name = "MetadataBootstrapTest",
    srcs = ["metadata_bootstrap_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/meta:common",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/meta:metadata_replica_store",
        "//src/master/meta:metadata_replication",
        "//src/master/meta:utils",
        "//src/master/protocol/protobuf:metadata_replication_grpc",
        "//src/master/service:grpc_wrapper",
        "//src/master/service/replication:metadata_replication",
    ],
)
