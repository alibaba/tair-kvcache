load("//bazel:tf_proto.bzl", "tf_proto_library_cc")

package(default_visibility = ["//visibility:private"])

tf_proto_library_cc(
    name = "extension_echo_service",
    srcs = ["extension_echo_service.proto"],
    cc_grpc_version = True,
)

cc_test(
    name = "ServiceExtensionTest",
    srcs = ["service_extension_test.cc"],
    copts = [
        "-std=c++20",
        "-fcoroutines",
    ],
    deps = [
        ":extension_echo_service_cc",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/service",
        "//src/master/service:process_extension",
        "//src/master/service:service_extension",
        "//src/master/service:service_request_executor",
        "//src/master/service/grpc_service:async_grpc_dispatcher",
        "//src/master/service/http_service",
        "//src/master/service/util:proto_message_json_util",
        "@com_google_googletest//:gtest",
        "@yalantinglibs//:ylt",
    ],
)

cc_test(
    name = "ServerHotRetryTest",
    srcs = ["server_hot_retry_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:loop_thread",
        "//src/master/common:request_context",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:coordination_backend",
        "//src/master/config:leader_elector_base",
        "//src/master/config:meta_cache_sizing",
        "//src/master/config:registry_backend",
        "//src/master/manager:cache_manager",
        "//src/master/manager:schedule_plan_executor",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_indexer_manager",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/meta:metadata_replica_store",
        "//src/master/metrics:metrics_registry",
        "//src/master/protocol/protobuf:metadata_replication_grpc",
        "//src/master/service",
        "//src/master/service:admin_service_impl",
        "//src/master/service:meta_service_impl",
        "//src/master/service/replication:metadata_replication",
    ],
)

cc_test(
    name = "MetadataResponseEpochTest",
    srcs = ["metadata_response_epoch_test.cc"],
    copts = ["-fno-access-control"],
    linkstatic = True,
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:leader_elector_base",
        "//src/master/data_storage:common_define",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:metrics_reporter",
        "//src/master/service:admin_service_impl",
        "//src/master/service:meta_service_impl",
        "@cpp_stub",
    ],
)

cc_test(
    name = "ServerMetadataReplicationTest",
    srcs = ["server_metadata_replication_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config:coordination_backend",
        "//src/master/config:leader_elector_base",
        "//src/master/meta:metadata_replication",
        "//src/master/service",
    ],
)

cc_test(
    name = "ProcessExtensionTest",
    srcs = ["process_extension_test.cc"],
    deps = [
        "//src/master/service",
        "//src/master/service:process_extension",
        "@com_google_googletest//:gtest",
    ],
)

cc_test(
    name = "ServerRedisHealthMetricsTest",
    srcs = ["server_redis_health_metrics_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:leader_elector_base",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_lifecycle",
        "//src/master/metrics:metrics_reporter",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/metrics:redis_health_metrics",
        "//src/master/service",
    ],
)

cc_test(
    name = "ServiceImplBaseTest",
    srcs = ["service_impl_base_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config:coordination_backend",
        "//src/master/config:leader_elector_base",
        "//src/master/service:service_impl_base",
    ],
)

cc_test(
    name = "ServerInstanceRemovalDrainTest",
    srcs = ["server_instance_removal_drain_test.cc"],
    copts = ["-fno-access-control"],
    linkstatic = True,
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/manager:cache_manager",
        "//src/master/manager:meta_searcher",
        "//src/master/meta",
        "//src/master/metrics:metrics_registry",
        "//src/master/service",
        "//src/master/service:admin_service_impl",
        "//src/master/service:meta_service_impl",
        "@cpp_stub",
    ],
)

cc_test(
    name = "GrpcServerOptionsTest",
    srcs = ["grpc_server_options_test.cc"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:metrics_reporter",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/service:grpc_wrapper",
        "//src/master/service/grpc_service:grpc_server_options",
    ],
)

cc_test(
    name = "ServiceRequestExecutorTest",
    srcs = ["service_request_executor_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/service:service_request_executor",
    ],
)

cc_test(
    name = "MetaServiceGRpcDispatchTest",
    srcs = ["meta_service_grpc_dispatch_test.cc"],
    copts = ["-fno-access-control"],
    linkstatic = True,
    deps = [
        "//src/master/common:request_context",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:coordination_backend",
        "//src/master/config:leader_elector_base",
        "//src/master/manager:cache_manager",
        "//src/master/manager:migration_manager",
        "//src/master/meta:metadata_replica_store",
        "//src/master/metrics:metrics_lifecycle",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:metrics_reporter",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/service:kv_meta_service_impl",
        "//src/master/service:meta_service_impl",
        "//src/master/service:server",
        "//src/master/service:service_request_executor",
        "//src/master/service/grpc_service",
        "//src/master/service/grpc_service:async_grpc_dispatcher",
        "//src/master/service/grpc_service:grpc_server_options",
        "//src/master/service/util:common",
        "@cpp_stub",
    ],
)

cc_test(
    name = "MetaServiceMetricsBaseTest",
    srcs = [
        "meta_service_metrics_base_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/metrics:metrics_registry",
        "//src/master/service:meta_service_metrics_base",
    ],
)

cc_test(
    name = "MetaServiceImplTest",
    srcs = [
        "meta_service_impl_test.cc",
    ],
    copts = ["-fno-access-control"],
    linkstatic = True,
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/manager:cache_manager",
        "//src/master/meta:metadata_replica_store",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:metrics_reporter",
        "//src/master/service:meta_service_impl",
        "@com_google_protobuf//:protobuf",
        "@cpp_stub",
    ],
)

cc_test(
    name = "DebugServiceImplTest",
    srcs = ["debug_service_impl_test.cc"],
    linkstatic = True,
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_registry",
        "//src/master/service:debug_service_impl",
        "//src/master/service:service_impl_base",
        "@cpp_stub",
    ],
)

cc_test(
    name = "CommandLineTest",
    srcs = [
        "command_line_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/service",
    ],
)

cc_test(
    name = "ServerConfigTest",
    srcs = [
        "server_config_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [
        "testdata/server_config_simple.conf",
    ],
    deps = [
        "//src/master/common:unittest",
        "//src/master/service",
    ],
)

cc_test(
    name = "ServerEventPublisherTest",
    srcs = [
        "server_event_publisher_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:leader_elector_base",
        "//src/master/event:event_publisher",
        "//src/master/event:optimizer_event_publisher",
        "//src/master/event/optimizer_stream:subscription_event_sink",
        "//src/master/service",
        "//src/master/service/grpc_service:optimizer_event_service_grpc",
    ],
)

cc_test(
    name = "ServerMetricsTest",
    srcs = ["server_metrics_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config:leader_elector_base",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:metrics_reporter",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/service",
        "//src/master/service:service_request_executor",
        "//src/master/service/util:report_event_body_budget",
    ],
)

cc_test(
    name = "OptimizerEventServiceGRpcTest",
    srcs = [
        "optimizer_event_service_grpc_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:leader_elector_base",
        "//src/master/event:event_publisher",
        "//src/master/event:event_publishers_config",
        "//src/master/event:optimizer_event_publisher",
        "//src/master/event/optimizer_stream:subscription_event_sink",
        "//src/master/event/spec_events",
        "//src/master/manager:cache_manager",
        "//src/master/manager:meta_searcher",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:metrics_reporter",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/service",
        "//src/master/service:grpc_wrapper",
        "//src/master/service:service_impl_base",
        "//src/master/service/grpc_service:grpc_server_options",
        "//src/master/service/grpc_service:optimizer_event_service_grpc",
    ],
)

cc_test(
    name = "AdminServiceRemoveInstanceGroupTest",
    srcs = [
        "admin_service_remove_instance_group_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_registry",
        "//src/master/service:admin_service_impl",
    ],
)

cc_test(
    name = "AdminServiceRemoveStorageTest",
    srcs = [
        "admin_service_remove_storage_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    # Let cpp_stub patch the function entry used by the code under test.
    linkstatic = True,
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:metrics_reporter",
        "//src/master/service:admin_service_impl",
        "@cpp_stub",
    ],
)

cc_test(
    name = "AdminServiceImplTest",
    srcs = [
        "admin_service_impl_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = ["//package/etc:default_server_confs"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/manager:cache_manager",
        "//src/master/manager:meta_searcher",
        "//src/master/manager:migration_manager",
        "//src/master/meta",
        "//src/master/service:admin_service_impl",
    ],
)

cc_test(
    name = "ServerNodeStatusMetricsTest",
    srcs = ["server_node_status_metrics_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:leader_elector_base",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_lifecycle",
        "//src/master/metrics:metrics_reporter",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/service",
    ],
)

cc_test(
    name = "ServerStorageUsageMetricsTest",
    srcs = ["server_storage_usage_metrics_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:leader_elector_base",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_lifecycle",
        "//src/master/metrics:metrics_reporter",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/service",
    ],
)

cc_test(
    name = "CoroHttpServiceTest",
    srcs = ["coro_http_service_test.cc"],
    copts = [
        "-std=c++20",
        "-fcoroutines",
        "-fno-access-control",
    ],
    # The registered HTTP handlers and cpp_stub must use the same ToJson entry.
    linkstatic = True,
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_registry",
        "//src/master/service:meta_service_impl",
        "//src/master/service:service_request_executor",
        "//src/master/service/http_service",
        "//src/master/service/util:proto_message_json_util",
        "//src/master/service/util:report_event_body_budget",
        "@com_google_protobuf//:protobuf",
        "@cpp_stub",
        "@yalantinglibs//:ylt",
    ],
)

cc_test(
    name = "ServerLifecycleTest",
    srcs = [
        "server_lifecycle_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config:leader_elector_base",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/service",
        "//src/master/service:grpc_wrapper",
        "//src/master/service:kv_meta_service_impl",
        "@yalantinglibs//:ylt",
    ],
)

cc_test(
    name = "KvMetaServiceImplTest",
    srcs = [
        "kv_meta_service_impl_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = ["//package/etc:default_server_confs"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/manager:cache_manager",
        "//src/master/manager:kv_meta_manager",
        "//src/master/metrics:metrics_registry",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/protocol/protobuf:service_cc_proto",
        "//src/master/service:kv_meta_service_impl",
        "//src/master/service:meta_service_impl",
        "//src/master/service:service_request_executor",
        "//src/master/service/grpc_service",
    ],
)
