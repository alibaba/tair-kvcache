package(default_visibility = ["//bazel:layer_service_visibility"])

label_flag(
    name = "process_extension_impl",
    build_setting_default = "//open_source/src/master/service:process_extension",
)

cc_library(
    name = "service_extension",
    hdrs = ["service_extension.h"],
)

cc_library(
    name = "process_extension",
    hdrs = ["process_extension.h"],
    deps = [":service_extension"],
)

config_setting(
    name = "client_only_header",
    values = {"define": "CLIENT_ONLY_HEADER=true"},
)

label_flag(
    name = "worker_factory_impl",
    build_setting_default = "//open_source/src/master/service:worker_factory",
)

cc_library(
    name = "worker_api",
    hdrs = [
        "worker.h",
        "worker_factory.h",
    ],
)

cc_library(
    name = "meta_request_handler",
    hdrs = ["meta_request_handler.h"],
    deps = [
        ":grpc_wrapper",
        "//src/master/common:timestamp_util",
        "//src/master/protocol/protobuf:service_cc_proto",
    ],
)

cc_library(
    name = "server_config",
    srcs = ["server_config.cc"],
    hdrs = ["server_config.h"],
    deps = [
        "//src/master/config:nacos_config",
        "//src/master/common",
        "//src/master/common:env_util",
        "//src/master/config:meta_cache_sizing",
        "//src/master/manager:cache_garbage_collector",
        "//src/master/metrics:metrics_reporter_factory",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/service/util:report_event_body_budget",
    ],
)

cc_library(
    name = "server",
    srcs = [
        "restart_lease_file.cc",
        "server.cc",
        "server_metadata_metrics.cc",
        "server_metadata_recovery.cc",
        "server_metadata_replication.cc",
    ],
    hdrs = [
        "restart_lease_file.h",
        "server.h",
    ],
    copts = [
        "-std=c++20",
        "-fcoroutines",
    ],
    deps = [
        ":command_line_api",
        ":grpc_wrapper",
        ":server_config",
        ":service_extension",
        ":service_request_executor",
        ":worker_api",
        "//src/master/common",
        "//src/master/common:build_version",
        "//src/master/common:loop_thread",
        "//src/master/config",
        "//src/master/config:coordination_backend",
        "//src/master/config:leader_elector_base",
        "//src/master/event:event_publisher",
        "//src/master/event:event_publishers_config",
        "//src/master/event:optimizer_event_publisher",
        "//src/master/event/optimizer_stream:subscription_event_sink",
        "//src/master/manager:cache_garbage_collector",
        "//src/master/manager:cache_location_view",
        "//src/master/manager:cache_manager",
        "//src/master/manager:kv_meta_manager",
        "//src/master/manager:schedule_plan_executor",
        "//src/master/manager:write_location_manager",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_indexer_manager",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/meta:metadata_replica_store",
        "//src/master/meta:metadata_replication",
        "//src/master/metrics:metrics_lifecycle",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:metrics_reporter",
        "//src/master/metrics:metrics_reporter_factory",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/metrics:redis_health_metrics",
        "//src/master/service/grpc_service",
        "//src/master/service/grpc_service:async_grpc_dispatcher",
        "//src/master/service/grpc_service:grpc_server_options",
        "//src/master/service/grpc_service:optimizer_event_service_grpc",
        "//src/master/service/http_service",
        "//src/master/service/replication:metadata_replication",
        "//src/master/service/util:manager_message_proto_util",
        "//src/master/service/util:report_event_body_budget",
        "//src/master/service/util:service_call_guard",
    ],
)

cc_library(
    name = "command_line_api",
    hdrs = ["command_line.h"],
)

cc_library(
    name = "worker_runner",
    srcs = ["command_line.cc"],
    deps = [
        ":command_line_api",
        ":server_config",
        ":worker_api",
        "//src/master/common:build_version",
        "//src/master/common:crash_handler",
        "//src/master/common:logger",
    ],
)

cc_library(
    name = "service",
    srcs = ["master_command_line.cc"],
    deps = [
        ":command_line_api",
        ":process_extension",
        ":process_extension_impl",
        ":server",
        ":worker_factory_impl",
        ":worker_runner",
    ],
)

cc_library(
    name = "service_request_executor",
    srcs = ["service_request_executor.cc"],
    hdrs = ["service_request_executor.h"],
    # In-process gRPC stub test starts a local server executor.
    visibility = [
        "//kv_cache_manager/client/src/internal/stub/test:__pkg__",
        "//bazel:layer_service_visibility",
    ],
    deps = ["//src/master/common"],
)

cc_library(
    name = "service_impl_base",
    srcs = [
        "service_impl_base.cc",
    ],
    hdrs = [
        "service_impl_base.h",
    ],
    deps = [
        ":grpc_wrapper",
        "//src/master/common",
        "//src/master/config:lease",
    ],
)

cc_library(
    name = "meta_service_impl",
    srcs = glob([
        "meta_service_impl.cc",
    ]),
    hdrs = glob([
        "meta_service_impl.h",
    ]),
    deps = [
        ":grpc_wrapper",
        ":service_impl_base",
        "//src/master/common",
        "//src/master/config:leader_elector_base",
        "//src/master/manager:cache_location_view",
        "//src/master/manager:cache_manager",
        "//src/master/manager:write_location_manager",
        "//src/master/protocol/protobuf:service_cc_proto",
        "//src/master/service/util:fault_injector",
        "//src/master/service/util:manager_message_proto_util",
        "//src/master/service/util:proto_message_json_util",
        "//src/master/service/util:service_call_guard",
        "@rapidjson",
    ],
)

cc_library(
    name = "kv_meta_service_impl",
    srcs = [
        "kv_meta_service_impl.cc",
    ],
    hdrs = [
        "kv_meta_service_impl.h",
    ],
    deps = [
        ":service_impl_base",
        "//src/master/common",
        "//src/master/config",
        "//src/master/data_storage:common_define",
        "//src/master/manager:cache_manager",
        "//src/master/manager:kv_meta_manager",
        "//src/master/metrics:metrics_reporter",
        "//src/master/protocol/protobuf:service_cc_proto",
        "//src/master/service/util:service_call_guard",
    ],
)

cc_library(
    name = "admin_service_impl",
    srcs = glob([
        "admin_service_impl.cc",
    ]),
    hdrs = glob([
        "admin_service_impl.h",
    ]),
    deps = [
        ":grpc_wrapper",
        ":service_impl_base",
        "//src/master/common",
        "//src/master/config",
        "//src/master/config:leader_elector_base",
        "//src/master/data_storage",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_lifecycle",
        "//src/master/service/util:manager_message_proto_util",
        "//src/master/service/util:proto_message_json_util",
        "//src/master/service/util:service_call_guard",
    ],
)

cc_library(
    name = "debug_service_impl",
    srcs = glob([
        "debug_service_impl.cc",
    ]),
    hdrs = glob([
        "debug_service_impl.h",
    ]),
    deps = [
        ":grpc_wrapper",
        ":service_impl_base",
        "//src/master/common",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/manager:cache_manager",
        "//src/master/service/util:fault_injector",
        "//src/master/service/util:manager_message_proto_util",
        "//src/master/service/util:service_call_guard",
    ],
)

cc_library(
    name = "grpc_wrapper",
    # Shared gRPC dependency wrapper also used by service/replication.
    visibility = [
        "//bazel:layer_service_visibility",
        "//src/master/service/replication:__subpackages__",
    ],
    deps = select({
        "client_only_header": [
            "@grpc//:grpc++_public_hdrs",
        ],
        "//conditions:default": [
            "@grpc//:grpc++",
        ],
    }),
)

cc_library(
    name = "meta_service_metrics_base",
    srcs = [
        "meta_service_metrics_base.cc",
    ],
    hdrs = [
        "meta_service_metrics_base.h",
    ],
    # Legacy test-only dependency from CacheManagerTest.
    visibility = [
        "//bazel:layer_service_visibility",
        "//src/master/manager/test:__pkg__",
    ],
    deps = [
        "//src/master/config",
        "//src/master/metrics:metrics_collector",
        "//src/master/metrics:metrics_lifecycle",
        "//src/master/metrics:node_status_metrics",
        "//src/master/service/util:common",
    ],
)
