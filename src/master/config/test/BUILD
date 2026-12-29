package(default_visibility = ["//visibility:private"])

cc_test(
    name = "nacos_backend_test",
    srcs = ["nacos_backend_test.cc"],
    linkstatic = True,
    linkopts = ["-Wl,--wrap=clock_gettime"],
    local_defines = ["CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=524288"],
    copts = ["-fno-access-control"],
    data = ["//package/etc:default_server_confs"],
    deps = [
        "//src/master/common:nacos_config_client",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:coordination_backend",
        "//src/master/config:leader_elector_base",
        "//src/master/config:registry_backend",
        "//src/master/data_storage/test:storage_recovery",
        "@httplib",
    ],
)

cc_binary(
    name = "coordination_redis_epoch_cluster_test",
    testonly = True,
    srcs = ["coordination_redis_epoch_cluster_test.cc"],
    copts = ["-fno-access-control"],
    visibility = ["//integration_test/redis_coordination:__pkg__"],
    deps = [
        "//src/master/common:redis_client_ext",
        "//src/master/common:unittest",
        "//src/master/config:registry_backend",
        "//src/master/config:coordination_backend",
    ],
)

cc_test(
    name = "EffectiveQuotaTest",
    srcs = ["effective_quota_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
    ],
)

cc_test(
    name = "RegistryManagerTest",
    srcs = [
        "registry_manager_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
    ],
)

cc_test(
    name = "meta_indexer_config_test",
    srcs = [
        "meta_indexer_config_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
    ],
)

cc_test(
    name = "migration_strategy_test",
    srcs = [
        "migration_strategy_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
    ],
)

cc_test(
    name = "registry_manager_redis_backend_test",
    srcs = [
        "registry_manager_redis_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = ["//package/etc:default_server_confs"],
    tags = [
        "manual",
        "redis",
    ],
    deps = [
        "//src/master/common/test:redis_test_environment",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/data_storage/test:storage_recovery",
    ],
)

cc_test(
    name = "registry_manager_local_backend_test",
    srcs = [
        "registry_manager_local_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = ["//package/etc:default_server_confs"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/common/cache",
        "//src/master/config",
        "//src/master/data_storage/test:storage_recovery",
    ],
)

cc_test(
    name = "instance_info_test",
    srcs = [
        "instance_info_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
    ],
)

cc_test(
    name = "instance_group_test",
    srcs = [
        "instance_group_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/protocol/protobuf:service_cc_proto",
        "//src/master/service/util:manager_message_proto_util",
        "//src/master/service/util:proto_message_json_util",
    ],
)

cc_library(
    name = "coordination_backend_test_base",
    testonly = True,
    srcs = [],
    hdrs = ["coordination_backend_test_base.h"],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/config:coordination_backend",
        "//src/master/common:unittest",
    ],
)

cc_test(
    name = "coordination_redis_backend_test",
    srcs = [
        "coordination_redis_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    tags = [
        "manual",
        "redis",
    ],
    deps = [
        ":coordination_backend_test_base",
        "//src/master/common:redis_client_ext",
        "//src/master/common:standard_uri",
        "//src/master/common/test:redis_test_environment",
        "//src/master/common:unittest",
        "//src/master/config:coordination_backend",
    ],
)

cc_test(
    name = "coordination_redis_backend_prefix_test",
    srcs = [
        "coordination_redis_backend_prefix_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:standard_uri",
        "//src/master/common:unittest",
        "//src/master/config:coordination_backend",
    ],
)

cc_test(
    name = "coordination_redis_backend_unit_test",
    srcs = [
        "coordination_redis_backend_unit_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:redis_client_ext",
        "//src/master/common:standard_uri",
        "//src/master/common:unittest",
        "//src/master/config:coordination_backend",
    ],
)

cc_test(
    name = "coordination_file_backend_test",
    srcs = [
        "coordination_file_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        ":coordination_backend_test_base",
        "//src/master/common:unittest",
        "//src/master/config:coordination_backend",
    ],
)

cc_test(
    name = "coordination_memory_backend_test",
    srcs = [
        "coordination_memory_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        ":coordination_backend_test_base",
        "//src/master/common:unittest",
        "//src/master/config:coordination_backend",
    ],
)

cc_test(
    name = "leader_elector_test",
    srcs = [
        "leader_elector_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config:coordination_backend",
        "//src/master/config:leader_elector_base",
    ],
)

cc_test(
    name = "leader_elector_reconcile_test",
    srcs = ["leader_elector_reconcile_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/config:coordination_backend",
        "//src/master/config:leader_elector_base",
    ],
)

cc_test(
    name = "nacos_replica_state_test",
    srcs = ["nacos_replica_state_test.cc"],
    deps = [
        "//src/master/config:coordination_backend",
        "//src/master/common:unittest",
    ],
)
