package(default_visibility = ["//src/master:layer_config_visibility"])

cc_library(
    name = "lease",
    hdrs = ["lease.h"],
)

cc_library(
    name = "nacos_config",
    srcs = ["nacos_config.cc"],
    hdrs = ["nacos_config.h"],
    deps = ["//src/master/common:nacos_config_client"],
)

cc_library(
    name = "leader_elector_base",
    srcs = [
        "leader_elector.cc",
    ],
    hdrs = [
        "leader_elector.h",
        "node_endpoint_info.h",
    ],
    deps = [
        ":coordination_backend",
        ":lease",
        "//src/master/common",
        "//src/master/common:loop_thread",
    ],
)

cc_library(
    name = "instance_info",
    srcs = [
        "instance_info.cc",
        "model_deployment.cc",
    ],
    hdrs = [
        "instance_info.h",
        "kv_meta_instance.h",
        "model_deployment.h",
    ],
    deps = [
        "//src/master/common",
    ],
)

cc_library(
    name = "registry_backend",
    srcs = [
        "registry_local_backend.cc",
        "registry_nacos_backend.cc",
        "registry_redis_backend.cc",
        "registry_storage_backend.cc",
        "registry_storage_backend_factory.cc",
    ],
    hdrs = [
        "registry_local_backend.h",
        "registry_nacos_backend.h",
        "registry_redis_backend.h",
        "registry_storage_backend.h",
        "registry_storage_backend_factory.h",
    ],
    deps = [
        ":instance_info",
        ":lease",
        ":nacos_config",
        "//src/master/common",
        "//src/master/common:concurrent_hash_map",
        "//src/master/common:redis_client_ext",
    ],
)

cc_library(
    name = "meta_cache_sizing",
    srcs = ["meta_cache_sizing.cc"],
    hdrs = ["meta_cache_sizing.h"],
    deps = [
        "//src/master/common/cache",
        "//src/master/common:cgroup_memory",
        "//src/master/common:logger",
        "//src/master/common:memory_util",
        "//src/master/common:standard_uri",
    ],
)

cc_library(
    name = "config",
    srcs = [
        "cache_config.cc",
        "cache_reclaim_strategy.cc",
        "data_storage_strategy.cc",
        "effective_quota.cc",
        "instance_group.cc",
        "instance_group_quota.cc",
        "meta_indexer_config.cc",
        "meta_storage_backend_config.cc",
        "migration_strategy.cc",
        "quota_config.cc",
        "registry_manager.cc",
        "startup_config.cc",
        "trigger_strategy.cc",
    ],
    hdrs = [
        "account.h",
        "cache_config.h",
        "cache_reclaim_strategy.h",
        "data_storage_strategy.h",
        "effective_quota.h",
        "instance_group.h",
        "instance_group_quota.h",
        "meta_indexer_config.h",
        "meta_storage_backend_config.h",
        "migration_strategy.h",
        "quota_config.h",
        "registry_manager.h",
        "startup_config.h",
        "trigger_strategy.h",
    ],
    deps = [
        ":instance_info",
        ":meta_cache_sizing",
        ":registry_backend",
        "//src/master/common",
        "//src/master/common:cgroup_memory",
        "//src/master/common:concurrent_hash_map",
        "//src/master/common:redis_client",
        "//src/master/common:standard_uri",
        "//src/master/data_storage",
        "//src/master/protocol/protobuf:service_cc_proto",
    ],
)

cc_library(
    name = "coordination_backend",
    srcs = [
        "coordination_backend_factory.cc",
        "coordination_file_backend.cc",
        "coordination_memory_backend.cc",
        "coordination_nacos_backend.cc",
        "nacos_lease_record.cc",
        "nacos_replica_state.cc",
        "coordination_redis_backend.cc",
    ],
    hdrs = [
        "coordination_backend.h",
        "coordination_backend_factory.h",
        "coordination_file_backend.h",
        "coordination_memory_backend.h",
        "coordination_nacos_backend.h",
        "nacos_lease_record.h",
        "nacos_replica_state.h",
        "coordination_redis_backend.h",
    ],
    deps = [
        ":lease",
        ":nacos_config",
        "//src/master/common",
        "//src/master/common:client_pool",
        "//src/master/common:redis_client_ext",
        "//src/master/common:standard_uri",
    ],
)
