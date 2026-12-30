package(default_visibility = ["//src/master:layer_optimizer_visibility"])

cc_library(
    name = "online_optimizer_config",
    srcs = [
        "optimizer_instance_group.cc",
        "optimizer_instance_info.cc",
    ],
    hdrs = [
        "optimizer_instance_group.h",
        "optimizer_instance_info.h",
    ],
    deps = [
        "//src/master/common",
        "//src/master/common:jsonizable",
        "//src/master/config:instance_info",
    ],
)

cc_library(
    name = "replay_optimizer_config",
    srcs = [
        "types.cc",
        "optimizer_config.cc",
        "tier_config.cc",
        "eviction_config.cc",
        "replay_instance_config.cc",
        "replay_instance_group_config.cc",
        "optimizer_config_loader.cc",
    ],
    hdrs = [
        "types.h",
        "optimizer_config.h",
        "tier_config.h",
        "eviction_config.h",
        "replay_instance_config.h",
        "replay_instance_group_config.h",
        "insight_simulator_types.h",
        "optimizer_config_loader.h",
    ],
    deps = [
        "//src/master/common",
        "//src/master/common:jsonizable",
        "//src/master/data_storage",
    ],
)

cc_library(
    name = "optimizer_lite_hit_config",
    srcs = [
        "optimizer_lite_hit_config.cc",
    ],
    hdrs = [
        "optimizer_lite_hit_config.h",
    ],
    deps = [
        ":online_optimizer_config",
        "//src/master/common",
        "//src/master/common:jsonizable",
    ],
)

cc_library(
    name = "config",
    deps = [
        ":online_optimizer_config",
        ":replay_optimizer_config",
    ],
)

cc_library(
    name = "optimizer_registry_manager",
    srcs = [
        "optimizer_registry_manager.cc",
    ],
    hdrs = [
        "optimizer_registry_manager.h",
    ],
    deps = [
        ":online_optimizer_config",
        "//src/master/common",
        "//src/master/config:registry_backend",
    ],
)
