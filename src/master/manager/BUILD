package(default_visibility = ["//visibility:public"])

cc_library(
    name = "hash_util",
    hdrs = [
        "hash_util.h",
    ],
)

cc_library(
    name = "cache_manager",
    srcs = [
        "cache_manager.cc",
    ],
    hdrs = [
        "cache_manager.h",
    ],
    deps = [
        "//src/master/meta:meta_indexer",
        ":cache_garbage_collector",
        ":cache_location_view",
        ":cache_manager_metrics_recorder",
        ":cache_reclaimer",
        ":data_storage_selector",
        ":hash_util",
        ":meta_searcher",
        ":migration_manager",
        ":reclaimer_task_supervisor",
        ":replica_top_up_worker",
        ":startup_config_loader",
        ":write_location_manager",
        "//src/master/common",
        "//src/master/common:bounded_parallel",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/event:event_publisher",
        "//src/master/metrics:metrics_collector",
        "//src/master/metrics:metrics_lifecycle",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_library(
    name = "kv_meta_manager",
    srcs = ["kv_meta_manager.cc"],
    hdrs = ["kv_meta_manager.h"],
    deps = [
        ":cache_manager",
        ":data_storage_selector",
        "//src/master/config:instance_info",
        ":meta_searcher",
        "//src/master/common",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/meta",
        "//src/master/meta:cache_location",
        "//src/master/meta:meta_indexer_manager",
        "//src/master/meta:types",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_library(
    name = "cache_garbage_collector",
    srcs = [
        "cache_garbage_collector.cc",
        "event_report_cleanup_util.cc",
    ],
    hdrs = [
        "cache_garbage_collector.h",
        "event_report_cleanup_util.h",
    ],
    deps = [
        "//src/master/meta:meta_indexer",
        "//src/master/config:instance_info",
        ":meta_searcher",
        ":migration_manager",
        ":replica_top_up_worker",
        ":schedule_plan_executor",
        "//src/master/common",
        "//src/master/common:loop_thread",
        "//src/master/common:timestamp_util",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/meta",
        "//src/master/meta:cache_location",
        "//src/master/meta:types",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_library(
    name = "cache_location_view",
    srcs = [
        "cache_location_view.cc",
    ],
    hdrs = [
        "cache_location_view.h",
    ],
    deps = [
        "//src/master/meta:cache_location",
        "//src/master/meta:types",
    ],
)

cc_library(
    name = "write_location_manager",
    srcs = [
        "write_location_manager.cc",
    ],
    hdrs = [
        "write_location_manager.h",
    ],
    deps = [
        ":cache_location_view",
    ],
)

cc_library(
    name = "cache_reclaimer",
    srcs = [
        "cache_reclaimer.cc",
        "cache_reclaimer_group_lru.cc",
    ],
    hdrs = ["cache_reclaimer.h"],
    deps = [
        "//src/master/meta:meta_indexer",
        "//src/master/config:instance_info",
        "//src/master/config",
        "//src/master/event:event_publisher",
        "//src/master/manager:meta_searcher",
        "//src/master/manager:migration_manager",
        "//src/master/manager:replica_top_up_worker",
        "//src/master/manager:schedule_plan_executor",
        "//src/master/manager:write_location_manager",
        "//src/master/meta",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_library(
    name = "data_storage_selector",
    srcs = ["data_storage_selector.cc"],
    hdrs = ["data_storage_selector.h"],
    deps = [
        "//src/master/meta:meta_indexer",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/meta:meta_indexer_manager",
    ],
)

cc_library(
    name = "meta_searcher",
    srcs = [
        "meta_searcher.cc",
        "meta_searcher_manager.cc",
    ],
    hdrs = [
        "meta_searcher.h",
        "meta_searcher_manager.h",
    ],
    deps = [
        "//src/master/meta:meta_indexer",
        ":select_location_policy",
        "//src/master/common",
        "//src/master/meta",
        "//src/master/meta:cache_location",
    ],
)

cc_library(
    name = "schedule_plan_executor",
    srcs = ["schedule_plan_executor.cc"],
    hdrs = ["schedule_plan_executor.h"],
    deps = [
        "//src/master/meta:meta_indexer",
        "//src/master/common",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/manager:meta_searcher",
        "//src/master/meta",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_library(
    name = "migration_manager",
    srcs = ["migration_manager.cc"],
    hdrs = ["migration_manager.h"],
    deps = [
        "//src/master/meta:meta_indexer",
        ":data_storage_selector",
        ":meta_searcher",
        ":schedule_plan_executor",
        "//src/master/common",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/event:event_publisher",
        "//src/master/event/spec_events",
        "//src/master/meta",
        "//src/master/meta:cache_location",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_library(
    name = "replica_top_up_worker",
    srcs = ["replica_top_up_worker.cc"],
    hdrs = ["replica_top_up_worker.h"],
    deps = [
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_indexer_manager",
        ":meta_searcher",
        "//src/master/common",
        "//src/master/data_storage",
        "//src/master/meta",
        "//src/master/meta:cache_location",
        "//src/master/meta:types",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_library(
    name = "reclaimer_task_supervisor",
    srcs = ["reclaimer_task_supervisor.cc"],
    hdrs = ["reclaimer_task_supervisor.h"],
    deps = [
        ":schedule_plan_executor",
        "@havenask//aios/autil:lock_free",
    ],
)

cc_library(
    name = "startup_config_loader",
    srcs = ["startup_config_loader.cc"],
    hdrs = ["startup_config_loader.h"],
    deps = [
        "//src/master/config",
        "//src/master/data_storage",
    ],
)

cc_library(
    name = "select_location_policy",
    srcs = ["select_location_policy.cc"],
    hdrs = ["select_location_policy.h"],
    deps = [
        "//src/master/meta:cache_location",
    ],
)

cc_library(
    name = "cache_manager_metrics_recorder",
    srcs = ["cache_manager_metrics_recorder.cc"],
    hdrs = ["cache_manager_metrics_recorder.h"],
    deps = [
        "//src/master/meta:meta_indexer",
        ":write_location_manager",
        "//src/master/config",
        "//src/master/meta:meta_indexer_manager",
        "//src/master/metrics:metrics_lifecycle",
    ],
)
