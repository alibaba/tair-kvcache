package(default_visibility = ["//visibility:public"])

cc_library(
    name = "replication_audit",
    hdrs = ["replication_audit.h"],
    deps = [
        "//kv_cache_manager/common:env_util",
        "//kv_cache_manager/common:jsonizable",
        "//kv_cache_manager/common:logger",
        "//kv_cache_manager/common:standard_uri",
        "//kv_cache_manager/meta:cache_location",
    ],
)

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
        "cache_manager_idle_reclaim.cc",
    ],
    hdrs = [
        "cache_manager.h",
    ],
    deps = [
        ":replication_audit",
        "//kv_cache_manager/meta:meta_indexer",
        "//kv_cache_manager/meta:types",
        ":cache_garbage_collector",
        ":cache_location_view",
        ":cache_manager_metrics_recorder",
        ":cache_reclaimer",
        ":data_storage_selector",
        ":hash_util",
        ":meta_searcher",
        ":migration_manager",
        ":reclaimer_task_supervisor",
        ":startup_config_loader",
        ":replication_trigger",
        ":write_location_manager",
        "//kv_cache_manager/common",
        "//kv_cache_manager/common:bounded_parallel",
        "//kv_cache_manager/common:concurrent_hash_map",
        "//kv_cache_manager/common:loop_thread",
        "//kv_cache_manager/config",
        "//kv_cache_manager/data_storage",
        "//kv_cache_manager/event:event_publisher",
        "//kv_cache_manager/metrics:metrics_collector",
        "//kv_cache_manager/metrics:metrics_lifecycle",
        "//kv_cache_manager/metrics:metrics_registry",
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
        "//kv_cache_manager/meta:meta_indexer",
        ":meta_searcher",
        ":migration_manager",
        ":schedule_plan_executor",
        "//kv_cache_manager/common",
        "//kv_cache_manager/common:loop_thread",
        "//kv_cache_manager/common:timestamp_util",
        "//kv_cache_manager/config",
        "//kv_cache_manager/data_storage",
        "//kv_cache_manager/meta",
        "//kv_cache_manager/meta:cache_location",
        "//kv_cache_manager/meta:types",
        "//kv_cache_manager/metrics:metrics_registry",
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
        "//kv_cache_manager/meta:cache_location",
        "//kv_cache_manager/meta:types",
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
        "//kv_cache_manager/meta:meta_indexer",
        "//kv_cache_manager/config",
        "//kv_cache_manager/data_storage",
        "//kv_cache_manager/event:event_publisher",
        "//kv_cache_manager/manager:meta_searcher",
        "//kv_cache_manager/manager:migration_manager",
        "//kv_cache_manager/manager:schedule_plan_executor",
        "//kv_cache_manager/manager:write_location_manager",
        "//kv_cache_manager/meta",
        "//kv_cache_manager/metrics:metrics_registry",
    ],
)

cc_library(
    name = "data_storage_selector",
    srcs = ["data_storage_selector.cc"],
    hdrs = ["data_storage_selector.h"],
    deps = [
        "//kv_cache_manager/meta:meta_indexer",
        "//kv_cache_manager/config",
        "//kv_cache_manager/data_storage",
        "//kv_cache_manager/meta:meta_indexer_manager",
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
        ":replication_audit",
        "//kv_cache_manager/meta:meta_indexer",
        ":select_location_policy",
        "//kv_cache_manager/common",
        "//kv_cache_manager/meta",
        "//kv_cache_manager/meta:cache_location",
    ],
)

cc_library(
    name = "schedule_plan_executor",
    srcs = [
        "active_delete_tracker.cc",
        "delete_admission.cc",
        "reclaim_delete_task.cc",
        "schedule_plan_executor.cc",
    ],
    hdrs = [
        "active_delete_tracker.h",
        "delete_admission.h",
        "delete_limits.h",
        "free_busy.h",
        "schedule_plan_executor.h",
    ],
    deps = [
        "//kv_cache_manager/meta:meta_indexer",
        "//kv_cache_manager/common",
        "//kv_cache_manager/config",
        "//kv_cache_manager/data_storage",
        "//kv_cache_manager/manager:meta_searcher",
        "//kv_cache_manager/meta",
        "//kv_cache_manager/metrics:metrics_registry",
    ],
)

cc_library(
    name = "migration_manager",
    srcs = ["migration_manager.cc"],
    hdrs = ["migration_manager.h"],
    deps = [
        ":replication_audit",
        "//kv_cache_manager/meta:meta_indexer",
        ":data_storage_selector",
        ":meta_searcher",
        ":schedule_plan_executor",
        "//kv_cache_manager/common",
        "//kv_cache_manager/config",
        "//kv_cache_manager/data_storage",
        "//kv_cache_manager/event:event_publisher",
        "//kv_cache_manager/event/spec_events",
        "//kv_cache_manager/meta",
        "//kv_cache_manager/meta:cache_location",
        "//kv_cache_manager/metrics:metrics_registry",
    ],
)

cc_library(
    name = "replication_trigger",
    srcs = ["replication_trigger.cc"],
    hdrs = ["replication_trigger.h"],
    deps = [
        ":replication_audit",
        ":migration_manager",
        "//kv_cache_manager/common",
        "//kv_cache_manager/common:env_util",
        "//kv_cache_manager/common:loop_thread",
        "//kv_cache_manager/common:standard_uri",
        "//kv_cache_manager/common:timestamp_util",
        "//kv_cache_manager/config",
        "//kv_cache_manager/data_storage",
        "//kv_cache_manager/meta:cache_location",
        "//kv_cache_manager/meta:types",
        "//kv_cache_manager/metrics:metrics_registry",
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
        "//kv_cache_manager/config",
        "//kv_cache_manager/data_storage",
    ],
)

cc_library(
    name = "select_location_policy",
    srcs = ["select_location_policy.cc"],
    hdrs = ["select_location_policy.h"],
    deps = [
        "//kv_cache_manager/meta:cache_location",
    ],
)

cc_library(
    name = "cache_manager_metrics_recorder",
    srcs = ["cache_manager_metrics_recorder.cc"],
    hdrs = ["cache_manager_metrics_recorder.h"],
    deps = [
        "//kv_cache_manager/meta:meta_indexer",
        ":write_location_manager",
        "//kv_cache_manager/config",
        "//kv_cache_manager/meta:meta_indexer_manager",
        "//kv_cache_manager/metrics:metrics_lifecycle",
    ],
)
