package(default_visibility = ["//src/master:layer_manager_visibility"])

cc_library(
    name = "primary_epoch_guard",
    hdrs = ["primary_epoch_guard.h"],
)

cc_library(
    name = "replication_audit",
    hdrs = ["replication_audit.h"],
    deps = [
        "//src/master/common:env_util",
        "//src/master/common:jsonizable",
        "//src/master/common:logger",
        "//src/master/common:standard_uri",
        "//src/master/meta:cache_location",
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
    # Documented reverse edge from metrics:metrics_reporter + in-process client stub test.
    visibility = [
        "//kv_cache_manager/client/src/internal/stub/test:__pkg__",
        "//src/master:layer_manager_visibility",
        "//src/master/metrics:__pkg__",
        "//src/master/metrics/test:__pkg__",
    ],
    deps = [
        ":cache_garbage_collector",
        ":cache_location_view",
        ":cache_manager_metrics_recorder",
        ":cache_reclaimer",
        ":data_storage_selector",
        ":hash_util",
        ":meta_searcher",
        ":migration_manager",
        ":primary_epoch_guard",
        ":reclaimer_task_supervisor",
        ":replication_audit",
        ":replication_trigger",
        ":write_location_manager",
        "//src/master/common",
        "//src/master/common:bounded_parallel",
        "//src/master/common:concurrent_hash_map",
        "//src/master/common:loop_thread",
        "//src/master/config",
        "//src/master/config:meta_cache_sizing",
        "//src/master/data_storage",
        "//src/master/event:event_publisher",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_rocks_backend",
        "//src/master/meta:metadata_replica_store",
        "//src/master/meta:types",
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
        ":meta_searcher",
        "//src/master/common",
        "//src/master/config",
        "//src/master/config:instance_info",
        "//src/master/config:meta_cache_sizing",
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
        ":meta_searcher",
        ":migration_manager",
        ":primary_epoch_guard",
        ":schedule_plan_executor",
        "//src/master/common",
        "//src/master/common:loop_thread",
        "//src/master/common:timestamp_util",
        "//src/master/config",
        "//src/master/config:instance_info",
        "//src/master/data_storage",
        "//src/master/meta",
        "//src/master/meta:cache_location",
        "//src/master/meta:meta_indexer",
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
    # Legacy test-only dependency from TtlEvictionPolicyTest.
    visibility = [
        "//src/master:layer_manager_visibility",
        "//src/master/optimizer/test:__pkg__",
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
        ":primary_epoch_guard",
        "//src/master/config",
        "//src/master/config:instance_info",
        "//src/master/config:meta_cache_sizing",
        "//src/master/data_storage",
        "//src/master/event:event_publisher",
        "//src/master/manager:meta_searcher",
        "//src/master/manager:migration_manager",
        "//src/master/manager:schedule_plan_executor",
        "//src/master/manager:write_location_manager",
        "//src/master/meta",
        "//src/master/meta:meta_indexer",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_library(
    name = "data_storage_selector",
    srcs = ["data_storage_selector.cc"],
    hdrs = ["data_storage_selector.h"],
    deps = [
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/meta:meta_indexer",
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
        ":replication_audit",
        ":select_location_policy",
        "//src/master/common",
        "//src/master/meta",
        "//src/master/meta:cache_location",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:metadata_replica_store",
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
        ":primary_epoch_guard",
        "//src/master/common",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/manager:meta_searcher",
        "//src/master/meta",
        "//src/master/meta:meta_indexer",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_library(
    name = "migration_manager",
    srcs = ["migration_manager.cc"],
    hdrs = ["migration_manager.h"],
    deps = [
        ":data_storage_selector",
        ":meta_searcher",
        ":primary_epoch_guard",
        ":replication_audit",
        ":schedule_plan_executor",
        "//src/master/common",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/event:event_publisher",
        "//src/master/event/spec_events",
        "//src/master/meta",
        "//src/master/meta:cache_location",
        "//src/master/meta:meta_indexer",
        "//src/master/metrics:metrics_registry",
    ],
)

cc_library(
    name = "replication_trigger",
    srcs = ["replication_trigger.cc"],
    hdrs = ["replication_trigger.h"],
    deps = [
        ":migration_manager",
        ":replication_audit",
        "//src/master/common",
        "//src/master/common:env_util",
        "//src/master/common:loop_thread",
        "//src/master/common:standard_uri",
        "//src/master/common:timestamp_util",
        "//src/master/config",
        "//src/master/data_storage",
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
        ":write_location_manager",
        "//src/master/config",
        "//src/master/config:meta_cache_sizing",
        "//src/master/meta:meta_indexer",
        "//src/master/meta:meta_indexer_manager",
        "//src/master/metrics:metrics_lifecycle",
    ],
)
