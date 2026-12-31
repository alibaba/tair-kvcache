package(default_visibility = ["//bazel:layer_meta_visibility"])

cc_library(
    name = "metadata_replication",
    srcs = ["metadata_replication.cc"],
    hdrs = ["metadata_replication.h"],
    deps = [
        ":types",
        ":utils",
        "//src/master/common",
    ],
)

cc_library(
    name = "metadata_encoding_pipeline",
    srcs = ["metadata_encoding_pipeline.cc"],
    hdrs = ["metadata_encoding_pipeline.h"],
    deps = [
        ":common",
        ":meta_rocks_backend",
        ":metadata_replication",
        ":utils",
        "//src/master/common",
    ],
)

cc_library(
    name = "metadata_store_runtime",
    hdrs = ["metadata_store_runtime.h"],
    deps = [
        ":meta_cache_base_backend",
        ":meta_rocks_backend",
        ":metadata_replication",
        "//src/master/data_storage:common_define",
    ],
)

cc_library(
    name = "metadata_recovery",
    srcs = ["metadata_recovery.cc"],
    hdrs = ["metadata_recovery.h"],
    deps = [
        ":metadata_replication",
        ":utils",
        "@zstd_lib//:zstd",
    ],
)

cc_library(
    name = "metadata_replica_store",
    srcs = ["metadata_replica_store.cc"],
    hdrs = ["metadata_replica_store.h"],
    deps = [
        ":common",
        ":meta_local_backend",
        ":meta_rocks_backend",
        ":metadata_recovery",
        ":metadata_replication",
        ":metadata_store_runtime",
        ":query_executor",
        ":utils",
        "//src/master/common:logger",
        "//src/master/common:standard_uri",
        "//src/master/config",
    ],
)

cc_library(
    name = "meta",
    deps = [
        ":meta_indexer_manager",
    ],
)

cc_library(
    name = "query_executor",
    srcs = ["query_executor.cc"],
    hdrs = ["query_executor.h"],
    deps = [
        "//src/master/common:logger",
    ],
)

cc_library(
    name = "meta_indexer_manager",
    srcs = [
        "meta_indexer_manager.cc",
    ],
    hdrs = [
        "meta_indexer_manager.h",
    ],
    # Redis health probe in metrics inspects indexer backends.
    visibility = [
        "//bazel:layer_meta_visibility",
        "//src/master/metrics:__pkg__",
        "//src/master/metrics/test:__pkg__",
    ],
    deps = [
        ":meta_indexer",
        ":metadata_replication",
        ":metadata_store_runtime",
        ":query_executor",
        "//src/master/config",
        "//src/master/metrics:revisit_interval_histogram",
        "@boringssl//:crypto",
    ],
)

cc_library(
    name = "storage_usage_data",
    srcs = [
        "storage_usage_data.cc",
    ],
    hdrs = [
        "storage_usage_data.h",
    ],
    deps = [
        "//src/master/common",
        "//src/master/common:string_util",
        "//src/master/data_storage:common_define",
    ],
)

cc_library(
    name = "meta_indexer",
    srcs = [
        "meta_indexer.cc",
        "meta_storage_backend_factory.cc",
    ],
    hdrs = [
        "common.h",
        "meta_indexer.h",
        "meta_storage_backend_factory.h",
    ],
    # Test-only dependency from RedisHealthMetricsTest.
    visibility = [
        "//bazel:layer_meta_visibility",
        "//src/master/metrics/test:__pkg__",
    ],
    deps = [
        ":cache_location",
        ":common",
        ":meta_rocks_backend",
        ":meta_storage_backend_manager",
        ":metadata_store_runtime",
        ":query_executor",
        ":storage_usage_data",
        ":types",
        ":utils",
        "//src/master/common",
        "//src/master/common:env_util",
        "//src/master/common:utils",
        "//src/master/config",
        "//src/master/metrics:revisit_interval_histogram",
    ],
)

cc_library(
    name = "meta_async_recoverer",
    srcs = ["meta_async_recoverer.cc"],
    hdrs = ["meta_async_recoverer.h"],
    deps = [
        ":common",
        ":meta_storage_backend",
        ":types",
        "//src/master/common",
        "//src/master/common:env_util",
        "//src/master/common:logger",
        "//src/master/common:scoped_jemalloc_arena_rotation",
        "//src/master/common:timestamp_util",
    ],
)

cc_library(
    name = "meta_storage_backend_manager",
    srcs = [
        "meta_storage_backend_factory.cc",
        "meta_storage_backend_manager.cc",
    ],
    hdrs = [
        "meta_storage_backend_factory.h",
        "meta_storage_backend_manager.h",
    ],
    deps = [
        "//src/master/config:meta_cache_sizing",
        "//src/master/data_storage:snapshot_uri_utils",
        ":cache_location",
        ":common",
        ":meta_async_recoverer",
        ":meta_async_redis_backend",
        ":meta_dummy_backend",
        ":meta_local_backend",
        ":meta_redis_backend",
        ":meta_rocks_backend",
        ":meta_storage_backend",
        ":metadata_encoding_pipeline",
        ":metadata_replication",
        ":metadata_store_runtime",
        ":types",
        ":utils",
        "//src/master/common",
        "//src/master/common:env_util",
        "//src/master/common:redis_client",
        "//src/master/common:standard_uri",
        "//src/master/common:timestamp_util",
        "//src/master/config",
        "//src/master/metrics:metrics_collector",
        "//src/master/metrics:revisit_interval_histogram",
    ],
)

cc_library(
    name = "types",
    hdrs = [
        "types.h",
    ],
    deps = [
        ":cache_location",
        "//src/master/common",
    ],
)

cc_library(
    name = "utils",
    srcs = [
        "utils.cc",
    ],
    hdrs = [
        "utils.h",
    ],
    deps = [
        ":cache_location",
        ":common",
        ":types",
        "//src/master/common",
        "//src/master/common/hash",
        "//src/master/common:standard_uri",
    ],
)

cc_library(
    name = "cache_location",
    srcs = [
        "cache_location.cc",
    ],
    hdrs = [
        "cache_location.h",
    ],
    # Shared value type used by spec_events and optimizer.
    visibility = [
        "//bazel:layer_meta_visibility",
        "//src/master/event/spec_events:__pkg__",
        "//src/master/optimizer:__subpackages__",
    ],
    deps = [
        ":common",
        "//src/master/common",
        "//src/master/common:logger",
        "//src/master/data_storage:common_define",
        "//src/master/data_storage:location_spec_storage",
        "//src/master/data_storage:location_spec_storage_api",
        "@com_google_protobuf//:protobuf",
        "@rapidjson",
    ],
)

cc_library(
    name = "common",
    srcs = [
    ],
    hdrs = [
        "common.h",
    ],
    deps = [
        "//src/master/config:meta_cache_sizing",
    ],
)

cc_library(
    name = "meta_storage_backend",
    srcs = [
    ],
    hdrs = [
        "meta_storage_backend.h",
    ],
    deps = [
        ":types",
        "//src/master/common",
        "//src/master/config",
    ],
)

cc_library(
    name = "meta_dummy_backend",
    srcs = [
        "meta_dummy_backend.cc",
    ],
    hdrs = [
        "meta_dummy_backend.h",
    ],
    deps = [
        ":common",
        ":meta_storage_backend",
        "//src/master/common:concurrent_hash_map",
        "//src/master/common:standard_uri",
        "//src/master/common:string_util",
    ],
)

cc_library(
    name = "meta_cache_base_backend",
    srcs = [
    ],
    hdrs = [
        "meta_cache_base_backend.h",
    ],
    deps = [
        ":meta_storage_backend",
    ],
)

cc_library(
    name = "meta_local_backend",
    srcs = [
        "meta_local_backend.cc",
    ],
    hdrs = [
        "meta_local_backend.h",
    ],
    deps = [
        ":common",
        ":meta_cache_base_backend",
        ":utils",
        "//src/master/common:lru_cache",
        "//src/master/common:standard_uri",
        "//src/master/common:string_util",
        "//src/master/config:meta_cache_sizing",
        "//src/master/metrics:revisit_interval_histogram",
    ],
)

cc_library(
    name = "meta_redis_backend",
    srcs = [
        "meta_redis_backend.cc",
    ],
    hdrs = [
        "meta_redis_backend.h",
    ],
    deps = [
        ":common",
        ":meta_storage_backend",
        ":utils",
        "//src/master/common:client_pool",
        "//src/master/common:redis_client",
    ],
)

cc_library(
    name = "mpsc_write_queue",
    srcs = [
        "mpsc_write_queue.cc",
    ],
    hdrs = [
        "mpsc_write_queue.h",
    ],
    deps = [
        ":types",
    ],
)

cc_library(
    name = "meta_async_redis_backend",
    srcs = [
        "meta_async_redis_backend.cc",
    ],
    hdrs = [
        "meta_async_redis_backend.h",
    ],
    deps = [
        ":common",
        ":meta_storage_backend",
        ":mpsc_write_queue",
        ":utils",
        "//src/master/common",
        "//src/master/common:bounded_parallel",
        "//src/master/common:client_pool",
        "//src/master/common:env_util",
        "//src/master/common:redis_client",
        "//src/master/common:standard_uri",
        "//src/master/common:string_util",
        "//src/master/config",
        "@havenask//aios/autil:thread",
    ],
)

cc_library(
    name = "meta_rocks_codec",
    srcs = ["meta_rocks_codec.cc"],
    hdrs = ["meta_rocks_codec.h"],
    deps = [
        ":types",
        "@rocksdb",
        "@zlib_archive//:zlib",
    ],
)

cc_library(
    name = "meta_rocks_backend",
    srcs = ["meta_rocks_backend.cc"],
    hdrs = [
        "meta_rocks_backend.h",
        "metadata_checkpoint.h",
    ],
    deps = [
        ":common",
        ":meta_rocks_codec",
        ":meta_storage_backend",
        ":metadata_replication",
        ":query_executor",
        ":utils",
        "//src/master/common",
        "//src/master/common:standard_uri",
        "//src/master/config",
        "@boringssl//:crypto",
        "@rocksdb",
    ],
)
