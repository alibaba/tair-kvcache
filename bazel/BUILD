package(default_visibility = ["//visibility:public"])

exports_files([
    "asan_runner.py",
    "gen_version_info.py",
    "workspace_status.sh",
])

# ---------------------------------------------------------------------------
# Unidirectional server dependency chain visibility guardrails
#
# Kept in //bazel (zero load() calls) so referencing these package_groups
# never pulls external tool/Python/packaging repos into pure C++ packages.
#
# Core server chain (see AGENTS.md and docs/design/module_architecture.md):
#     service -> manager -> meta -> config -> data_storage -> common
#
# Each package_group keeps "public" for external embedding workspaces and
# non-server tooling while excluding lower/unrelated repo-local layers via
# Bazel negative package specifications (repo-scoped in Bazel 6.4+).
# Narrow documented exceptions are declared per-target in the owning BUILD.
# ---------------------------------------------------------------------------

package_group(
    name = "layer_service_visibility",
    packages = [
        "public",
        "-//kv_cache_manager/...",
        "-//src/master/common/...",
        "-//src/master/config/...",
        "-//src/master/data_storage/...",
        "-//src/master/event/...",
        "-//src/master/manager/...",
        "-//src/master/meta/...",
        "-//src/master/metrics/...",
        "-//src/master/optimizer/...",
        "-//src/master/protocol/...",
        "-//src/master/service/replication/...",
    ],
)

package_group(
    name = "layer_manager_visibility",
    packages = [
        "public",
        "-//kv_cache_manager/...",
        "-//src/master/common/...",
        "-//src/master/config/...",
        "-//src/master/data_storage/...",
        "-//src/master/event/...",
        "-//src/master/meta/...",
        "-//src/master/metrics/...",
        "-//src/master/optimizer/...",
        "-//src/master/protocol/...",
        "-//src/master/service/replication/...",
    ],
)

package_group(
    name = "layer_meta_visibility",
    packages = [
        "public",
        "-//kv_cache_manager/...",
        "-//src/master/common/...",
        "-//src/master/config/...",
        "-//src/master/data_storage/...",
        "-//src/master/event/...",
        "-//src/master/metrics/...",
        "-//src/master/optimizer/...",
        "-//src/master/protocol/...",
    ],
)

package_group(
    name = "layer_config_visibility",
    packages = [
        "public",
        "-//src/master/common/...",
        "-//src/master/data_storage/...",
        "-//src/master/event/...",
        "-//src/master/protocol/...",
    ],
)

package_group(
    name = "layer_data_storage_visibility",
    packages = [
        "public",
        "-//src/master/common/...",
        "-//src/master/event/...",
        "-//src/master/metrics/...",
        "-//src/master/protocol/...",
    ],
)

package_group(
    name = "layer_event_visibility",
    packages = [
        "public",
        "-//kv_cache_manager/...",
        "-//src/master/common/...",
        "-//src/master/config/...",
        "-//src/master/data_storage/...",
        "-//src/master/meta/...",
        "-//src/master/metrics/...",
        "-//src/master/protocol/...",
    ],
)

package_group(
    name = "layer_metrics_visibility",
    packages = [
        "public",
        "-//kv_cache_manager/...",
        "-//src/master/common/...",
        "-//src/master/config/...",
        "-//src/master/data_storage/...",
        "-//src/master/event/...",
        "-//src/master/protocol/...",
    ],
)

package_group(
    name = "layer_optimizer_visibility",
    packages = [
        "public",
        "-//kv_cache_manager/...",
        "-//src/master/common/...",
        "-//src/master/config/...",
        "-//src/master/data_storage/...",
        "-//src/master/event/...",
        "-//src/master/manager/...",
        "-//src/master/meta/...",
        "-//src/master/metrics/...",
        "-//src/master/protocol/...",
        "-//src/master/service/...",
    ],
)
