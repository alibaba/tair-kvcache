workspace(name = "kv_cache_manager")

load("//bazel:overlay_repo.bzl", "overlay_local_repository")

overlay_local_repository(
    name = "tair_kvcache_deps",
    default_subdir = "open_source/deps",
    subdir = "deps",
)

overlay_local_repository(
    name = "tair_kvcache_ext",
    default_subdir = "open_source",
    exclude = [
        ".git",
        ".local",
        "archive",
        "dist",
        "github-opensource",
    ],
)
load("@tair_kvcache_ext//:workspace.bzl", "kv_cache_manager_workspace")

kv_cache_manager_workspace()

load("@kv_cache_manager//bazel:workspace_bootstrap.bzl", "workspace_bootstrap")
workspace_bootstrap()

load("@kv_cache_manager//bazel:workspace_setup.bzl", "workspace_setup")

workspace_setup()

load("@pip_cpu//:requirements.bzl", pip_cpu_install_deps = "install_deps")
pip_cpu_install_deps()

load("@hedron_compile_commands//:workspace_setup_transitive.bzl", "hedron_compile_commands_setup_transitive")

hedron_compile_commands_setup_transitive()

load("@hedron_compile_commands//:workspace_setup_transitive_transitive.bzl", "hedron_compile_commands_setup_transitive_transitive")

hedron_compile_commands_setup_transitive_transitive()

load("@hedron_compile_commands//:workspace_setup_transitive_transitive_transitive.bzl", "hedron_compile_commands_setup_transitive_transitive_transitive")

hedron_compile_commands_setup_transitive_transitive_transitive()

load("@tair_kvcache_ext//:runtime_deps.bzl", "runtime_dependencies")
runtime_dependencies()
