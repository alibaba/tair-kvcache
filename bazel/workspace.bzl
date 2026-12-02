load("//thirdparty/rules_pkg:repositories.bzl", "rules_pkg_repository")
load("//thirdparty/rules_proto:repositories.bzl", "rules_proto_repository")
load("//thirdparty/hiredis:repositories.bzl", "hiredis_repository")
load("//thirdparty/hedron_compile_commands:repositories.bzl", "hedron_compile_commands_repository")
load("@kv_cache_manager//thirdparty/bazel_skylib:repositories.bzl", "bazel_skylib_repository")
load("//bazel/repositories:http.bzl", "http_deps")
load("//bazel/repositories:git.bzl", "git_deps")

def load_deps():
    http_deps()
    git_deps()

def kv_cache_manager_workspace():
    bazel_skylib_repository()

    rules_proto_repository()

    rules_pkg_repository()

    hiredis_repository()

    hedron_compile_commands_repository()

    native.local_repository(
        name = "httplib",
        path = "thirdparty/httplib",
    )

    native.local_repository(
        name = "cpp_stub",
        path = "thirdparty/cpp_stub",
    )

    load_deps()
