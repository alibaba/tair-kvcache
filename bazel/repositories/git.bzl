load("//thirdparty/rules_cc:repositories.bzl", "rules_cc_repository")
load("//thirdparty/rules_python:repositories.bzl", "rules_python_repository")
load("//thirdparty/googletest:repositories.bzl", "com_google_googletest_repository")
load("//thirdparty/nanopb:repositories.bzl", "com_github_nanopb_nanopb_repository")
load("//thirdparty/zlib:repositories.bzl", "zlib_archive_repository")
load("//thirdparty/abseil:repositories.bzl", "com_google_absl_repository")
load("//thirdparty/rapidjson:repositories.bzl", "rapidjson_repository")
load("//thirdparty/havenask:repositories.bzl", "havenask_repository")
load("//thirdparty/yaml-cpp:repositories.bzl", "yaml_cpp_repository")
load("//thirdparty/mooncake:repositories.bzl", "mooncake_repository")
load("//thirdparty/boringssl:repositories.bzl", "boringssl_repository")
load("@kv_cache_manager//thirdparty/six:repositories.bzl", "six_repository")
load("@kv_cache_manager//thirdparty/grpc:repositories.bzl", "grpc_repository")

def git_deps():
    rules_cc_repository()

    rules_python_repository()
    com_google_googletest_repository()

    com_github_nanopb_nanopb_repository()

    six_repository()

    zlib_archive_repository()

    com_google_absl_repository()

    native.local_repository(
        name = "com_google_protobuf",
        path = "thirdparty/protobuf",
    )

    grpc_repository()

    rapidjson_repository()

    havenask_repository()

    yaml_cpp_repository()

    mooncake_repository()

    boringssl_repository()
