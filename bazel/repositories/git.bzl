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

    # Needed by Protobuf
    native.bind(
        name = "grpc_cpp_plugin",
        actual = "@grpc//:grpc_cpp_plugin",
    )

    native.bind(
        name = "grpc_python_plugin",
        actual = "@grpc//:grpc_python_plugin",
    )

    # Needed by gRPC
    native.bind(
        name = "libssl",
        actual = "@boringssl//:ssl",
    )

    # Needed by gRPC
    native.bind(
        name = "nanopb",
        actual = "@com_github_nanopb_nanopb//:nanopb",
    )

    # gRPC expects //external:protobuf_clib and //external:protobuf_compiler
    # to point to Protobuf's compiler library.
    native.bind(
        name = "protobuf_clib",
        actual = "@com_google_protobuf//:protoc_lib",
    )

    # Needed by gRPC
    native.bind(
        name = "protobuf_headers",
        actual = "@com_google_protobuf//:protobuf_headers",
    )

    # # Needed by Protobuf

    # # Needed by Protobuf
    native.bind(
        name = "six",
        actual = "@six_archive//:six",
    )

    # Needed by gRPC
    native.bind(
        name = "zlib",
        actual = "@zlib_archive//:zlib",
    )
