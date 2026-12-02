load("//thirdparty/curl:repositories.bzl", "curl_repository")
load("//thirdparty/prometheus:repositories.bzl", "com_github_jupp0r_prometheus_cpp_repository")
load("//thirdparty/rules_closure:repositories.bzl", "io_bazel_rules_closure_repository")
load("//thirdparty/3fs:repositories.bzl", "hf3fs_rpm_aarch64_repository")
load("//thirdparty/3fs:repositories.bzl", "hf3fs_rpm_x86_64_repository")
load("//thirdparty/msgpack:repositories.bzl", "msgpack_cxx_repository")
load("//thirdparty/xxhash:repositories.bzl", "xxhash_repository")
load("//thirdparty/zstd:repositories.bzl", "zstd_lib_repository")
load("//thirdparty/boost:repositories.bzl", "boost_repository")
load("//thirdparty/gflags:repositories.bzl", "com_github_gflags_gflags_repository")
load("//thirdparty/jsoncpp:repositories.bzl", "jsoncpp_git_repository")
load("//thirdparty/glog:repositories.bzl", "glog_repository")
load("//thirdparty/libnuma:repositories.bzl", "numactl_libs_rpm_x86_64_repository")
load("//thirdparty/libnuma:repositories.bzl", "numactl_devel_rpm_x86_64_repository")
load("//thirdparty/libnuma:repositories.bzl", "numactl_libs_rpm_aarch64_repository")
load("//thirdparty/libnuma:repositories.bzl", "numactl_devel_rpm_aarch64_repository")
load("//thirdparty/rules_cuda:repositories.bzl", "rules_cuda_repository")
load("//thirdparty/pybind11_bazel:repositories.bzl", "pybind11_bazel_repository")
load("//thirdparty/pybind11:repositories.bzl", "pybind11_repository")
load("@kv_cache_manager//thirdparty/yalantinglibs:repositories.bzl", "yalantinglibs_repository")

def http_deps():
    com_github_jupp0r_prometheus_cpp_repository()

    io_bazel_rules_closure_repository()

    # hf3fs
    # https://github.com/alibaba/tair-kvcache/releases/tag/__binary-dependency-0.0.2
    # .github/workflows/build-hf3fs-usrbio-rpm.yml
    hf3fs_rpm_aarch64_repository()
    hf3fs_rpm_x86_64_repository()

    # msgpack-cxx (header-only, required by mooncake-store)
    msgpack_cxx_repository()

    # xxhash (header-only, required by mooncake-store oplog_manager)
    xxhash_repository()

    # zstd: named "zstd_lib" to avoid conflict with Mooncake's internal 3rdparty/zstd dir.
    # Using @zstd_lib//:zstd in mooncake.BUILD instead of @zstd to prevent label resolution issues.
    zstd_lib_repository()

    boost_repository()

    # gflags
    com_github_gflags_gflags_repository()

    jsoncpp_git_repository()

    # glog
    glog_repository()

    yalantinglibs_repository()

    # curl
    curl_repository()

    # numa
    numactl_libs_rpm_x86_64_repository()
    numactl_devel_rpm_x86_64_repository()
    numactl_libs_rpm_aarch64_repository()
    numactl_devel_rpm_aarch64_repository()

    rules_cuda_repository()

    # pybind11
    pybind11_bazel_repository()

    # We still require the pybind library.
    pybind11_repository()
