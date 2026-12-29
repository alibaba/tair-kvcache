load(":rocksdb_sources.bzl", "ROCKSDB_SOURCES")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "rocksdb",
    srcs = ROCKSDB_SOURCES,
    hdrs = glob([
        "**/*.h",
        "**/*.hpp",
    ]),
    copts = [
        "-std=c++17",
        "-fPIC",
        "-pthread",
        "-Wno-error",
    ],
    local_defines = ["ZSTD"],
    deps = ["@zstd_lib//:zstd"],
    defines = [
        "OS_LINUX",
        "ROCKSDB_LIB_IO_POSIX",
        "ROCKSDB_PLATFORM_POSIX",
        "ROCKSDB_SUPPORT_THREAD_LOCAL",
        "ROCKSDB_USE_RTTI",
    ],
    includes = [
        ".",
        "include",
    ],
    linkopts = [
        "-pthread",
        "-ldl",
        "-lrt",
    ],
    linkstatic = True,
    target_compatible_with = ["@platforms//os:linux"],
)
