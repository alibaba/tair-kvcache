load("@rules_cuda//cuda:defs.bzl", "cuda_library")

package(default_visibility = ["//visibility:public"])

config_setting(
    name = "client_only_header",
    values = {"define": "CLIENT_ONLY_HEADER=true"},
)

config_setting(
    name = "enable_mooncake",
    values = {"define": "ENABLE_MOONCAKE=true"},
)

config_setting(
    name = "enable_hf3fs",
    values = {"define": "ENABLE_HF3FS=true"},
)

config_setting(
    name = "enable_tair_mempool",
    values = {"define": "ENABLE_TAIR_MEMPOOL=true"},
)

config_setting(
    name = "using_cuda",
    values = {"define": "using_cuda=true"},
)

config_setting(
    name = "using_musa",
    values = {"define": "using_musa=true"},
)

cc_library(
    name = "sdk_common",
    srcs = ["sdk_interface.cc"],
    hdrs = [
        "deadline_util.h",
        "sdk_interface.h",
        "sdk_type.h",
    ],
    deps = [
        "//kv_cache_manager/client:common",
        "//kv_cache_manager/client/src/internal/config",
        "//src/master/data_storage:common_define",
    ],
)

cc_library(
    name = "sdk_extension_api",
    hdrs = ["sdk_extension.h"],
)

cc_library(
    name = "no_sdk_extension",
    srcs = ["sdk_extension.cc"],
    deps = [":sdk_extension_api"],
)

label_flag(
    name = "sdk_extension_impl",
    build_setting_default = ":default_sdk_extension",
)

# A consumer's explicit selection takes precedence over the standalone defaults.
alias(
    name = "default_sdk_extension",
    actual = select({
        ":enable_tair_mempool": "//open_source/src/client/internal_sdk/src/internal/sdk:sdk_extension",
        "//conditions:default": ":no_sdk_extension",
    }),
)

cc_library(
    name = "sdk",
    srcs = [
        "local_file_sdk.cc",
        "sdk_factory.cc",
        "sdk_interface.cc",
        "sdk_wrapper.cc",
    ] + select({
        ":enable_mooncake": [
            "mooncake_sdk.cc",
        ],
        "//conditions:default": [],
    }) + select({
        ":enable_hf3fs": [
            "hf3fs_mempool.cc",
            "hf3fs_sdk.cc",
            "hf3fs_usrbio_client.cc",
        ],
        "//conditions:default": [],
    }),
    hdrs = [
        "deadline_util.h",
        "local_file_sdk.h",
        "sdk_factory.h",
        "sdk_interface.h",
        "sdk_type.h",
        "sdk_wrapper.h",
    ] + select({
        ":enable_mooncake": [
            "mooncake_sdk.h",
        ],
        "//conditions:default": [],
    }) + select({
        ":enable_hf3fs": [
            "hf3fs_cuda_util.h",
            "hf3fs_gpu_util_alias.h",
            "hf3fs_musa_util.h",
            "hf3fs_mempool.h",
            "hf3fs_sdk.h",
            "hf3fs_usrbio_api.h",
            "hf3fs_usrbio_client.h",
        ],
        "//conditions:default": [],
    }),
    deps = [
        ":sdk_extension_api",
        ":sdk_extension_impl",
        "//src/master/common:lock_free_thread_pool",
        "//kv_cache_manager/client:common",
        "//kv_cache_manager/client/src/internal/config",
        "//kv_cache_manager/client/src/internal/util",
        "//src/master/common",
        "//src/master/data_storage:common_define",
    ] + select({
        ":using_cuda": [
            ":sdk_buffer_check_util",
            "@local_config_cuda//cuda",
        ],
        ":using_musa": [
            ":sdk_buffer_check_util_musa",
            "@local_config_musa//:musa",
        ],
        "//conditions:default": [],
    }) + select({
        ":enable_mooncake": [
            "//3rdparty/mooncake:mooncake_client_c",
        ],
        "//conditions:default": [],
    }) + select({
        ":enable_hf3fs": [
            "//3rdparty/3fs:hf3fs",
        ],
        "//conditions:default": [],
    }),
)

cuda_library(
    name = "sdk_buffer_check_util",
    srcs = [
        "sdk_buffer_check_util.cc",
        "sdk_buffer_check_util.cu",
    ],
    hdrs = [
        "cuda_util.h",
        "sdk_buffer_check_util.h",
    ],
    copts = [
        "-std=c++20",
        "--compiler-options=-fPIC",
    ],
    defines = ["USING_CUDA=1"],
    target_compatible_with = select({
        ":using_cuda": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//kv_cache_manager/client:common",
        "//src/master/common:hash_util",
        "//src/master/common:logger",
    ],
)

# MUSA implementation compiled with mcc
genrule(
    name = "compile_musa_implementation",
    srcs = ["sdk_buffer_check_util_musa.mu"],
    outs = ["sdk_buffer_check_util_musa.o"],
    cmd = """
    /usr/local/musa/bin/mcc -x musa -std=c++20 -fPIC -c $< -o $@ -I. -I$(GENDIR)/../.. -DUSING_MUSA
    """,
    target_compatible_with = select({
        ":using_musa": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

cc_library(
    name = "sdk_buffer_check_util_musa",
    srcs = [
        "sdk_buffer_check_util_musa.cc",
        "sdk_buffer_check_util_musa.o",
    ],
    hdrs = [
        "musa_util.h",
        "sdk_buffer_check_util.h",
    ],
    linkopts = ["-L/usr/local/musa/lib", "-lmusart", "-Wl,-rpath,/usr/local/musa/lib"],
    target_compatible_with = select({
        ":using_musa": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//kv_cache_manager/client:common",
        "//src/master/common:hash_util",
        "//src/master/common:logger",
        "@local_config_musa//:musa",
    ],
)
