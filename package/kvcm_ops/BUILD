load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("@rules_python//python:packaging.bzl", "py_wheel")

package(default_visibility = ["//visibility:public"])

py_test(
    name = "dynamic_quota_test",
    srcs = ["test/dynamic_quota_test.py"],
    deps = [":kvcm_ops_lib"],
)

genrule(
    name = "event_record_pb2_gen",
    srcs = ["//src/master/protocol/protobuf:event_record_py"],
    outs = ["trace/event_record_pb2.py"],
    cmd = "for f in $(SRCS); do case \"$$f\" in *event_record_pb2.py) cp \"$$f\" $@; exit 0;; esac; done; exit 1",
)

py_library(
    name = "kvcm_ops_lib",
    srcs = glob([
        "kvcm/**/*.py",
        "trace/**/*.py",
        "util/**/*.py",
        "config_server/**/*.py",
        "*.py",
    ]) + [":event_record_pb2_gen"],
    deps = [
        "@pip_cpu//protobuf",
        "@pip_cpu//requests",
    ],
)

py_wheel(
    name = "kvcm_ops_wheel",
    distribution = "kvcm_ops",
    python_tag = "py3",
    requires_file = "//open_source/deps:requirements_kvcm_ops.txt",
    strip_path_prefixes = ["package"],
    version = "0.1.0",
    deps = [":kvcm_ops_lib"],
)

py_test(
    name = "wheel_metadata_test",
    size = "small",
    srcs = ["test/wheel_metadata_test.py"],
    args = [
        "$(location :kvcm_ops_wheel)",
        "$(location //open_source/deps:requirements_kvcm_ops.txt)",
    ],
    data = [
        ":kvcm_ops_wheel",
        "//open_source/deps:requirements_kvcm_ops.txt",
    ],
    main = "test/wheel_metadata_test.py",
)

py_test(
    name = "wheel_install_test",
    size = "medium",
    srcs = ["test/wheel_install_test.py"],
    args = [
        "$(location :kvcm_ops_wheel)",
        "$(location //package/script:start_server_script)",
    ],
    data = [
        ":kvcm_ops_wheel",
        "//package/script:start_server_script",
    ],
    main = "test/wheel_install_test.py",
)

py_test(
    name = "storage_util_test",
    srcs = ["test/storage_util_test.py"],
    deps = [":kvcm_ops_lib"],
)

py_test(
    name = "instance_group_revisit_buckets_test",
    srcs = ["test/instance_group_revisit_buckets_test.py"],
    deps = [":kvcm_ops_lib"],
)

py_test(
    name = "instance_group_fairness_test",
    srcs = ["test/instance_group_fairness_test.py"],
    deps = [":kvcm_ops_lib"],
)

py_test(
    name = "cache_sizing_test",
    srcs = ["test/cache_sizing_test.py"],
    deps = [":kvcm_ops_lib"],
)

py_test(
    name = "ListInstanceTest",
    srcs = ["test/list_instance_test.py"],
    main = "test/list_instance_test.py",
    deps = [":kvcm_ops_lib"],
)

py_test(
    name = "bootstrap_test",
    srcs = ["test/bootstrap_test.py"],
    deps = [":kvcm_ops_lib"],
)

py_test(
    name = "legacy_search_cache_config_test",
    srcs = ["test/legacy_search_cache_config_test.py"],
    deps = [":kvcm_ops_lib"],
)

py_test(
    name = "event_reader_test",
    srcs = ["test/event_reader_test.py"],
    deps = [
        ":kvcm_ops_lib",
        "@pip_cpu//protobuf",
    ],
)
