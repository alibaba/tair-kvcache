load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

# Stubs that make v1_connector importable without vLLM / CUDA / the compiled
# kvcm_py_client. Tests import this module before anything under vllm/.
py_library(
    name = "vllm_stubs",
    srcs = [
        "__init__.py",
        "vllm_stubs.py",
    ],
    deps = [
        "//kv_cache_manager/py_connector/vllm:vllm_connector",
    ],
)

py_test(
    name = "test_block_translation",
    srcs = ["test_block_translation.py"],
    tags = ["no-remote-exec"],
    deps = [":vllm_stubs"],
)

py_test(
    name = "test_data_transfer_results",
    srcs = ["test_data_transfer_results.py"],
    tags = ["no-remote-exec"],
    deps = [":vllm_stubs"],
)

py_test(
    name = "test_kv_layouts",
    srcs = ["test_kv_layouts.py"],
    tags = ["no-remote-exec"],
    deps = [":vllm_stubs"],
)

py_test(
    name = "test_manager_client",
    srcs = ["test_manager_client.py"],
    deps = [
        "//kv_cache_manager/py_connector/common:manager_client",
        "@pip_cpu//requests",
    ],
)

py_test(
    name = "test_scheduler_state",
    srcs = ["test_scheduler_state.py"],
    tags = ["no-remote-exec"],
    deps = [
        ":vllm_stubs",
        "//kv_cache_manager/py_connector/common",
        "//kv_cache_manager/py_connector/vllm:vllm_connector",
    ],
)

py_test(
    name = "test_tp_coordinator",
    srcs = ["test_tp_coordinator.py"],
    tags = ["no-remote-exec"],
    deps = [
        "//kv_cache_manager/py_connector/common",
        "@pip_cpu//pyzmq",
    ],
)

py_test(
    name = "test_location_query",
    srcs = ["test_location_query.py"],
    tags = ["no-remote-exec"],
    deps = [":vllm_stubs"],
)
