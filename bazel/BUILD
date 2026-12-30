load("@rules_python//python:py_library.bzl", "py_library")

package(default_visibility = ["//visibility:public"])

exports_files([
    "asan_runner.py",
    "check_layer_deps.py",
    "check_layer_deps_test.py",
    "gen_version_info.py",
    "workspace_status.sh",
])

py_library(
    name = "check_layer_deps_lib",
    srcs = ["check_layer_deps.py"],
)
