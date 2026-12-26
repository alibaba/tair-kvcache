load("@rules_python//python:defs.bzl", "py_test")

package(default_visibility = ["//visibility:public"])

py_test(
    name = "distribution_profile_test",
    size = "small",
    srcs = ["distribution_profile_test.py"],
    args = [
        "$(location //bazel:gen_distribution_profile.py)",
        "$(location //bazel:default_distribution_profile.json)",
        "$(location :start_server_script)",
    ],
    data = [
        "//bazel:default_distribution_profile.json",
        "//bazel:gen_distribution_profile.py",
        ":start_server_script",
    ],
)

filegroup(
    name = "start_server_script",
    srcs = [
        "start_server.sh",
    ],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "start_server_spectrum_script",
    srcs = [
        "start_server_spectrum.sh",
    ],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "decode_stack_trace_script",
    srcs = [
        "decode_stack_trace.sh",
    ],
    visibility = ["//visibility:public"],
)
