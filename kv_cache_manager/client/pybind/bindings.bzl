"""Reusable pybind client binding library macro."""

load("@pybind11_bazel//:build_defs.bzl", "pybind_library")

def kvcm_client_bindings(name, defines = [], visibility = ["//visibility:public"]):
    """Defines a pybind_library with the shared client bindings and optional compile defines."""
    pybind_library(
        name = name,
        srcs = [
            Label("//kv_cache_manager/client/pybind:client_binding_srcs"),
        ],
        defines = defines,
        deps = [
            Label("//kv_cache_manager/client/pybind:client_binding_hdrs"),
            Label("//kv_cache_manager/client/pybind:py_host_registration"),
            Label("//kv_cache_manager/client:client_api"),
            Label("//src/master/common:logger"),
        ],
        visibility = visibility,
    )
