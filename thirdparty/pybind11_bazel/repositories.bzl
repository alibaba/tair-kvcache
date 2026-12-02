"""Pinned pybind11_bazel source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def pybind11_bazel_repository(**overrides):
    attrs = dict(
        name = "pybind11_bazel",
        sha256 = "9c7ffea05a5f2bd9211fdf7c5c685617fa93a801ebd814aed5a32617b7193ed6",
        patches = [Label("//thirdparty/pybind11_bazel/patches:0001-replace-current_py_cc_headers.patch")],
        strip_prefix = "pybind11_bazel-3.0.0",
        urls = ["https://github.com/pybind/pybind11_bazel/archive/v3.0.0.zip"],
    )
    attrs.update(overrides)
    http_archive(**attrs)
