"""Pinned pybind11 source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def pybind11_repository(**overrides):
    attrs = dict(
        name = "pybind11",
        build_file = Label("@pybind11_bazel//:pybind11-BUILD.bazel"),
        sha256 = "20fb420fe163d0657a262a8decb619b7c3101ea91db35f1a7227e67c426d4c7e",
        strip_prefix = "pybind11-3.0.1",
        urls = ["https://github.com/pybind/pybind11/archive/v3.0.1.zip"],
    )
    attrs.update(overrides)
    http_archive(**attrs)
