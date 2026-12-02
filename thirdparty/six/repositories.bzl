"""Pinned compatibility dependency for protobuf's Python runtime."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def six_repository():
    http_archive(
        name = "six_archive",
        build_file = Label("//thirdparty/six:six.BUILD"),
        sha256 = "105f8d68616f8248e24bf0e9372ef04d3cc10104f1980f54d57b2ce73a5ad56a",
        strip_prefix = "six-1.10.0",
        urls = ["https://files.pythonhosted.org/packages/source/s/six/six-1.10.0.tar.gz"],
    )
