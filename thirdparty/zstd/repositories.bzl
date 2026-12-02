"""Pinned zstd source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def zstd_lib_repository(**overrides):
    attrs = dict(
        name = "zstd_lib",
        urls = ["https://github.com/facebook/zstd/releases/download/v1.5.5/zstd-1.5.5.tar.gz"],
        build_file = Label("//thirdparty/zstd:zstd.BUILD"),
        strip_prefix = "zstd-1.5.5",
        sha256 = "9c4396cc829cfae319a6e2615202e82aad41372073482fce286fac78646d3ee4",
    )
    attrs.update(overrides)
    http_archive(**attrs)
