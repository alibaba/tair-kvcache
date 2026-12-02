"""Pinned zlib source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def zlib_archive_repository(**overrides):
    attrs = dict(
        name = "zlib_archive",
        build_file = Label("//thirdparty/zlib:zlib.BUILD"),
        strip_prefix = "zlib-1.2.11",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/madler/zlib/tar.gz/refs/tags/v1.2.11",
            "https://github.com/madler/zlib/archive/refs/tags/v1.2.11.tar.gz",
        ],
        sha256 = "629380c90a77b964d896ed37163f5c3a34f6e6d897311f1df2a7016355c45eff",
    )
    attrs.update(overrides)
    http_archive(**attrs)
