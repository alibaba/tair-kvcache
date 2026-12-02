"""Pinned msgpack source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def msgpack_cxx_repository(**overrides):
    attrs = dict(
        name = "msgpack_cxx",
        urls = ["https://github.com/msgpack/msgpack-c/releases/download/cpp-3.3.0/msgpack-3.3.0.tar.gz"],
        build_file = Label("//thirdparty/msgpack:msgpack.BUILD"),
        strip_prefix = "msgpack-3.3.0",
        sha256 = "6e114d12a5ddb8cb11f669f83f32246e484a8addd0ce93f274996f1941c1f07b",
    )
    attrs.update(overrides)
    http_archive(**attrs)
