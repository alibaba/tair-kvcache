"""Pinned xxhash source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def xxhash_repository(**overrides):
    attrs = dict(
        name = "xxhash",
        urls = ["https://github.com/Cyan4973/xxHash/archive/refs/tags/v0.8.2.tar.gz"],
        build_file = Label("//thirdparty/xxhash:xxhash.BUILD"),
        strip_prefix = "xxHash-0.8.2",
        sha256 = "baee0c6afd4f03165de7a4e67988d16f0f2b257b51d0e3cb91909302a26a79c4",
    )
    attrs.update(overrides)
    http_archive(**attrs)
