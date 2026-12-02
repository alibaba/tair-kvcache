"""Pinned hiredis source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def hiredis_repository(**overrides):
    attrs = dict(
        name = "hiredis",
        urls = [
            "https://github.com/redis/hiredis/archive/refs/tags/v1.3.0.tar.gz",
        ],
        strip_prefix = "hiredis-1.3.0",
        sha256 = "25cee4500f359cf5cad3b51ed62059aadfc0939b05150c1f19c7e2829123631c",
        build_file = Label("//thirdparty/hiredis:hiredis.BUILD"),
    )
    attrs.update(overrides)
    http_archive(**attrs)
