"""Pinned rules_closure source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def io_bazel_rules_closure_repository(**overrides):
    attrs = dict(
        name = "io_bazel_rules_closure",
        sha256 = "5b00383d08dd71f28503736db0500b6fb4dda47489ff5fc6bed42557c07c6ba9",
        strip_prefix = "rules_closure-308b05b2419edb5c8ee0471b67a40403df940149",
        urls = ["https://github.com/bazelbuild/rules_closure.git"],
    )
    attrs.update(overrides)
    http_archive(**attrs)
