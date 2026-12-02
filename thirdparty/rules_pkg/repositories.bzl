"""Pinned rules_pkg source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def rules_pkg_repository(**overrides):
    attrs = dict(
        name = "rules_pkg",
        patches = [Label("//thirdparty/rules_pkg:bzlmod-toolchain-registration.patch")],
        urls = [
            "https://github.com/bazelbuild/rules_pkg/releases/download/0.6.0/rules_pkg-0.6.0.tar.gz",
            "https://mirror.bazel.build/github.com/bazelbuild/rules_pkg/releases/download/0.6.0/rules_pkg-0.6.0.tar.gz",
        ],
        sha256 = "62eeb544ff1ef41d786e329e1536c1d541bb9bcad27ae984d57f18f314018e66",
    )
    attrs.update(overrides)
    http_archive(**attrs)
