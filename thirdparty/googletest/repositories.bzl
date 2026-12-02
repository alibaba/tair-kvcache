"""Pinned googletest source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def com_google_googletest_repository(**overrides):
    attrs = dict(
        name = "com_google_googletest",
        sha256 = "7ff5db23de232a39cbb5c9f5143c355885e30ac596161a6b9fc50c4538bfbf01",
        strip_prefix = "googletest-f8d7d77c06936315286eb55f8de22cd23c188571",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/google/googletest/tar.gz/f8d7d77c06936315286eb55f8de22cd23c188571",
            "https://github.com/google/googletest/archive/f8d7d77c06936315286eb55f8de22cd23c188571.tar.gz",
        ],
    )
    attrs.update(overrides)
    http_archive(**attrs)
