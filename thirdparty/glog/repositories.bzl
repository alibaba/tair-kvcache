"""Pinned glog source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def glog_repository(**overrides):
    attrs = dict(
        name = "glog",
        urls = ["https://github.com/google/glog/archive/refs/tags/v0.7.1.tar.gz"],
        strip_prefix = "glog-0.7.1",
        sha256 = "00e4a87e87b7e7612f519a41e491f16623b12423620006f59f5688bfd8d13b08",
    )
    attrs.update(overrides)
    http_archive(**attrs)
