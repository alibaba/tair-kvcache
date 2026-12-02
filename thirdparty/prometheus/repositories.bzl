"""Pinned prometheus source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def com_github_jupp0r_prometheus_cpp_repository(**overrides):
    attrs = dict(
        name = "com_github_jupp0r_prometheus_cpp",
        urls = ["https://codeload.github.com/jupp0r/prometheus-cpp/tar.gz/refs/tags/v1.1.0"],
        type = "tar.gz",
        sha256 = "397544fe91e183029120b4eebcfab24ed9ec833d15850aae78fd5db19062d13a",
        strip_prefix = "prometheus-cpp-1.1.0",
    )
    attrs.update(overrides)
    http_archive(**attrs)
