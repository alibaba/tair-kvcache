"""Pinned curl source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def curl_repository(**overrides):
    attrs = dict(
        name = "curl",
        build_file = Label("//thirdparty/curl:curl.BUILD"),
        sha256 = "e9c37986337743f37fd14fe8737f246e97aec94b39d1b71e8a5973f72a9fc4f5",
        strip_prefix = "curl-7.60.0",
        urls = [
            "https://github.com/curl/curl/releases/download/curl-7_60_0/curl-7.60.0.tar.gz",
            "https://mirror.bazel.build/curl.haxx.se/download/curl-7.60.0.tar.gz",
            "https://curl.haxx.se/download/curl-7.60.0.tar.gz",
        ],
    )
    attrs.update(overrides)
    http_archive(**attrs)
