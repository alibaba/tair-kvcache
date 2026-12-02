"""Pinned rapidjson source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def rapidjson_repository(**overrides):
    attrs = dict(
        name = "rapidjson",
        sha256 = "4a76453d36770c9628d7d175a2e9baccbfbd2169ced44f0cb72e86c5f5f2f7cd",
        strip_prefix = "rapidjson-f54b0e47a08782a6131cc3d60f94d038fa6e0a51",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/Tencent/rapidjson/tar.gz/f54b0e47a08782a6131cc3d60f94d038fa6e0a51",
            "https://github.com/Tencent/rapidjson/archive/f54b0e47a08782a6131cc3d60f94d038fa6e0a51.tar.gz",
        ],
        patches = [Label("//thirdparty/rapidjson:0001-document_h.patch")],
        build_file = Label("//thirdparty/rapidjson:rapidjson.BUILD"),
    )
    attrs.update(overrides)
    http_archive(**attrs)
