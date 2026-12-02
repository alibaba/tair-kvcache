"""The pinned Skylib definition shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def bazel_skylib_repository(mirror_urls = []):
    http_archive(
        name = "bazel_skylib",
        sha256 = "97e70364e9249702246c0e9444bccdc4b847bed1eb03c5a3ece4f83dfe6abc44",
        urls = mirror_urls + [
            "https://github.com/bazelbuild/bazel-skylib/releases/download/1.0.2/bazel-skylib-1.0.2.tar.gz",
        ],
        patches = [Label("//thirdparty/bazel_skylib:platforms.patch")],
        patch_args = ["-p1"],
    )
