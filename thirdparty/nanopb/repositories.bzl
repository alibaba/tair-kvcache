"""Pinned nanopb source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def com_github_nanopb_nanopb_repository(**overrides):
    attrs = dict(
        name = "com_github_nanopb_nanopb",
        sha256 = "8bbbb1e78d4ddb0a1919276924ab10d11b631df48b657d960e0c795a25515735",
        build_file = Label("@grpc//third_party:nanopb.BUILD"),
        strip_prefix = "nanopb-f8ac463766281625ad710900479130c7fcb4d63b",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/nanopb/nanopb/tar.gz/f8ac463766281625ad710900479130c7fcb4d63b",
            "https://github.com/nanopb/nanopb/archive/f8ac463766281625ad710900479130c7fcb4d63b.tar.gz",
        ],
    )
    attrs.update(overrides)
    http_archive(**attrs)
