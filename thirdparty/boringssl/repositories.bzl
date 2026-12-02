"""Pinned boringssl source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def boringssl_repository(**overrides):
    attrs = dict(
        name = "boringssl",
        sha256 = "1188e29000013ed6517168600fc35a010d58c5d321846d6a6dfee74e4c788b45",
        strip_prefix = "boringssl-7f634429a04abc48e2eb041c81c5235816c96514",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/google/boringssl/tar.gz/7f634429a04abc48e2eb041c81c5235816c96514",
            "https://github.com/google/boringssl/archive/7f634429a04abc48e2eb041c81c5235816c96514.tar.gz",
            "https://mirror.bazel.build/github.com/google/boringssl/archive/7f634429a04abc48e2eb041c81c5235816c96514.tar.gz",
        ],
    )
    attrs.update(overrides)
    http_archive(**attrs)
