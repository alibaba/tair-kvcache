"""Pinned boost source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def boost_repository(**overrides):
    attrs = dict(
        name = "boost",
        urls = [
            "https://downloads.sourceforge.net/project/boost/boost/1.70.0/boost_1_70_0.tar.gz",
            "https://archives.boost.io/release/1.70.0/source/boost_1_70_0.tar.gz",
        ],
        build_file = Label("//thirdparty/boost:boost.BUILD"),
        # https://github.com/boostorg/hana/issues/446
        patches = [Label("//thirdparty/boost/patches:boost.patch")],
        strip_prefix = "boost_1_70_0",
        sha256 = "882b48708d211a5f48e60b0124cf5863c1534cd544ecd0664bb534a4b5d506e9",
    )
    attrs.update(overrides)
    http_archive(**attrs)
