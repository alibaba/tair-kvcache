"""Pinned jsoncpp source declarations shared by standalone and embedding builds."""

load("//bazel:tf_http_archive.bzl", "tf_http_archive")

def jsoncpp_git_repository(**overrides):
    attrs = dict(
        name = "jsoncpp_git",
        build_file = Label("//thirdparty/jsoncpp:jsoncpp.BUILD"),
        sha256 = "c49deac9e0933bcb7044f08516861a2d560988540b23de2ac1ad443b219afdb6",
        strip_prefix = "jsoncpp-1.8.4",
        system_build_file = Label("//thirdparty/jsoncpp:jsoncpp-systemlib.BUILD"),
        urls = [
            "http://github.com/open-source-parsers/jsoncpp/archive/1.8.4.tar.gz",
            "http://mirror.bazel.build/github.com/open-source-parsers/jsoncpp/archive/1.8.4.tar.gz",
        ],
    )
    attrs.update(overrides)
    tf_http_archive(**attrs)
