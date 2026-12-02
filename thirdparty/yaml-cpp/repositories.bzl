"""Pinned yaml-cpp source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def yaml_cpp_repository(**overrides):
    attrs = dict(
        name = "yaml-cpp",
        sha256 = "e39f54bd2927692603378e373009e56b4891701cee8af7c27370c36978a43ffa",
        strip_prefix = "yaml-cpp-9a3624205e8774953ef18f57067b3426c1c5ada6",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/jbeder/yaml-cpp/tar.gz/9a3624205e8774953ef18f57067b3426c1c5ada6",
            "https://github.com/jbeder/yaml-cpp/archive/9a3624205e8774953ef18f57067b3426c1c5ada6.tar.gz",
        ],
        build_file = Label("//thirdparty/yaml-cpp:BUILD"),
    )
    attrs.update(overrides)
    http_archive(**attrs)
