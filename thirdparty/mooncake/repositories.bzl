"""Pinned mooncake source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def mooncake_repository(**overrides):
    attrs = dict(
        name = "mooncake",
        sha256 = "eb3f3f53d873d441cbd04cebd76506b56d7526c805da25b8525ed54abc2a06ba",
        strip_prefix = "Mooncake-211b75742b6d1fee739ad9a486f2ae9ce2695847",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/openanolis/Mooncake/tar.gz/211b75742b6d1fee739ad9a486f2ae9ce2695847",
            "https://github.com/openanolis/Mooncake/archive/211b75742b6d1fee739ad9a486f2ae9ce2695847.tar.gz",
        ],
        build_file = Label("//thirdparty/mooncake:mooncake.BUILD"),
        patches = [
            Label("//thirdparty/mooncake/patches:0001-fix-spinlock-gcc10-compat.patch"),
            Label("//thirdparty/mooncake/patches:0002-fix-missing-gflags-include.patch"),
            Label("//thirdparty/mooncake/patches:0003-fix-linux-memfd-header-compat.patch"),
        ],
        patch_args = ["-p1"],
    )
    attrs.update(overrides)
    http_archive(**attrs)
