"""Pinned havenask source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def havenask_repository(**overrides):
    attrs = dict(
        name = "havenask",
        sha256 = "e03d63fa06095b612c5ba77e6b668dba4102ee90fdc79f7b45df545e64893b8b",
        strip_prefix = "havenask-3c973500afbd40933eb0a80cfdfb6592274377fb",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/alibaba/havenask/tar.gz/3c973500afbd40933eb0a80cfdfb6592274377fb",
            "https://github.com/alibaba/havenask/archive/3c973500afbd40933eb0a80cfdfb6592274377fb.tar.gz",
        ],
        patches = [
            Label("//thirdparty/havenask/patches:havenask.patch"),
            Label("//thirdparty/havenask/patches:anet.patch"),
            Label("//thirdparty/havenask/patches:0002-fix-Thread-create-exception-safety.patch"),
        ],
        build_file = Label("//thirdparty/havenask:havenask.BUILD"),
    )
    attrs.update(overrides)
    http_archive(**attrs)
