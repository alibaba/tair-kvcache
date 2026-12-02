"""Pinned rules_cuda source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def rules_cuda_repository(**overrides):
    attrs = dict(
        name = "rules_cuda",
        sha256 = "fe8d3d8ed52b9b433f89021b03e3c428a82e10ed90c72808cc4988d1f4b9d1b3",
        strip_prefix = "rules_cuda-v0.2.5",
        urls = ["https://github.com/bazel-contrib/rules_cuda/releases/download/v0.2.5/rules_cuda-v0.2.5.tar.gz"],
    )
    attrs.update(overrides)
    http_archive(**attrs)
