"""Pinned rules_cc source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def rules_cc_repository(**overrides):
    attrs = dict(
        name = "rules_cc",
        sha256 = "b87996d308549fc3933f57a786004ef65b44b83fd63f1b0303a4bbc3fd26bbaf",
        strip_prefix = "rules_cc-1477dbab59b401daa94acedbeaefe79bf9112167",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/bazelbuild/rules_cc/tar.gz/1477dbab59b401daa94acedbeaefe79bf9112167",
            "https://github.com/bazelbuild/rules_cc/archive/1477dbab59b401daa94acedbeaefe79bf9112167.tar.gz",
        ],
    )
    attrs.update(overrides)
    http_archive(**attrs)
