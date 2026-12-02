"""Pinned rules_python source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def rules_python_repository(**overrides):
    attrs = dict(
        name = "rules_python",
        sha256 = "3d6fe72f1a056b3462f02afba5049210acbaec131087fb19082fa6792198a9fa",
        strip_prefix = "rules_python-084b877c98b580839ceab2b071b02fc6768f3de6",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/bazelbuild/rules_python/tar.gz/084b877c98b580839ceab2b071b02fc6768f3de6",
            "https://github.com/bazelbuild/rules_python/archive/084b877c98b580839ceab2b071b02fc6768f3de6.tar.gz",
        ],
        patches = [
            Label("//thirdparty/rules_python/patches:0001-add-extra-data.patch"),
            Label("//thirdparty/rules_python/patches:0002-remove-import-from-rules_cc.patch"),
            Label("//thirdparty/rules_python/patches:0001-xx.patch"),
        ],
    )
    attrs.update(overrides)
    http_archive(**attrs)
