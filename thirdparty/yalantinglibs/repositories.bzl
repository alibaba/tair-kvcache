"""The shared YLT source version; embedding builds may supply explicit patches."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def yalantinglibs_repository(patches = []):
    http_archive(
        name = "yalantinglibs",
        urls = ["https://github.com/alibaba/yalantinglibs/archive/refs/tags/0.5.5.tar.gz"],
        strip_prefix = "yalantinglibs-0.5.5",
        sha256 = "7962579c1414d1ade4fd22316476723d54112c919514bf1e6015a1870e5e68f7",
        patches = patches,
        patch_args = ["-p1"],
        # Preserve source files that do not end in a newline.
        patch_tool = "patch",
    )
