"""Pinned 3fs source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_file")

def hf3fs_rpm_aarch64_repository(**overrides):
    attrs = dict(
        name = "hf3fs_rpm_aarch64",
        urls = ["https://github.com/alibaba/tair-kvcache/releases/download/__binary-dependency-0.0.2/libhf3fs_api_shared-1.2.1-1.aarch64.rpm"],
        sha256 = "94c10e4aa3916600b6e2fcb531f137a53ecc38bf7e19662ce09b6bec16ee7462",
    )
    attrs.update(overrides)
    http_file(**attrs)

def hf3fs_rpm_x86_64_repository(**overrides):
    attrs = dict(
        name = "hf3fs_rpm_x86_64",
        urls = ["https://github.com/alibaba/tair-kvcache/releases/download/__binary-dependency-0.0.2/libhf3fs_api_shared-1.2.1-1.x86_64.rpm"],
        sha256 = "48e0b91a8851b1b86d779c6c52dc7336bcc902795ac77558941ba1ba09321e50",
    )
    attrs.update(overrides)
    http_file(**attrs)
