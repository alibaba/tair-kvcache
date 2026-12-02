"""Pinned numactl source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_file")

def numactl_libs_rpm_x86_64_repository(**overrides):
    attrs = dict(
        name = "numactl-libs_rpm_x86_64",
        sha256 = "78c84113dcdca65722d33fd53ddf80289ca6768262e61e228ed093425164c135",
        urls = [
            "https://mirrors.aliyun.com/alinux/2.1903/os/x86_64/Packages/numactl-libs-2.0.9-7.1.al7.x86_64.rpm",
        ],
    )
    attrs.update(overrides)
    http_file(**attrs)

def numactl_devel_rpm_x86_64_repository(**overrides):
    attrs = dict(
        name = "numactl-devel_rpm_x86_64",
        sha256 = "129093692024261b099092600d35b48ee10ad56dd8d940102b370a59ee80055d",
        urls = [
            "https://mirrors.aliyun.com/alinux/2.1903/os/x86_64/Packages/numactl-devel-2.0.9-7.1.al7.x86_64.rpm",
        ],
    )
    attrs.update(overrides)
    http_file(**attrs)

def numactl_libs_rpm_aarch64_repository(**overrides):
    attrs = dict(
        name = "numactl-libs_rpm_aarch64",
        sha256 = "7128e98667be7c74353034a9f3e0ea2c49334a1b9633be068c227d281e9b7b35",
        urls = [
            "https://mirrors.aliyun.com/alinux/2.1903/os/aarch64/Packages/numactl-libs-2.0.12-3.1.al7.aarch64.rpm",
        ],
    )
    attrs.update(overrides)
    http_file(**attrs)

def numactl_devel_rpm_aarch64_repository(**overrides):
    attrs = dict(
        name = "numactl-devel_rpm_aarch64",
        sha256 = "5cc78943b328ec96f4e334733f4e783a86b134cb954ce7ebdf129958c3e3be03",
        urls = [
            "https://mirrors.aliyun.com/alinux/2.1903/os/aarch64/Packages/numactl-devel-2.0.12-3.1.al7.aarch64.rpm",
        ],
    )
    attrs.update(overrides)
    http_file(**attrs)
