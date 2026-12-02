"""Pinned hedron_compile_commands source declarations shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def hedron_compile_commands_repository(**overrides):
    attrs = dict(
        # Hedron's Compile Commands Extractor for Bazel
        name = "hedron_compile_commands",
        patches = [
            Label("//thirdparty/hedron_compile_commands:support_cppm_file.patch"),
        ],
        sha256 = "658122cfb1f25be76ea212b00f5eb047d8e2adc8bcf923b918461f2b1e37cdf2",
        strip_prefix = "bazel-compile-commands-extractor-4f28899228fb3ad0126897876f147ca15026151e",
        urls = [
            "https://github.com/hedronvision/bazel-compile-commands-extractor/archive/4f28899228fb3ad0126897876f147ca15026151e.tar.gz",
        ],
    )
    attrs.update(overrides)
    http_archive(**attrs)
