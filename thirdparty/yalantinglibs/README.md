# yalantinglibs

Upstream: https://github.com/alibaba/yalantinglibs, release `0.5.5`.
The archive checksum and Bazel repository identity (`@yalantinglibs`) are fixed
in `repositories.bzl`. The archive contains the upstream Apache-2.0 license.

Standalone builds use the unmodified upstream release. An embedding workspace
can pass an explicit ordered patch list to the same recipe; all consumers of
`@yalantinglibs` in that build then use the selected source and patches.
