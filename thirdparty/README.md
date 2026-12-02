# Third-party dependencies

Dependency adapters, patches and vendored sources live under `thirdparty/<name>/`.
Application code depends on their Bazel targets; it does not copy these sources
into a component-specific tree. Downloaded archives remain in the Bazel cache.

A dependency's repository definition records its source revision, checksum and
ordered patch set. The gRPC, bazel-skylib and yalantinglibs definitions already
live alongside their adapters in `repositories.bzl`; remaining definitions are
being migrated from `open_source/deps/` and `open_source/workspace.bzl`.

Use one repository identity for a shared dependency in an embedding build.
Explicit version or patch overrides require rebuilding its public consumers as
well. Separate standalone builds and distinct build configurations may compile
separate artifacts.

The vendored protobuf source and its license are preserved during this directory
migration. Upstream sources are not upgraded as part of moving adapters or
patches. The `six` adapter describes the existing pinned archive used by
protobuf's Python target. The unused Nacos declaration was removed because its
referenced patch and adapter were absent and no target depended on it.
