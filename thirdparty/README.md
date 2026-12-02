# Third-party dependencies

Dependency adapters, patches and vendored sources live under `thirdparty/<name>/`.
Application code depends on their Bazel targets; it does not copy these sources
into a component-specific tree. Downloaded archives remain in the Bazel cache.

A dependency's repository definition records its source revision, checksum and
ordered patch set. Archive and Git snapshot definitions live alongside their adapters in
`repositories.bzl`. `bazel/repositories/` retains only initialization order and
legacy WORKSPACE bindings; local vendored repository mappings remain in the
workspace setup until the module migration.

Use one repository identity for a shared dependency in an embedding build.
The recipe functions accept explicit keyword overrides for embedding mirrors
and adapters. Keep the default source hash when only changing a mirror URL.
Version or patch overrides require rebuilding public consumers as well. Separate standalone builds and distinct build configurations may compile
separate artifacts.

The vendored protobuf source and its license are preserved during this directory
migration. Upstream sources are not upgraded as part of moving adapters or
patches. The `six` adapter describes the existing pinned archive used by
protobuf's Python target. The unused Nacos declaration was removed because its
referenced patch and adapter were absent and no target depended on it.
