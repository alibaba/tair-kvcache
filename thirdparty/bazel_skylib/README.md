# bazel_skylib

Source: [bazelbuild/bazel-skylib 1.0.2](https://github.com/bazelbuild/bazel-skylib/releases/tag/1.0.2).
License: Apache-2.0. The downloaded archive contains the upstream license.

`repositories.bzl` owns the version, checksum, patch and repository identity.
An embedding build may prepend mirrors for the same archive; it does not redefine
the library. Sources are downloaded into Bazel's repository cache.

`platforms.patch` preserves the existing platform-label adaptation without a
host-specific `sed` command. The effective dependency remains 1.0.2; the obsolete
bootstrap declaration of 1.0.3 has been removed.
