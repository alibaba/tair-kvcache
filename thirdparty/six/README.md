# six

The legacy protobuf Python target requires `@six_archive//:six`.
`repositories.bzl` preserves version 1.10.0 and its original SHA-256, using the
HTTPS source archive hosted by PyPI. `six.BUILD` exposes the archive's root
`six.py`; the upstream license remains in the downloaded archive.
