# gRPC

Pinned upstream commit: `109c570727c3089fef655edcdd0dd02cc5958010`.
The archive checksum, repository identity (`@grpc`) and ordered patch list live
in `repositories.bzl`. The upstream license is included in the downloaded source.

Both standalone and embedding workspaces call this definition. The four dispatch
patches previously duplicated by an embedding build are identical to the public
patches and are now maintained here once. This changes dependency acquisition
from a Git mirror to the existing public archive without upgrading the source
commit or changing the patch contents.
