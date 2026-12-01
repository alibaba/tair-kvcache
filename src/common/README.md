# Common

This directory is reserved for shared cross-component libraries (such as common utilities, protocols, and observability primitives) reused across `src/master`, `src/server`, and `src/client`.

New open-source libraries added under `src/common/` should use the `tair_kvcache` C++ namespace (for example, `tair_kvcache::common`).
