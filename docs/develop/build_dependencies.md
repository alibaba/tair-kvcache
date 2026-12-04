# Build dependencies and embedding

This repository is an independent Bazel module named `kv_cache_manager`. Use the
Bazel version in `.bazelversion`; `MODULE.bazel` declares the build rules and
repository extensions, and `MODULE.bazel.lock` records their resolution.

For a standalone Linux build, run from the repository root:

```sh
bazelisk build //src/master:main
```

`open_source/deps/` retains the pinned repository recipes; `3rdparty/` holds
build adaptations and vendored sources, and `patches/` retains existing patches. Shared build rules belong in
`bazel/`. The default build uses public dependencies and public implementations;
it does not require an embedding repository or a parent-directory configuration.
Optional accelerator configurations still require their corresponding SDKs.

## Using the module from another repository

A consumer can pin this repository as a submodule at `core/` and register it in
the consumer's `MODULE.bazel`:

```starlark
bazel_dep(name = "kv_cache_manager", version = "0.0.0")
local_path_override(module_name = "kv_cache_manager", path = "core")
```

The consumer owns this override and its own dependency resolution. A module's
root-only overrides are not inherited by consumers. If a consumer needs the
same third-party libraries, it should use the same module extension and repository
identities. Changes to a shared library's version or patches must be checked
against both the standalone build and the combined build.

## Selecting extensions

Public interfaces are separate targets from the implementations and their callers.
Factories have public defaults; the embedding root can select another target via
a label flag. The selected target depends on the interface and its own libraries.
The embedding root supplies its own compiler configuration and final linkage.

| Capability | Public label flag |
| --- | --- |
| Storage backend factory | `//src/master/data_storage:backend_factory` |
| Process lifecycle | `//src/master/service:process_extension_impl` |
| Client SDK extension | `//kv_cache_manager/client/src/internal/sdk:sdk_extension_impl` |
| Service discovery | `//src/master/common:service_discovery_extension_impl` |
| Metrics reporter | `//src/master/metrics:reporter_extension` |

For example, a consumer with `//extensions:process_extension` uses:

```sh
bazelisk build @kv_cache_manager//src/master:main \
  --@kv_cache_manager//src/master/service:process_extension_impl=//extensions:process_extension
```

This is build-time selection. The public sources do not name the consumer's
repository, load its build rules, or discover its source paths. The concrete
implementation may be called at runtime through the public interface.

An explicit `sdk_extension_impl` selection is always linked; it does not require
the standalone `ENABLE_TAIR_MEMPOOL` define. Without a selection, the standalone
defaults retain their existing optional-backend configuration.

## Source compatibility

Existing C++ namespaces, public class names and source directories are unchanged.
An embedding product owns any facade or naming adapter. Extension interfaces
use the existing `kv_cache_manager` types.
