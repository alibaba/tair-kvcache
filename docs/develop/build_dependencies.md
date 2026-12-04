# Build dependencies and embedding

This repository builds independently with Bazel 6.4.0 and WORKSPACE. The version
is pinned in `.bazelversion`; dependency recipes pin source versions, download
checksums and patches. This change does not migrate the build to Bzlmod.

For a standalone Linux build, run from the repository root:

```sh
bazelisk build //src/master:main
```

`open_source/deps/` holds public dependency recipes, `3rdparty/` holds build
adaptations and vendored sources, and `patches/` holds dependency patches.
`bazel/` provides shared build macros. Optional accelerator configurations still
require their corresponding installed SDKs.

## Using this repository from another workspace

A consumer may pin this repository as a submodule at `core/` and register it in
its own WORKSPACE:

```starlark
local_repository(name = "kv_cache_manager", path = "core")
load("@kv_cache_manager//bazel:build_rules.bzl", "build_rules_dependencies")
build_rules_dependencies()

# Declare any consumer-specific dependency selections before public defaults.
load("@kv_cache_manager//bazel:dependencies.bzl", "public_dependencies")
public_dependencies()
```

The consumer also invokes the rule initialization, toolchain and pip setup
stages shown in this repository's WORKSPACE. An external repository's WORKSPACE
is not executed as part of the consumer's build. Python requirement selection is
an explicit argument to `pip_deps`, owned by the root workspace.

Public dependency macros preserve an existing repository of the same name.
Register a shared dependency once, using the same repository name for every
consumer, to select one version and patch set in the combined build. Dependency
changes require validation in both the standalone and combined builds.
Separate workspace builds have separate compilation graphs; sharing a download
cache does not imply shared compiled outputs.

The public workspace selects only public recipes and default implementations.
It does not read parent directories, register consumer repositories, or load
consumer build files. Existing Python runtime configurations (`py3`, `py310`,
`py311`, `py312`) continue to select an installed interpreter.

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
