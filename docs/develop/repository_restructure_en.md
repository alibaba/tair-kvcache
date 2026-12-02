# Repository Multi-Component Restructure and Migration Guide

> [中文版本](repository_restructure.md)

This restructure upgrades `alibaba/tair-kvcache` from a single-component `kv_cache_manager` repository into a multi-component **Tair KVCache** workspace (`src/master`, `src/common`, `src/server`, `src/client`), while decoupling third-party dependencies and extension injection. The existing open-source scope and public service/client APIs remain unchanged; this change focuses strictly on directory layout and build-extension decoupling.

---

## 1. Motivation

Previously, `kv_cache_manager/` lived directly at the repository root and mixed global metadata service (Master) code with client SDKs and engine connectors. As Tair KVCache evolves into a full distributed KVCache system spanning shared libraries, Master, storage Server, and unified Client:

1. **Multi-component layering was missing**: top-level directories for shared `common`, `server`, and `client` components were not yet established.
2. **Build extension coupling**: switching between default open-source stubs and external extensions previously relied on toggling a tracked symlink inside the repository, which easily left working trees dirty and coupled dependency mirrors with code extensions.

This restructure flattens the Master components directly under `src/master/` in one step (avoiding a second move later), while keeping client SDKs and Python connectors under `kv_cache_manager/` until the future `src/client/` migration so downstream RPMs and Python wheels remain 100% compatible.

---

## 2. Summary of Changes

### 1. Multi-Component Directory Layout under `src/`

| Before | After | Notes |
| --- | --- | --- |
| `kv_cache_manager/{BUILD,main.cpp,common,config,data_storage,event,manager,meta,metrics,optimizer,protocol,service}` | `src/master/...` | Flattened directly into `src/master/` via `git mv` to preserve full Git history; C++ includes updated to `#include "src/master/..."` with no `strip_include_prefix` or `-iquote` shims required |
| `kv_cache_manager/{client,client_java,manager_client,py_connector}` | `kv_cache_manager/{client,client_java,manager_client,py_connector}` *(unchanged for now)* | Kept in place to avoid moving client packages twice and to preserve full downstream compatibility for `import kv_cache_manager.*` wheels and client RPMs; will migrate to `src/client/` in a dedicated follow-up |
| *(none)* | `src/common/` | Reserved for shared cross-component libraries (utilities, protocols, observability) |
| *(none)* | `src/server/` | Reserved for the distributed cache storage server to be open-sourced |
| *(none)* | `src/client/` | Reserved for the unified cache client |
| `open_source/kv_cache_manager/` | `open_source/src/{master,common,client}/` | Default open-source stubs aligned with the `src/` layout |

### 2. Explicit Build Assembly and Dependency Entry Points

The public repository builds independently. An embedding workspace references one
checkout through a local repository and assembles its complete build graph from
its own root. Public `.bazelrc` does not import parent configuration, and source
directories are no longer replaced through an overlay.

| Location | Responsibility |
| --- | --- |
| `WORKSPACE`, `bazel/workspace*.bzl` | Current dependency and toolchain initialization |
| `thirdparty/<library>/` | Adapters, patches, provenance and required vendored sources; consolidated libraries use a colocated `repositories.bzl` |
| `bazel/repositories/` | Remaining Git/HTTP declarations awaiting per-library extraction |
| `bazel/python/` | Public Python requirements and lock file |
| `package/kvcm_ops/requirements.txt` | Package-owned runtime requirements, independent of an embedding dependency directory |
| `open_source/src/` | Default extension implementations in the same Bazel repository as the public sources |

Public interfaces and build settings select storage, process lifecycle, Client
SDK and service discovery implementations. Embedding builds bind their own
implementations while reusing the public Master entry point and startup flow.
They do not replace source directories or same-named stub classes.

Shared WORKSPACE initialization accepts an explicit `pip_setup` function. A
standalone build uses its public lock file; an embedding workspace can supply its
Python resolution settings. Shared C++ dependencies need one repository identity
and validation of all consumers against the chosen version and patches.

The old `@tair_kvcache_deps` / `@tair_kvcache_ext` overlay entry points and automatic
parent imports have been retired from the public build. Embedding configuration
must migrate with them. Bzlmod migration is still pending; the current WORKSPACE
entry point is not evidence of a completed MODULE migration.

### 3. CI and Documentation Alignment

- `.github/workflows/` and `.github/CODEOWNERS` have been updated to cover both `src/master/` and `kv_cache_manager/`.
- `README.md`, `README_zh.md`, `docs/`, `package/`, `tools/`, and `integration_test/` build targets and paths have been updated.

---

## 3. Developer Impact and Compatibility

### 1. What Stays Compatible

- **Service APIs & protocols**: MetaService, AdminService, and DebugService RPC/HTTP contracts (`kv_cache_manager.proto.*`) and configuration semantics are unchanged.
- **C++ namespaces**: `namespace tair_kvcache` is the target unified namespace (adopted directly by new components under `src/common/`, `src/server/`, and `src/client/`; existing Master code temporarily stays in `namespace kv_cache_manager` during this restructure and will be migrated to `namespace tair_kvcache` in a dedicated follow-up).
- **C++ Client RPM & Python wheels**:
  - `kv-cache-manager-client` RPM continues to install public headers under `include/kv_cache_manager/*.h`;
  - `kvcm_vllm_connector`, `kvcm_sglang_connector`, `tair-kvcache-manager-client`, and `kvcm_py_client` wheels retain their existing `import kv_cache_manager.*` package names and public APIs.

### 2. Command & Include Changes (Before → After)

| Task | Before | After |
| --- | --- | --- |
| Master C++ includes | `#include "kv_cache_manager/manager/..."` | `#include "src/master/manager/..."` |
| Client C++ includes | `#include "kv_cache_manager/client/..."` | `#include "kv_cache_manager/client/..."` *(unchanged)* |
| Build Master binary | `bazelisk build //kv_cache_manager:main` | `bazelisk build //src/master:main` |
| Build all Master targets | `bazelisk build //kv_cache_manager/...` | `bazelisk build //src/master/...` |
| Run all unit tests | `bazelisk test //kv_cache_manager/...` | `bazelisk test //src/master/... //kv_cache_manager/...` |
| Build Python client / connector wheels | `bazelisk build //kv_cache_manager/manager_client:...` | `bazelisk build //kv_cache_manager/manager_client:...` *(unchanged)* |
| In-repo Python protobuf / optimizer imports | `from kv_cache_manager.protocol.protobuf import ...` | `from src.master.protocol.protobuf import ...` |

### 3. Updating In-Flight Branches / PRs

Because the directory relocation is isolated in a pure `git mv` commit, Git automatically follows renames for most modified files:

```bash
git fetch origin
git rebase origin/main
```

- **Modified Master files**: Git will typically transplant edits from `kv_cache_manager/{service,manager,meta,...}` to `src/master/{service,manager,meta,...}` automatically; update any newly added `#include "kv_cache_manager/<master_subdir>/..."` lines to `#include "src/master/<master_subdir>/..."`.
- **Newly added Master files**: move any new files created under old Master directories to `src/master/...` and update their `BUILD` labels.
- **Client / `py_connector` / `manager_client` files**: remain under `kv_cache_manager/`; only update references to Master `common`/`protocol` headers or Bazel targets to `src/master/...`.

---

## 4. Quick Verification Commands

```bash
# Build all public Master and Client/Connector targets
bazelisk build //src/master/... //kv_cache_manager/...

# Run core unit tests
bazelisk test \
  //src/master/metrics/test:MetricsRegistryTest \
  //src/master/metrics/test:MetricsReporterFactoryTest \
  //kv_cache_manager/manager_client:all \
  //kv_cache_manager/py_connector/test:test_service_discovery_factory
```
