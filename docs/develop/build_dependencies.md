# Standalone and custom builds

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

## Building custom features in a separate workspace

The included defaults are sufficient for normal builds and usage. The following
setup is for developers who need custom backends or other extensions. A separate
extension project can pin this repository as a submodule at `core/` and register
it in its own WORKSPACE:

```starlark
local_repository(name = "kv_cache_manager", path = "core")
load("@kv_cache_manager//bazel:build_rules.bzl", "build_rules_dependencies")
build_rules_dependencies()

# Declare any custom dependency selections before public defaults.
load("@kv_cache_manager//bazel:dependencies.bzl", "public_dependencies")
public_dependencies()
```

The extension project also invokes the rule initialization, toolchain and pip setup
stages shown in this repository's WORKSPACE. An external repository's WORKSPACE
is not executed as part of the custom build. Python requirement selection is
an explicit argument to `pip_deps`, owned by the root workspace.

The extension project must also select its build options: Bazel does not load an
external repository's `.bazelrc`. To use the same native DNS resolver as the
standalone build, add this to the extension project's `.bazelrc`:

```text
build --define=grpc_no_ares=true
```

The public dependency recipes do not register c-ares. Omitting this option selects
gRPC's c-ares resolver and requires the extension project to register a compatible
`com_github_cares_cares` repository explicitly.

Public dependency macros preserve an existing repository of the same name.
Register a shared dependency once, using the same repository name for every
consumer, to select one version and patch set in the combined build. Dependency
changes require validation in both the standalone and combined builds.
The same rule applies to vendored repositories and installed SDK configuration:
`public_toolchains()` preserves predeclared configuration repositories such as
`local_config_python`, `local_config_cuda`, `python_abi` and `python_platform`.
Separate workspace builds have separate compilation graphs; sharing a download
cache does not imply shared compiled outputs.

The public workspace selects only public recipes and default implementations.
It does not read parent directories, register extension project repositories, or
load their build files. Existing Python runtime configurations (`py3`, `py310`,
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
| Pre-start launcher hook | `//package:pre_start_hook` |
| Distribution profile | `//bazel:distribution_profile` |

For example, an extension project with `//extensions:process_extension` uses:

```sh
bazelisk build @kv_cache_manager//src/master:main \
  --define=grpc_no_ares=true \
  --@kv_cache_manager//src/master/service:process_extension_impl=//extensions:process_extension
```

This is build-time selection. The public sources do not name the extension project's
repository, load its build rules, or discover its source paths. The concrete
implementation may be called at runtime through the public interface.

For lightweight process-wide hooks that do not need a build-time factory target,
an embedding host may also register callbacks at runtime via
`EnvUtil::SetEnvLookup` (custom environment lookup before falling back to
`std::getenv` when the callback returns `nullptr`; non-null empty strings are
preserved) and `LoggerBroker::SetExternalRouter` (custom embedded client log
routing). Passing `nullptr` restores the standalone defaults. A registered
`ExternalLogRouter` must be immutable and outlive all concurrent log calls (use
static storage duration or quiesce callers after unregistering before
destroying it).

An explicit `sdk_extension_impl` selection is always linked; it does not require
the standalone `ENABLE_TAIR_MEMPOOL` define. Without a selection, the standalone
defaults retain their existing optional-backend configuration.

The default C++ service discovery supports `static://`. Other schemes require
a selected discovery extension; the default extension logs a warning and returns
`nullptr`. A working custom extension is not logged as unsupported.

## Compile-time distribution profile

Downstream distributions that need custom user-facing prefixes or branding can
supply a single JSON file through `//bazel:distribution_profile` without
patching public sources:

```json
{
  "product_name": "ACME",
  "short_name": "acme",
  "config_prefix": "acme",
  "env_prefix": "ACME",
  "default_metrics_prefix": "acme",
  "banner": "",
  "components": {
    "master": {
      "config_prefixes": ["acme.master"],
      "default_metrics_prefix": "acme_master"
    },
    "server": {
      "config_prefixes": ["acme.server"],
      "default_metrics_prefix": "acme_server"
    },
    "client": {
      "config_prefixes": ["acme.client"],
      "default_metrics_prefix": "acme_client"
    }
  }
}
```

Export that JSON file in the downstream workspace and select it once in
`.bazelrc`:

```text
build --@kv_cache_manager//bazel:distribution_profile=//config:distribution_profile.json
```

At build time, `bazel/gen_distribution_profile.py` validates the profile and
generates a single compile-time C++ header (`distribution_profile_generated.h`,
exposing `CommonProfile()`, `MasterProfile()`, `ServerProfile()`, and
`ClientProfile()`):

- Top-level `product_name`, optional `short_name` (defaults to
  `product_name.lower()`), `config_prefix`, `env_prefix`,
  `default_metrics_prefix`, and optional `banner` define product-wide branding
  and shared defaults (used by shared facilities such as `LoggerBroker`
  environment variables, `CrashHandler` headers, CLI usage text, and OS thread
  name prefixes). Omitting `banner` keeps the default ASCII art; setting `""`
  suppresses it.
- `components.{master,server,client}` allows per-role overrides of
  `config_prefixes`, optional `display_config_prefix` (defaults to
  `config_prefixes[0]` and must belong to `config_prefixes`), optional
  `env_prefix` (derived from `config_prefixes[0]` when omitted), optional
  `default_metrics_prefix`, and optional `banner`.
- `config_prefixes` is the complete, non-empty, priority-ordered list of
  accepted config/CLI prefixes for that component (default `["kvcm"]` for
  `master`). When customized (for example `["acme.master"]`), `kvcm.*` is not
  recognized unless `"kvcm"` is explicitly listed.
- `env_prefix` and `config_prefixes` define the active environment variable
  forms (dotted, ES-style `__` escaped uppercase, flat `_` uppercase/lowercase)
  checked in `EnvUtil` and `ServerConfig` after any registered
  `EnvUtil::SetEnvLookup` hook, without implicit fallback to `kvcm` names when
  customized.
- `kv_cache_manager_bin --dump-config` prints the effective prefix-free
  `key=value` settings after resolving config files, `-e` overrides, and
  environment variables under the compiled profile. `start_server.sh` uses
  `--dump-config` directly to locate `service.admin_http_port`, and downstream
  launchers can reuse it for any setting without duplicating parser logic.
- The standalone default `package/etc/default_server_config.conf` retains
  `kvcm.*` keys; downstream distributions whose `config_prefixes` exclude
  `"kvcm"` should supply their own config file (for example via `-c` or
  `pre_start_hook`).
- Existing client SDK configs (`kv_cache_manager/client`) are unchanged;
  `ServerProfile()` and `ClientProfile()` are ready for future `src/server` and
  `src/client` adoption without adding new Bazel flags.

Wire protocol package names, storage keys (Redis/Nacos/RocksDB), and C++
namespaces are intentionally excluded to preserve upgrade and interoperability
compatibility.

## Recording both source revisions

For a custom build, configure both the workspace status command and
`//package/git_commit:embedding_workspace`. The status command records the
revisions; the label tells the history generator where to read the second
checkout. Neither setting discovers or configures the other.

For example, in the extension project's `bazel/workspace_status.sh`:

```sh
#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root/core"
exec bash bazel/workspace_status.sh "$root"
```

Export `WORKSPACE` from that project's root `BUILD` with
`exports_files(["WORKSPACE"])`, then configure its `.bazelrc`:

```text
build --workspace_status_command="bash bazel/workspace_status.sh"
build --@kv_cache_manager//package/git_commit:embedding_workspace=//:WORKSPACE
```

This records the public checkout in `STABLE_GIT_*` and the extension project in
`STABLE_STUB_GIT_*`. Standalone builds need neither custom setting; the second
revision is `unknown`. See [Version stamping](version_stamping.md) for details.

## Optional gRPC dependencies

The gRPC dependency-label patch preserves upstream mappings such as `@upb` and
`@io_opencensus_cpp`. The default C++ targets do not select these optional code
paths, so the public WORKSPACE does not register those repositories. Enabling a
target that uses them also requires explicit, compatible dependency recipes and
validation of that target.

Connector wheels collect HF3FS runtime libraries from their C++ target into
`kv_cache_manager/client/pybind/hf3fs.libs` when `ENABLE_HF3FS=true`. The Python
extension uses a relative RPATH to that directory; CUDA and NUMA libraries remain
system dependencies. To check
both wheel archives from the extension project, use its accelerator configuration
with `bazelisk test @kv_cache_manager//kv_cache_manager/py_connector/test:wheel_contents_test`.
Run the same target without the HF3FS define to check the disabled configuration.
Python proto generation can be checked in either repository layout by building
`@kv_cache_manager//src/master/protocol/protobuf:meta_service_py`, with and without
`--experimental_sibling_repository_layout`.

## Source compatibility

Existing C++ namespaces, public class names and source directories are unchanged.
An embedding product owns any facade or naming adapter. Extension interfaces
use the existing `kv_cache_manager` types.
