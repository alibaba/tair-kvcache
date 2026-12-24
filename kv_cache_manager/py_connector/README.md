# py_connector

Python-side connectors between serving engines and KVCM:

- `vllm/` — vLLM v1 KV connector (scheduler + worker roles)
- `sglang/` — SGLang hicache storage backend
- `trtllm/` — TensorRT-LLM KV cache connector (example)
- `common/` — engine-agnostic plumbing (manager HTTP client, TP coordinator)
- `kernel/` — Triton gather/scatter kernels
- `test/` — pure-logic unit tests (no GPU / vLLM / pybind needed)

## Supported vLLM versions

The main branch tracks upstream releases and currently targets vLLM `0.35.0`.
Hybrid offload requires a release with `bind_kv_cache_manager`,
`get_transfer_results` and the boundary state hand-off. Compatibility with
older versions such as `0.23` and `0.26` is not guaranteed. Nightly-only
changes live on `feat/vllm-nightly-qwen4` and will be proposed for main
after the corresponding upstream release.

## vLLM state pages and TP coordination

Hybrid state publication requires the engine's boundary-state hand-off, cache
manager block references, and worker completion metadata. The scheduler retains
handed-off pages until the save task takes its own references. Each task releases
its references after all TP ranks settle the write or write admission is canceled.
Engines without those APIs publish attention pages only, so the entries cannot
end a hybrid cache hit. Engines with request-level receive failures report a
failed hybrid prefix as a request instead of sending group-local block IDs.

Reserve `coordinator_base_port` for transfer events and `coordinator_query_port`
for TP retirement acknowledgments. The latter defaults to the next port. If the
event port is 65535, set a distinct query port explicitly. The
rank-0 worker verifies both bindings at startup. Only rank 0 reports retirement
to vLLM. Peer workers acknowledge their own retirements even when no new engine
step arrives.

## Static checks (ruff + ty)

All Python under this directory is gated by three checks, configured in
`ruff.toml` / `ty.toml` next to this file. Run them manually from here:

```bash
cd kv_cache_manager/py_connector
ruff check .            # lint: ANN (annotations) + F (pyflakes)
ruff format --check .   # formatting
ty check                # type checking
```

Install the tools any way you like, e.g. `uv tool install ruff ty` or
`pip install ruff ty`. Both are dev-only tools and intentionally absent
from every runtime dependency list (`BUILD` / `requirements.txt`).

### Type environment

`ty` resolves third-party imports against the Python environment it
discovers: a virtualenv named `.venv` in this directory or any parent
(typically the repository root; it is git-ignored). Build one containing
the engine you work on, e.g. for the vLLM connector:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python 'vllm==0.26.0' requests orjson pydantic
```

Extra packages per subpackage (install `--no-deps` to keep the pinned
vLLM intact):

- `sglang/` needs `sglang`. The connector targets sglang v0.5.10 ~ v0.5.19.
  Sidecar pools are stacked through sglang's per-pool
  `register_mem_host_pool_v2` hook on every supported version (since v0.5.19
  the v1 hook carries only the KV anchor); the type environment for `ty check`
  is built with that same 0.5.19 release (`--no-deps` avoids it resolving its
  own vLLM pin). DeepSeek-V4 compressed KV pools are out of scope: their KV
  anchor is a tensorless `LogicalHostPool`, so the connector reports it once
  and degrades every storage call of that instance to a miss.
- `trtllm/` has no pip-installable source distribution: copy the
  `tensorrt_llm` package of a TensorRT-LLM checkout (v1.2.x) into the
  same site-packages
  (`cp -r <TensorRT-LLM>/tensorrt_llm .venv/lib/python3.12/site-packages/`).

A few imports cannot be resolved statically and carry inline
`# ty: ignore[unresolved-import]` comments where that is permanent:

- compiled modules without stubs: `kvcm_py_client` (pybind11) and
  `tensorrt_llm.bindings`;
- `_version_info`, generated into the wheel at build time (bazel
  `version_info_py`), absent from a source checkout;
- version-compatibility branches for older vLLM (0.22 / 0.23 era) and
  older SGLang releases (metrics module, host pool module layout).

### pre-commit (optional)

`.pre-commit-config.yaml` at the repository root defines local hooks that
run the three checks over `kv_cache_manager/py_connector/` only. The
hooks are `language: system`: when `ruff` / `ty` are not on PATH they
exit 0 silently, and without `pre-commit` itself nothing runs at all.

```bash
pip install pre-commit   # or: uv tool install pre-commit
pre-commit install       # opt in
```
