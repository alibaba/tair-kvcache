# py_connector

Python-side connectors between serving engines and KVCM:

- `vllm/` — vLLM v1 KV connector (scheduler + worker roles)
- `sglang/` — SGLang hicache storage backend
- `trtllm/` — TensorRT-LLM KV cache connector (example)
- `common/` — engine-agnostic plumbing (manager HTTP client, TP coordinator)
- `kernel/` — Triton gather/scatter kernels
- `test/` — pure-logic unit tests (no GPU / vLLM / pybind needed)

## Qwen4 on vLLM nightly

The `feat/vllm-nightly-qwen4` branch targets the per-layer cache API used by
vLLM `0.36.0rc1.dev695+g9b9cdc396`. Main tracks upstream releases (currently
`0.35.0`). Nightly-specific changes will be proposed for main after upstream
release. Older releases such as `0.23` and `0.26` are outside the hybrid
support scope.

### Run from a checkout

Start with a working text-only Qwen4 installation and a compatible KVCM Manager
and storage backend. The connector uses Python and Triton. Install vLLM, Torch,
Triton and the native KVCM client for the target architecture and Python ABI.
For a CPython 3.12 client wheel, use Python 3.12. Check its shared libraries
(including `libaio.so.1` where required) before starting workers. ARM64 GPU
inference and cache readback require validation on the target hardware.

Run the following from the repository root in the engine environment. Keep the
checkout on `PYTHONPATH` for every worker. Check that the printed module path
points to this checkout.

```bash
git switch feat/vllm-nightly-qwen4
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_KV_CACHE_LAYOUT=BLNHC
python -m pip install -r kv_cache_manager/py_connector/vllm/requirements.txt
python -c 'import vllm, kv_cache_manager.py_connector.vllm.v1_connector as c; print(vllm.__version__, c.__file__)'
```

Copy [the sample configuration](vllm/qwen4-nightly.json) to a local file.
Set `manager_uri`, an existing `instance_group` and a fresh `instance_id` for
this model, layout, dtype and tensor parallel size. Reserve the base port and
its successor on rank 0. The Manager must support explicit block keys and
per-block location spec groups. For Mooncake TCP, configure the corresponding
storage backend and verify that the native client can reach it.

```bash
export KVCM_CONFIG="$PWD/qwen4-local.json"
cp -n kv_cache_manager/py_connector/vllm/qwen4-nightly.json "$KVCM_CONFIG"
# Edit the local copy and check both configuration layers before serving.
python - <<'PY'
import json, os
from vllm.config import KVTransferConfig
from kv_cache_manager.py_connector.vllm.config import TairKvCacheConnectorExtraConfig
with open(os.environ["KVCM_CONFIG"]) as f:
    config = KVTransferConfig(**json.load(f))
TairKvCacheConnectorExtraConfig(**config.kv_connector_extra_config)
PY
```

Add these flags to the working `vllm serve` command. Keep hybrid cache
management enabled. Use a single pipeline stage and the built-in transfer
backend. Disable speculative decoding and context parallelism.

```bash
--language-model-only --enable-prefix-caching --no-async-scheduling \
--kv-transfer-config "$(cat "$KVCM_CONFIG")"
```

Confirm the scheduler block size, hit alignment and hash size agree for the
selected model and dtype. Preserve both QSA main and compressed index pages.
A reusable prefix ends at a complete recurrent checkpoint, where the raw-key
ring can be rebuilt. The worker stages source pages before they can be reused,
which can increase step latency. Start with one request and check memory use
before increasing staging slots or concurrency.

For a readback check, write a prompt spanning several blocks and wait for the
write to complete. Restart the engine with the same configuration and storage,
then repeat the prompt. Verify a nonzero `remote_matched_token_num` with zero
`local_matched_token_num` and compare the generated continuation with a cold
run. The sample requests local recomputation if a transfer fails.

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
