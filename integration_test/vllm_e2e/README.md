# vLLM <-> KVCM End-to-End KV Cache Verification

End-to-end integration tests for the KVCM vLLM connector
(`kv_cache_manager/py_connector/vllm`). Each test starts a real KVCM manager
(local-file storage backend) and a real vLLM OpenAI server, drives prompts
through the OpenAI API and verifies that the KV cache data saved to / loaded
from KVCM is correct.

Requires a compatible vLLM build and one GPU per TP rank. Full-attention coverage includes
vLLM 0.22.1, 0.23.0 and 0.26.0. Hybrid round trips require a build with
`KVConnectorBlockState.boundary_state_offloads`, block ID references via the
scheduler's `KVCacheManager`, worker completion metadata, and request-level
asynchronous load failure reporting. Older engines can publish attention
pages. Models with multiple block tables require request-level reporting for
external reads, including reads of previously published state-complete entries.

## Round-trip checks

The connector translates between three block spaces per `kv_cache_group`:

```
KVCM manager block idx  ->  global token idx  ->  group logical block
    (step 1, connector-only)     (step 2/3, shared with vLLM)
```

A bug in step 1 is *symmetric*: save gathers from the wrong slots and load
scatters back to the same wrong slots, so a transport round trip alone cannot
detect it. The test breaks the symmetry with `VerifyingConnector`
(`test_connector.py`), a subclass of the production connector that
independently captures KV data from vLLM's paged cache using only vLLM's own
block-table mapping:

1. **Phase 1** — fresh prompts: prefill -> connector saves to KVCM. The saved
   token ranges are captured from the paged cache (**reference** captures).
2. **Phase 2** — same prompts + suffix: connector reports an external match and
   loads from KVCM. The loaded blocks are captured (**loaded** captures).
3. The driver (`e2e_lib.py`) matches loaded captures against references by
   token content and compares per layer, requiring bit-exact equality for the
   captured pages. The hybrid failure scenario below uses different checks.

## Model coverage

The same test targets run against either model kind, selected by
`KVCM_E2E_MODEL`:

| Kind | Example | Groups | Orchestration |
|---|---|---|---|
| Full attention | Qwen2.5-7B-Instruct | 1 `FullAttentionSpec` | prefix caching off, one server for both phases |
| MLA | GLM-4.7-Flash | 1 `MLAAttentionSpec` | same as full attention (the latent cache is token-granular: one vector per token instead of K+V; auto-selected MLA attention backend instead of the forced FLASH_ATTN) |
| Hybrid | Qwen3.5-4B | 3 `MambaSpec` + 1 `FullAttentionSpec` | prefix caching on (`mamba_cache_mode="align"`), server restarted between phases so phase 2 loads from KVCM instead of the local prefix cache |

Hybrid specifics verified:

* Per-group location specs (`tp{rank}_g{group}`) and per-group block tables.
* Attention groups: token-granular gather/scatter through the Triton kernel.
* For Mamba and linear groups, a manager block's ending boundary must coincide
  with the end of the state slot. Save captures use the exact hand-off page
  selected for that boundary and omit missing state pages.

## Scenarios

| Test | TP | Prompts | Notes |
|---|---|---|---|
| `test_basic` | 1 | 1 | Minimal save -> load round trip |
| `test_concurrent` | 1 | 4 | Concurrent requests: ReqState tracking, per-request block attribution |
| `test_tp` | 2 | 2 | TP coordination; for full-attention models also `preferred_block_size=32` != vLLM block size (16), forcing real cross-block translation |
| `test_partial_hit` | 1 | 1 | Phase 2 extends the prompt mid-block: partial external hit |
| `test_full_hit` | 1 | 1 | Phase 2 resends the identical prompt: full-prompt hit is capped so >= 1 token is recomputed |
| `test_prefill_only` | 1 | 2 | A max_tokens=1 request on an otherwise idle engine (a PD prefill node) must still commit all its blocks: its last save session arrives on a step with no forward pass |
| `test_multi_turn` | 1 | 1 | Growing conversation: each turn loads the previous turns' blocks and saves new ones |
| `test_cross_request_prefix` | 1 | 2 | Request B is a strict token prefix of saved request A, ending inside one of A's blocks. Hybrid: B's match must be truncated to the last block whose recurrent state was really materialized, and B's output must be token-identical to a no-cache reference |
| `test_load_failure` | 1 | 1 per policy | Delete storage files between phases. Verify surviving KV for single-table models. On engines supporting hybrid recovery, verify request-scoped `fail` and full `recompute` against a cold reference. |
| `test_mutation` | 1 | 1 | Meta-test: injected off-by-one in the slot translation must make verification FAIL (proves the harness is not vacuous) |

## Running

These targets are tagged `manual`: they need a GPU machine with a prepared
vLLM venv and a local model, so `bazelisk test //integration_test/...` skips
them and they must be requested explicitly (see below).

Build prerequisites (from the repo root):

```bash
bazelisk build //src/master:kv_cache_manager_bin \
  //kv_cache_manager/client/pybind:kvcm_py_client_lib_wheel \
  //kv_cache_manager/py_connector/vllm:kvcm_vllm_connector_wheel \
  --per_file_copt='external/jsoncpp_git/.*@-Wno-error'
```

Install both wheels into the vLLM venv (rename them first: the Bazel output
name contains unstamped `{STABLE_*}` template variables; read the real version
from the wheel's `METADATA`).

Run (tagged `exclusive`, so they execute serially):

```bash
bazelisk test //integration_test/vllm_e2e:e2e_tests \
  --cache_test_results=no --test_output=errors \
  --test_env=KVCM_E2E_PYTHON=/path/to/vllm-venv/bin/python \
  --test_env=KVCM_E2E_MODEL=/path/to/model \
  --per_file_copt='external/jsoncpp_git/.*@-Wno-error'
```

### Hybrid failure scenario requirements

Use a dedicated scratch directory and a disposable local-file Manager. This
scenario deletes test files. Run from the repository root after the build above
with a release that exposes request-level receive failures, such as vLLM 0.35.0.
Use a hybrid model available in that release, such as Qwen3.5-4B.

```bash
KVCM_E2E_MODEL=/path/to/Qwen3.5-4B \
KVCM_E2E_PYTHON=/path/to/vllm-venv/bin/python \
VLLM_KV_CACHE_LAYOUT=BLNHC PYTHONHASHSEED=0 \
KVCM_E2E_VLLM_ARGS='{"max-model-len":16384,"max-num-seqs":8,"no-async-scheduling":null,"enforce-eager":null}' \
PYTHONPATH=integration_test/vllm_e2e \
/path/to/vllm-venv/bin/python -m unittest test_load_failure.TestLoadFailure
```

The harness enables hybrid prefix caching and passes the same model settings
to the cold reference. Set `KVCM_E2E_TP` for a multi-rank run. An optional
`KVCM_E2E_EXPECT_PLAN` checks five comma-separated values using the public
cache configuration and the Manager registration. The values are block size,
hash block size, cache-hit alignment, transfer-group count, and TP size.

For one spec and request, require a successful SDK read of a retained head
block and a failed SDK call for a removed tail block. Correlate these with the
scheduler receipt and terminal outcome. Recompute must start at zero and
reproduce the cold output tokens. Running
`test_load_failure.TestHybridOutcomeAssertions` checks the offline assertions
only. Live fault coverage requires the separate GPU command above.

## Environment variables

All environment variables used by the e2e harness:

| Variable | Required | Meaning |
|---|---|---|
| `KVCM_E2E_MODEL` | yes | Path to a local HF model directory (`config.json` + weights). Full-attention coverage needs a plain attention model (e.g. Qwen2.5-7B-Instruct); MLA coverage needs an MLA model (e.g. GLM-4.7-Flash); hybrid coverage needs a mamba/linear + attention model (e.g. Qwen3.5-4B). Both kinds are auto-detected from `config.json`. |
| `KVCM_E2E_PYTHON` | yes | Python interpreter of a venv with vLLM (any supported version, see above) and both KVCM wheels (`kvcm_py_client`, `kvcm_vllm_connector`) installed. |
| `KVCM_E2E_TP` | no | Overrides every scenario's tensor-parallel size (default 1). For models whose (quantized) weights do not fit a single GPU, e.g. GLM-4.7-Flash fp8 on 24 GB cards, set this to 2; `test_tp` then adds no new topology and can be skipped. |
| `KVCM_E2E_VLLM_ARGS` | no | JSON dict of extra vLLM CLI flags for the spawned server (keys without `--`), e.g. `{"quantization": "fp8"}`. Wins over per-scenario defaults. |
| `KVCM_E2E_CAPTURE_DIR` | internal | Set by the driver for the vLLM subprocess; tells `VerifyingConnector` where to write `.pt` captures. Do not set manually. |

The driver also sets vLLM knobs for the spawned server (`VLLM_KV_CACHE_LAYOUT=NHD`,
`VLLM_ATTENTION_BACKEND=FLASH_ATTN`, `VLLM_USE_FLASHINFER_SAMPLER=0`,
`FLASHINFER_DISABLE_VERSION_CHECK=1`) via `env.setdefault`, so a value you
export yourself wins. MLA models are exempt from the `VLLM_ATTENTION_BACKEND`
default (FLASH_ATTN has no MLA implementation; vLLM auto-selects an MLA
backend -- every one of them registers the same 3-D latent cache layout).

## Debugging

Bazel's `test.log` only shows the driver's view (e.g. HTTP 500). The real
tracebacks live in the scenario workdir under `$TEST_TMPDIR`:

```
<TEST_TMPDIR>/kvcm_vllm_e2e/<scenario>/
  manager/manager.stdout|stderr     # KVCM manager
  vllm/vllm*.stdout|stderr          # vLLM (EngineCore tracebacks are here)
  captures/{ref|loaded}_tp{rank}_{token_hash}.pt
```
