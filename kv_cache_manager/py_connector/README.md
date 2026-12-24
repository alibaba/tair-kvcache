# py_connector

Python-side connectors between serving engines and KVCM:

- `vllm/` — vLLM v1 KV connector (scheduler + worker roles)
- `sglang/` — SGLang hicache storage backend
- `trtllm/` — TensorRT-LLM KV cache connector (example)
- `common/` — engine-agnostic plumbing (manager HTTP client, TP coordinator)
- `kernel/` — Triton gather/scatter kernels
- `test/` — pure-logic unit tests (no GPU / vLLM / pybind needed)

## vLLM state pages and TP coordination

The connector uses vLLM's public `SupportsHMA` interface and per-layer
`KVCacheGroup` specs where available. Uniform single-table attention and MLA
use token-granular transfer. Whole-page plans use dense BLNHC pages and
vLLM's per-group block tables. Aligned hybrid stores publish locations under
token-derived keys with per-block attention and state coverage.

Hybrid state publication requires the engine's boundary-state hand-off, cache
manager block references, and worker completion metadata. The scheduler retains
handed-off pages until the save task takes its own references. Each task releases
its references after all TP ranks settle the write or write admission is canceled.
Engines without those APIs publish attention pages only, so the entries cannot
end a hybrid cache hit. Plans with multiple block tables (including skipped
drafter tables) and whole-page plans require request-level receive failure
reporting for external reads. Older engines can still load token-granular KV
from a single attention or MLA table using block-level failure reporting.

Reserve `coordinator_base_port` for transfer events and `coordinator_query_port`
for TP retirement acknowledgments. The latter defaults to the next port. The
rank-0 worker verifies both bindings at startup. Only rank 0 reports retirement
to vLLM. Peer workers acknowledge their own retirements even when no new engine
step arrives. Upgrade and restart the scheduler and all TP workers together.
Their registration, completion, and drain proof share one process-group
lifetime. Reuse coordinator ports only after the old scheduler and the entire
TP group have exited. Registration uses a single 100 ms transport target per
step. This excludes Manager location requests and
serialization. An unconfirmed ownership transfer fails the step. Do not retry
publication from the scheduler when a worker may already own the session.

The scheduler runs cancellation separately from admission, with four workers
and at most 64 active or queued cancellations. The coordinator accepts up to
256 write sessions and uses four settlement workers. Each unconfirmed rank
has its own shutdown idle window. Progress renews only that rank's window and
cannot authorize page release. Once all ranks drain, the coordinator allows two
seconds for new cleanup requests. The scheduler uses the same budget from the
start of scheduler shutdown. This deadline also applies to requests in a
retry sequence, including leader probes and later POSTs. Cleanup HTTP attempts
and budgeted write publication stop at redirect responses. A cleanup transport
failure leaves background
route refresh to its independent periodic schedule because a queued refresh
wakeup cannot carry the cleanup deadline. Already issued requests keep their
original owner and may take longer. Overflow or expiry leaves unpublished
sessions for Manager timeout handling. Monitor the skipped-session warnings.
A healthy leader cleans up timed-out sessions. Leader loss can strand writing locations and
requires the deployment's garbage collection or administrative recovery.

A failed SDK call may still access staging memory. Only success and explicit
buffer-safe errors permit immediate reuse. Other errors quarantine the entire
batch and keep the pool and client alive until worker exit. Restart workers
after addressing the underlying I/O issue to restore staging capacity.

A device copy or event failure with an unsuccessful fallback stream sync is
fatal to that worker. Staging and cache owners stay live until process exit.
The worker suppresses normal completions and its rank-drained receipt, so the
scheduler retains handed-off pins without a valid drain proof. Confirmed
fallback sync still permits the ordinary failure path.

## vLLM transfer budgets

`location_query_max_age_seconds` limits reuse of a location query answer, from
RPC start. Set `location_reclaim_window_seconds` only when the deployment
can guarantee a minimum validity window for returned locations across its
Manager and storage backends. Check which reclamation paths are covered by
`delay_before_delete_ms` before using that value as the basis for the window.
The connector measures this window from the start of the original RPC and
reserves `sdk_get_timeout_ms` before dispatching a read. Leave the window unset
to retain the existing read behavior. The scheduler skips a hit if it already
knows the remaining time is insufficient. Exhaustion after allocation uses the
engine's receive-failure path and its configured `kv_load_failure_policy`.
Multi-table and whole-page external reads require vLLM's public
`get_transfer_results` hook and `failed_recving`, `finished_recving`, and
`finished_sending` in both `KVConnectorTransferResults` and `KVConnectorOutput`.
If the protocol is unavailable, matching falls back to local computation before
querying the Manager. `force_hybrid_support` is a deprecated compatibility
option and has no effect. The scheduler includes the failure protocol in each
load instruction and every rank validates the entire step before submitting
I/O. A uniform single attention or MLA table uses `invalid_block_ids` and
requires vLLM's block-level failure hook. The legacy `get_finished` callback
raises if the engine sends a request-level failure through it. Whole-page
reads also require the resolved hash and hit alignments to agree with the
Manager block size.

`write_timeout_seconds` is both the requested write lease and the connector's
total write budget, measured conservatively from before `StartWriteCache`.
Positive legacy values above the Manager limit are clamped to 1800 seconds
with a warning. The same effective value applies locally and on the wire.
It covers admission, other requests in the same engine step, metadata delivery,
local staging and transfer queues, SDK PUT, and publication. Admission reserves
the configured `sdk_put_timeout_ms` plus one `request_timeout_seconds` interval
for `FinishWriteCache`. A lease configuration that cannot cover both reserves
skips write admission. An expired or unaffordable lease is canceled before
handoff or settled through the normal rank results after handoff. Rank zero
suppresses publication if the remaining budget is too short after all ranks
report. The Manager client checks the allowance again on each HTTP attempt,
including retries after leader discovery.

The admission checks require a shared Linux monotonic clock between the
scheduler and workers. The SDK timeouts and HTTP timeout are per-client settings.
The connector cannot cancel an in-flight SDK call or turn HTTP connect/read
limits and retries into an end-to-end guarantee. Configure the budgets using the
actual retention and timeout contracts of the deployment. A cleanup request can
still be sent after expiry. The Manager enforces the server-side lease.

Each staging pool logs its effective capacity at startup. Budgeted waits that
expire while waiting for a contiguous run and nonblocking whole-page saves that
cannot reserve a run contribute to a separate per-group counter. A warning logs
its cumulative count at powers of two, along with requested and configured slots.
Capacity depends on read/write overlap and task sizes. Limits apply to each
group on each rank, with room for at least one complete task. Sum the effective
allocation across groups and ranks to size pinned memory.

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
