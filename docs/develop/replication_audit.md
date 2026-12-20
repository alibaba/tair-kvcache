# Storage node replacement replication diagnostics

Set `kvcm.replication_audit.enabled=true` in the KVCM process environment **before**
replacement, then restart the process. `kvcm_replication_audit_enabled` is accepted as a
fallback spelling. The switch is read once per process and defaults to false. Retain the
KVCM logs from before draining through the post-exit read window. INFO logging must be
enabled; when it is not, no record is constructed at all.

Read selection prefers readable PACE replicas on non-draining providers. Only when
no such replica is eligible does it fall back to a readable draining replica.
Storage weights still apply within the selected group; draining status does not
make a replica invalid or eligible for metadata pruning. When locations contribute
different specs, duplicate spec names prefer a non-draining provider, while
specs available only on a draining provider remain readable. Both ordinary and
backend-specific location queries use this preference. Classification uses cached
Meta node state, so refresh delay and already-issued URIs can still allow reads
from the old provider. A nonzero drain deadline (including unknown deadline `-1`)
marks a draining provider; deadline expiration alone does not prove unreachability.

These are unsampled, per-block diagnostic records and can be high volume. Bound the scope
with `kvcm.replication_audit.instances` (fallback `kvcm_replication_audit_instances`), a
comma-separated instance list; empty means every instance. Filtering is preferable to
sampling here: this stream is joined on `(instance_id, block_key)`, and a sampled-out block
is indistinguishable from a block that was never replicated. Filtered-out instances skip
record construction entirely. Disable the switch after the experiment.

Each `replication_audit ` log line contains a JSON object. `block_key` and `address` are
strings, preserving 64-bit precision. URI userinfo and unrecognized query parameters
are omitted. Address identity includes storage, node, media/range, offset and time;
an address can be reused, so do not correlate on address alone.

| Event | Meaning |
| --- | --- |
| `replica_candidate` | A draining source was observed; includes source location/specs, deadline and enqueue result. |
| `replica_skipped` | Includes the block and source addresses rejected by the concurrency limit or remaining-window guard. |
| `replica_submit_rejected` | Other replica submission errors; join with the candidate by instance and block. |
| `copy_mapping` | Allocated source-to-destination address pairs (`address_pairs`) and both location IDs. This does **not** establish copy acceptance or completion. |
| `copy_submitted` | Copy accepted by the executor; destination is not yet proven usable. |
| `copy_completed` | Copy succeeded, destination became SERVING, and metadata synchronization succeeded. |
| `copy_failed` / `copy_rejected` | Terminal failure or pre-acceptance rejection, with reason and location IDs. A failure reason may describe an uncertain outcome; it is not proof that physical data is absent. |
| `lookup_result` | Diagnostic result from `GetCacheLocationsByBackend`, before asynchronous pruning: final selected locations, original candidates and exact URIs for which MightExist returned false. |

For `lookup_result`, `result=miss` means no location was selected for this **key**
under the requested backend/spec selection. It is not the final Prefill request
hit rate or a transfer-client read failure. `hit_with_unavailable_location` means
a missing/unknown candidate coexisted with a selected alternative; count it as a
metadata lookup hit. `storage_probe=unknown` must not be treated as confirmed
missing. `might_exist` is the backend's optimistic existence result, not proof of
a successful physical read. Masked keys are not queried or logged as misses.

To investigate a post-exit miss:

1. Join on `(instance_id, block_key)` and the experiment time window.
2. Inspect `confirmed_missing_uris` rather than assuming every spec in a missing
   multi-spec location is unavailable. Inspect the selected alternative locations.
3. Join each `copy_mapping` with its terminal record using both location IDs as
   well as the instance and block. Compare the missing address with both source and
   destination address pairs; do not mistake an obsolete source address for a failed replica.
4. If the key is now `metadata_result=no_entry`, use the earlier mapping to recover
   its former addresses. A current metadata miss cannot reconstruct a pruned address itself.
5. Check `replica_skipped` and enqueue rejection records. Absence of a completion
   record is **unknown**, not proof of no replication: logs may be incomplete, the
   switch may have been disabled, or the copy may still be in flight.

Example extraction from retained files:

```sh
rg --no-filename 'replication_audit ' kv_cache_manager.log* |
  sed 's/^.*replication_audit //' > replication-audit.jsonl
jq -c 'select(.event == "lookup_result" and .result == "miss")' replication-audit.jsonl
jq -c 'select(.block_key == "BLOCK_KEY")' replication-audit.jsonl
```

These diagnostics do not change lookup selection, pruning, copy concurrency,
retry behavior or draining deadlines. They do not retroactively reconstruct
the address history of replacements performed before the switch was enabled.

## Admission retries and window

Busy-block (`EC_EXIST`) and concurrency-limit (`EC_OUT_OF_LIMIT`) rejections retain
source tasks and retry without another business read, with a 100 ms backoff. Queue
capacity includes submitting tasks so new reads cannot displace retries. Clearing
the drain queue invalidates outstanding batches by generation. Accepted replicas
keep their source mark; asynchronous terminal failures still release it.

`kvcm.replication.min_remaining_ms` defaults to 10000 (10 seconds). It is read at
construction, not dynamically reloaded. The replica concurrency upper bound is 64;
actual concurrency also depends on the shared migration worker budget. Existing
environment overrides take precedence over defaults. Dedup remains keyed by
instance, block and real source location ID; source create time remains a copy
completion validity check, not an extra trigger dedup dimension.

`replica_deferred` records the first retry with source specs and the reason
`block_busy` or `concurrency_limit`.

## Read-path cost

Read policies capture draining backends once per request. When none are draining,
selection and merging skip spec inspection. During draining, a location's deadlines
are loaded together through the compact-spec backend interface (URI fallback only
for unsupported backends), then reused for selection and merging. The cache is
cleared before each selection so pointers and node state do not leak across blocks.

## Enabling replication

`kvcm.replication.enabled` defaults to false. Set it before process startup to enable
hot-block replication; the backend must expose cached draining state and support Copy.
The underscore spelling of each setting is accepted. `max_concurrency` defaults to 16
(range 1–64), `batch_size` to 32, `queue_capacity` to 100000,
`mark_dedup_capacity` to 1000000 and `fallback_grace_ms` to 480000.
The fallback applies only when a draining provider has no known deadline.
Tune concurrency together with `kvcm.schedule_plan_migration_worker_budget` (default 16);
this PR does not implement backend-wide write-capacity admission.
