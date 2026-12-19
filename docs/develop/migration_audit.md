# Provider replacement migration diagnostics

Set `kvcm_migration_audit_enabled=true` in the KVCM process environment **before**
replacement, then restart the process. The switch is read once per process and
defaults to false. Retain the KVCM logs from before draining through the post-exit
read window. INFO logging must be enabled. Disable the switch after the experiment:
these are unsampled, per-block diagnostic records and can be high volume.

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

Each `migration_audit ` log line contains a JSON object. `block_key` and GA are
strings, preserving 64-bit precision. URI userinfo and unrecognized query parameters
are omitted. GA identity includes storage, node, media/range, address and time;
an address can be reused, so do not correlate on GA alone.

| Event | Meaning |
| --- | --- |
| `replica_candidate` | A draining source was observed; includes source location/specs, deadline and enqueue result. |
| `replica_skipped` | Includes the block and source GAs rejected by the concurrency limit or remaining-window guard. |
| `replica_submit_rejected` | Other replica submission errors; join with the candidate by instance and block. |
| `copy_mapping` | Allocated source-to-destination GA pairs and both location IDs. This does **not** establish copy acceptance or completion. |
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
   well as the instance and block. Compare the missing GA with both source and
   destination GA pairs; do not mistake an obsolete source GA for a failed replica.
4. If the key is now `metadata_result=no_entry`, use the earlier mapping to recover
   its former GAs. A current metadata miss cannot reconstruct a pruned GA itself.
5. Check `replica_skipped` and enqueue rejection records. Absence of a completion
   record is **unknown**, not proof of no migration: logs may be incomplete, the
   switch may have been disabled, or the copy may still be in flight.

Example extraction from retained files:

```sh
rg --no-filename 'migration_audit ' kv_cache_manager.log* |
  sed 's/^.*migration_audit //' > migration-audit.jsonl
jq -c 'select(.event == "lookup_result" and .result == "miss")' migration-audit.jsonl
jq -c 'select(.block_key == "BLOCK_KEY")' migration-audit.jsonl
```

These diagnostics do not change lookup selection, pruning, copy concurrency,
retry behavior or draining deadlines. They do not retroactively reconstruct
the GA history of replacements performed before the switch was enabled.
