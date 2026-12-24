# Storage node replacement replication diagnostics

> [中文版本](replication_audit.md)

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
| `replica_candidate` | A draining source was observed; includes the whole source location (`source_specs`), the subset actually copied (`moved_specs`), deadline and enqueue result. |
| `replica_skipped` | Includes the block and source addresses rejected by the concurrency limit or remaining-window guard. |
| `replica_submit_rejected` | Other replica submission errors; join with the candidate by instance and block. |
| `copy_mapping` | Allocated source-to-destination address pairs (`address_pairs`) and both location IDs. `spec_index` is a position within the copied set, not a source location spec index; `spec` carries the name. This does **not** establish copy acceptance or completion. |
| `copy_submitted` | Copy accepted by the executor; destination is not yet proven usable. |
| `copy_completed` | Copy succeeded and the terminal metadata write was admitted. For an ordinary migration the destination became SERVING; for a replica task the new addresses were adopted into the source and the destination tombstone was retired, not promoted. The record may be emitted with publication unconfirmed — join `replica_publication_unconfirmed` on the same block. |
| `replica_specs_adopted` | The moved specs' new addresses were swapped into the source in one targeted read-modify-write. Carries `adopted_specs` (name and new address), `abandoned_specs` (name and old address), `rewritten_spec_count`, `source_spec_count`, `already_adopted`, `tombstone_bytes` and `retired`. |
| `replica_target_retire_pending` | Retirement did not complete. Carries `src_location_id`, `tombstone_location_id`, `tombstone_bytes`, and exactly one of `reason` or `error_code`. Emitted from three sites, with four distinguishable values: `reason=adopt_unconfirmed` (the adoption write was ambiguous and no replay actually wrote, so the tombstone is deliberately left in place); `reason=adopt_sync_unconfirmed` (adoption confirmed but its flush was not); `error_code` (the retirement CAD exhausted its retries, row still present); `reason=retire_ambiguous_source_absent` (an ambiguous CAD left the row gone but the source could not be confirmed, so only the byte charge is unsettled). The residue is a CLS_DELETING row naming abandoned addresses, never a live allocation. |
| `replica_publication_unconfirmed` | Adoption landed, but publication or retirement is unconfirmed. The tombstone may or may not be retired; the `tombstone_retired` field reports which. Counted as a success, not a failure. |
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

## Copy scope and source adoption

Replication copies only the specs whose provider is draining. A location's specs share a
storage but not a provider, so copying the whole location moves every shard of a block
whose specs are spread across draining and healthy providers. The ratio of `source_specs`
to `moved_specs` in `replica_candidate` is that amplification factor.

Completion adopts the new addresses into the source instead of publishing a second
location. One targeted read-modify-write, under one shard lock, swaps the spec sets of the
two rows: the source takes the destination's new GA addresses for the moved names, and the
destination takes the source's abandoned old addresses. The source keeps its location ID,
create time, SERVING status, spec count and spec order, so it alone covers the whole block
both before and after the write. The destination is never promoted; it becomes a tombstone.
The block therefore ends with one location, exactly as before replication.

The invariant is that every allocated GA is named by exactly one metadata row at every
instant. Before the write the source names the old addresses and the destination names the
new ones; after it the source names the new ones and the tombstone names the abandoned old
ones. No durable state has two owners or zero owners for any allocation.

The tombstone is marked CLS_DELETING in the same write. That status has two effects. It
sets `requires_secondary_admission`: under `memory_primary` the payload is force-enqueued
into the persistent backup via `ForceUpsert` (whether forcing happens depends on
`force_deleting_async_enqueue`), while the default persistent-primary route admits it
through the ordinary queue reservation. In both routes `EC_OK` means both rows were durably
admitted, but `Sync` alone cannot prove enqueue, so retirement is issued only after an
`EC_OK` adoption. The status also excludes the row from write-existence counting, so a
tombstone can never make a block look already cached.

The tombstone is retired metadata-only by a status-fenced compare-and-delete, which
subtracts its bytes once. Its addresses are never submitted for physical deletion by this
path: they are abandoned, and the provider may have reused them for another block.

An adoption write that commits but reports an ambiguous error leaves the hot mirror behind
the persistent view, because the mirror is skipped when the primary write reports failure.
The completion path detects this from the authoritative view and replays the adoption to
converge the two views: a hot view still holding the pre-swap pair classifies as PENDING and
rewrites the same swapped pair (idempotent for the persistent view), while a converged view
classifies as DONE and writes nothing. Without this reconciliation, retirement would fail
its status fence against the stale hot row, and both the reclaimer's orphan-WRITING eviction
and prune would authorize a CAS and a physical free from that stale row, harming allocations
the durable adopted source names.

A crash between the two writes leaves a DELETING tombstone naming only abandoned
addresses. No automatic path selects a DELETING row, so nothing frees a live allocation;
the residue is one metadata row and its byte charge, reported by
`replica_target_retire_pending`. Retirement is retried within the completion call, and an
ambiguous delete result is discriminated by re-reading both rows: if the tombstone is gone
while the adopted source survives, the byte charge is compensated exactly once.

The abandoned old addresses are not deleted; the draining provider's exit reclaims them.
Storage usage therefore under-reports by the moved bytes until the provider exits, and a
cancelled drain leaves those addresses unreferenced.

Read-path prune now carries the probed location snapshot as the delete expectation.
Adoption preserves ID, create time, spec count and spec names, changing only the addresses,
so an unguarded prune submitted by a reader holding a pre-adoption snapshot would otherwise
delete the whole adopted row once the draining provider exits. Serialization happens only
for locations confirmed missing and about to be pruned, not on ordinary reads.

An ambiguous adoption result is never treated as "not applied". The primitive keeps
`modifier_applied` and the adopted/abandoned spec evidence even when the write reports
`EC_ERROR`, `EC_TIMEOUT` or `EC_IO_ERROR`, because a lost reply can mean the swap committed.
The completion path re-reads both rows from the authoritative view and classifies: the
source no longer names the old addresses means landed; the source still names them while
the destination is still WRITING means not applied; anything else is indeterminate. An
indeterminate result takes the publication-unconfirmed tail, which never deletes the
destination.

A landed-but-unconfirmed adoption is reconciled by replaying it, so the hot mirror converges
with the persistent view; the mirror is skipped when the primary write reports failure. Only
a replay that actually wrote and returned `EC_OK` counts as confirmation — a no-op `MA_SKIP`
also returns `EC_OK` and must not launder a dropped durable backup into a confirmed write.
Retirement and the dedup-mark release are both gated on that confirmation plus a successful
`Sync`; otherwise the DELETING tombstone is left in place, the mark stays sticky, and
`replica_target_retire_pending` is reported. Leaving the tombstone is safe: it names only
abandoned addresses, and reads still resolve the whole block from the adopted source.

Target cleanup reads the hot view, not the authoritative one. It is reached only when the
swap did not land — the modifier was never accepted, or the authoritative verdict was not
applied — so hot and persistent agree and a hot read cannot free a live allocation. An
authoritative read there would instead make cleanup a silent no-op under the default
async-Redis configuration, where the persistent view may not yet show a row this process
just created, leaking the allocation.

Prune submissions do read the authoritative view, because the probed snapshot comes from the
hot serving view and must be compared against the durable row; otherwise a stale hot row
identical to the stale snapshot would pass the expectation and the CAS would write hot
content back over the durable adopted row. Write-path prune carries the same expectation as
read-path prune, at both `FilterWriteCache` sites.

Residuals: a stranded DELETING tombstone is one metadata row plus its byte charge, with no
automatic sweep yet. The compensating deduction after an ambiguous retirement is gated on
an authoritative read showing the tombstone gone while the adopted source survives; a
partial operator trim batch that removes only the tombstone, or a concurrent reclaim that
removes the source, can still mis-settle that charge. Both are surfaced by
`replica_target_retire_pending` rather than silently absorbed.

## Admission retries and window

Busy-block (`EC_EXIST`) and concurrency-limit (`EC_OUT_OF_LIMIT`) rejections retain
source tasks and retry without another business read, with a 100 ms backoff. Queue
capacity includes submitting tasks so new reads cannot displace retries. Clearing
the drain queue invalidates outstanding batches by generation. Accepted replicas
keep their source mark; asynchronous terminal failures and cancellation release it, and
so does a completion that adopted the new addresses into the source.

`kvcm.replication.min_remaining_ms` defaults to 10000 (10 seconds). It is read at
construction, not dynamically reloaded. The replica concurrency upper bound is 64;
actual concurrency also depends on the shared migration worker budget. Existing
environment overrides take precedence over defaults. Dedup remains keyed by
instance, block and real source location ID, and carries the admission generation so old
work cannot clear a newer generation's marks. The mark is released when a completed replica
adopted the new addresses into its source: the source no longer names the abandoned
addresses, so a second provider entering drain within the same window must be able to
produce a new task. This holds whether some or all specs were moved, because in both cases
the source stops naming the old addresses. Source create time remains a copy completion
validity check, not an extra trigger dedup dimension.

`replica_deferred` records the first retry with source specs and the reason
`block_busy` or `concurrency_limit`.
