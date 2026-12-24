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
| `replica_target_retire_pending` | Retirement did not complete. Carries `src_location_id`, `tombstone_location_id`, `tombstone_bytes`, and exactly one of `reason` or `error_code`. Three distinguishable values: `reason=replica_swap_unresolved` (the swap is not yet proven in the authoritative view, or the hot view has not converged; also carries `hot_converged`); `error_code` (the retirement CAD exhausted its retries, row still present); `reason=retire_ambiguous_source_absent` (an ambiguous CAD left the row gone but the source could not be confirmed, so only the byte charge is unsettled). The residue is a CLS_DELETING row naming abandoned addresses, never a live allocation. |
| `replica_swap_abandoned` | An unresolved swap fence was dropped because the whole instance is being removed. Carries `src_location_id`, `tombstone_location_id` and `tombstone_bytes`. No metadata is touched and no dedup mark is released: the instance and its indexer are about to disappear. |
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
two rows: the source takes the destination's new addresses for the moved names, and the
destination takes the source's abandoned old addresses. The source keeps its location ID,
create time, SERVING status, spec count and spec order, so it alone covers the whole block
both before and after the write. The destination is never promoted; it becomes a tombstone.
The block therefore ends with one location, exactly as before replication.

The invariant is that every allocated address is named by exactly one metadata row at every
instant. Before the write the source names the old addresses and the destination names the
new ones; after it the source names the new ones and the tombstone names the abandoned old
ones. No durable state has two owners or zero owners for any allocation.

The primitive accepts a destination in WRITING or DELETING only so that a replay of an
already-landed swap can pass its entry check. Each classification pins the status as well as
the addresses: PENDING requires a WRITING destination, DONE requires a DELETING one. Without
that pin, a concurrent trim or whole-key delete that flips a destination still naming the new
addresses to DELETING would classify as PENDING, adopt those addresses into the source, and
leave that delete pipeline to free addresses the source has just taken.

The destination-absent branch requires positive proof for every moved name: the name must
exist on the source exactly once, and must no longer name the old address. A name missing from
the source is not evidence of adoption — nothing proves it was ever moved, and the source does
not cover the block. That branch fails instead of reporting `already_adopted`.

The forced convergence write skips classification but not validation. Both rows must be
uniformly in the pre-swap shape (WRITING destination naming the new addresses, source naming
the old ones) or the post-swap shape (DELETING destination naming the abandoned addresses,
source naming the new ones). A destination rewritten by a third party, or a source legitimately
advanced to a third address, matches neither shape and is rejected: convergence never adopts
from a row someone else changed, and never overwrites a newer legitimate write.

The tombstone is marked CLS_DELETING in the same write. That status has two effects. It
sets `requires_secondary_admission`: under `memory_primary` the payload is force-enqueued
into the persistent backup via `ForceUpsert` (whether forcing happens depends on
`force_deleting_async_enqueue`), while the default persistent-primary route admits it
through the ordinary queue reservation. The status also excludes the row from write-existence
counting, so a tombstone can never make a block look already cached.

Retirement requires a positive proof, not a write return code. `Sync` waits for writes that
were already enqueued; it cannot prove enqueue, and a barrier-only batch reports success even
when an earlier batch failed. The completion path therefore calls `Sync` and then reads both
rows back from the authoritative view in one read. Retirement is issued only when that read
shows the source naming the new addresses and no longer naming any abandoned address, and the
destination either absent or a CLS_DELETING row naming exactly the abandoned addresses. One
read is required rather than two: the durable write unit is a single field-map update covering
both rows, so separate reads can observe a torn pair.

`GetLocationsFromPrimary` is the authoritative view in both configurations. The default route
reads the persistent backend. Under `memory_primary` it reads the cache, because in that mode
the cache is the authority and the persistent backup is documented lossy best-effort.

The tombstone is retired metadata-only by a status-fenced compare-and-delete, which
subtracts its bytes once. Its addresses are never submitted for physical deletion by this
path: they are abandoned, and the node may have reused them for another block.

## Convergence and the active fence

The two views can diverge in either direction. In the default asynchronous route the primary
write returns `EC_OK` on enqueue and the hot mirror is applied immediately, so a later flush
failure leaves the hot view ahead of the durable one. When the primary write reports failure
the mirror is skipped, which leaves the hot view behind. A classification-based replay only
repairs the second direction: with the hot view already swapped it classifies as DONE and
writes nothing, so the durable side is never repaired.

Convergence therefore writes the swapped pair unconditionally from the evidence of the first
adoption (`force_swap` with `replacement_specs`). The write is idempotent for a view that is
already swapped and completes the swap for a view that is not. The completion path alternates
proof and forced write up to three times.

A swap that is not fully resolved keeps the active task entry, in state `kUnresolvedReplica`,
and keeps the dedup mark. The entry is the fence that stops the reclaimer and the garbage
collector from treating the destination as an orphan WRITING row and physically freeing
addresses the durable adopted source names. Removing the entry while the hot destination is
still WRITING would do exactly that. A background pass on the system worker class re-runs
proof and forced write, with a 200 ms interval for the first five attempts and 5 s thereafter.
Resolution is single-flight per `(instance, block)`: two concurrent passes retiring the same
tombstone would subtract its bytes twice. The entry is dropped once the swap is fully resolved
or the hot view has converged; the dedup mark is released only on full resolution. Cancellation
refuses a fenced entry (`kBusyCompleting`) rather than marking it for physical cleanup, and a
repeated completion callback is refused for the same reason.

`RemoveInstance` abandons unresolved fences only after the instance's indexer has been
extracted. Until then the reclaimer can still obtain that indexer, and the reclaimer's
orphan-WRITING check has no grace period, so dropping the fence earlier would open a window
where a live address is physically freed — a window that becomes permanent if the registry
removal then fails. The bounded drain wait ignores fenced entries: cancellation returns busy
for them, so waiting for their convergence would time the removal out. Abandonment happens
before the detached trim, because trim goes through the same fenced admission and would
otherwise skip those rows and leak them.

An ambiguous adoption result is never treated as "not applied". The primitive keeps
`modifier_applied` and the adopted/abandoned spec evidence even when the write reports
`EC_ERROR`, `EC_TIMEOUT` or `EC_IO_ERROR`, because a lost reply can mean the swap committed.
Both an accepted write and an ambiguous one take the convergence path; neither authorizes
physical cleanup of the destination. Cleanup is reached only when the modifier was never
accepted, which means nothing was written.

Target cleanup reads the hot view, not the authoritative one. It is reached only when the
modifier was never accepted, so hot and persistent agree and a hot read cannot free a live
allocation. An authoritative read there would instead make cleanup a silent no-op under the
default async configuration, where the persistent view may not yet show a row this process
just created, leaking the allocation.

A crash between the two writes leaves a DELETING tombstone naming only abandoned
addresses. No automatic path selects a DELETING row, so nothing frees a live allocation;
the residue is one metadata row and its byte charge, reported by
`replica_target_retire_pending`. Retirement is retried within the completion call, and an
ambiguous delete result is discriminated by re-reading both rows: if the tombstone is gone
while the adopted source survives, the byte charge is compensated exactly once.

The abandoned old addresses are not deleted; the draining node's exit reclaims them.
Storage usage therefore under-reports by the moved bytes until the node exits, and a
cancelled drain leaves those addresses unreferenced.

## Delete admission and the source fence

Adoption rewrites a source row's addresses in place. Before this feature a location's spec
content was immutable for a given location ID, so a delete expectation captured from the hot
view could not authorize overwriting different content. That no longer holds: a stale hot row
identical to a stale snapshot passes the expectation, and the CAS writes the old addresses
back as CLS_DELETING over the adopted source.

An authoritative preflight alone does not close this. The preflight and the locked comparison
are separate reads, and an adoption that commits between them defeats the preflight. The
locked comparison itself reads hot on cached backends, and the existing maintenance read route
also validates hot there, so it cannot be reused as a durable comparison.

The gate is an active-copy fence instead. `MigrationManager::HasActiveCopySourceLocation`
reports whether a location is the source of an active copy task, alongside the existing
`HasActiveCopyTargetLocation`. Delete admission consults both under the same shard fence and
skips a fenced row per slot. Skipping does not touch the slot's read code, so the aggregate
result stays `EC_OK` and sibling rows are admitted normally; turning a fenced row into a hard
read error would fail the whole batch and abort trim pages. The fence is installed once during
`CacheManager` assembly, before any worker starts, and captures the migration manager weakly:
the manager holds the executor, so a strong capture would form a reference cycle.

The entry exists from the preparing reservation, before any copy I/O, and survives through
`kUnresolvedReplica` until the hot view converges. The window is therefore fenced end to end.
After convergence the hot source names the new addresses, so a stale prune expectation fails
its comparison, and an ordinary reclaim writes the new addresses down as DELETING, which is a
correct eviction.

Teardown is exempt only where it owns its own convergence. Trim owns its generation and
cancellation, so fencing it would strand whole pages. `SubmitMetaDelete` is not a pure teardown
path — the client-facing `RemoveCache` uses it as well — so it consults the same fence and skips
fenced rows per slot.

Read-path prune carries the probed location snapshot as the delete expectation, and reads the
authoritative view for its preflight. Serialization happens only for locations confirmed
missing and about to be pruned, not on ordinary reads. Write-path prune carries the same
expectation at both `FilterWriteCache` sites.

Prune admission runs on a bounded background path, not on the requesting thread. The preflight
and its `Sync` would otherwise block a read or write that merely found missing data, even with
no node draining. `ReclaimerTaskSupervisor::SubmitDeferred` hands the request to a system-class
worker, deduplicates targets already in flight by `(instance, block, location)`, and sheds a
whole request above 65536 in-flight locations. Shedding is safe: later reads and writes
recollect the same targets, and the garbage collector rescans every round.

Residuals: a stranded DELETING tombstone is one metadata row plus its byte charge, with no
automatic sweep yet. A fence dropped on hot convergence without a durable proof leaves that
tombstone and a sticky dedup mark behind; a later `RemoveCache` or trim on that key can then
submit the tombstone's abandoned addresses for physical deletion, which the retiring CAD never
does. The compensating deduction after an ambiguous retirement is gated on an authoritative read
showing the tombstone gone while the adopted source survives; a partial operator trim batch that
removes only the tombstone, or a concurrent reclaim that removes the source, can still mis-settle
that charge. All are surfaced by `replica_target_retire_pending` rather than silently absorbed.

## Admission retries and window

Busy-block (`EC_EXIST`) and concurrency-limit (`EC_OUT_OF_LIMIT`) rejections retain
source tasks and retry without another business read, with a 100 ms backoff. Queue
capacity includes submitting tasks so new reads cannot displace retries. Clearing
the drain queue invalidates outstanding batches by generation. Accepted replicas
keep their source mark; asynchronous terminal failures and cancellation release it, and
so does a completion whose swap is fully resolved — proven in the authoritative view and
converged in the hot view, with the tombstone retired.

`kvcm.replication.min_remaining_ms` defaults to 10000 (10 seconds). It is read at
construction, not dynamically reloaded. The replica concurrency upper bound is 64;
actual concurrency also depends on the shared migration worker budget. Existing
environment overrides take precedence over defaults. Dedup remains keyed by
instance, block and real source location ID, and carries the admission generation so old
work cannot clear a newer generation's marks. The mark is released when a completed replica
resolved its swap: the source no longer names the abandoned addresses in either view, so a
second node entering drain within the same window must be able to produce a new task. This
holds whether some or all specs were moved, because in both cases the source stops naming the
old addresses. Source create time remains a copy completion validity check, not an extra
trigger dedup dimension.

`replica_deferred` records the first retry with source specs and the reason
`block_busy` or `concurrency_limit`.
