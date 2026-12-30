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
| `copy_completed` | Data copy succeeded. An ordinary migration also confirmed promotion. For a replica, join `replica_publication_unconfirmed` on the same block before treating this record as proof of adoption and retirement. |
| `replica_specs_adopted` | Carries the swap evidence: `adopted_specs` (name and new address), `abandoned_specs` (name and old address), `rewritten_spec_count`, `source_spec_count`, `already_adopted`, `tombstone_bytes` and `retired`. The modifier can produce evidence before the write is confirmed. |
| `replica_target_retire_pending` | Retirement is unconfirmed. Carries `src_location_id`, `tombstone_location_id`, `tombstone_bytes`, and either the conditional delete's `error_code` or `reason=replica_swap_unresolved` with `hot_converged`. An error does not prove that the row is still present. |
| `replica_swap_abandoned` | An unresolved swap fence was dropped because the whole instance is being removed. Carries `src_location_id`, `tombstone_location_id` and `tombstone_bytes`. No metadata is touched and no dedup mark is released: the instance and its indexer are about to disappear. |
| `replica_publication_unconfirmed` | Adoption or retirement is unconfirmed. `tombstone_retired` reports whether retirement was confirmed. The data copy still counts as a success. |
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

Retirement checks the complete tombstone against its snapshot under the metadata shard
lock. It deletes only the target field. A tombstone that is the last hot row need not be
the last persistent row, so retirement must not delete the key.

With a persistent primary, retirement confirms that the field is absent before removing
its matching hot row. A queue barrier cannot prove absence: an earlier delete batch may
have failed. If a delete commits but loses its reply, a readback can still confirm it.
Removal of the matching hot row settles the count and byte charge once. Without a hot
mirror, retirement does not guess a deduction after a lost reply. Under `memory_primary`,
local removal settles the charge and the persistent delete remains best effort. If only
the hot view lacks the row, retirement remains unconfirmed.

This path never submits the abandoned addresses for physical deletion. The storage
backend may have reused them for another block.

## Convergence and the active fence

The two views can diverge in either direction. In the default asynchronous route the primary
write returns `EC_OK` on enqueue and the hot mirror is applied immediately, so a later flush
failure leaves the hot view ahead of the durable one. When the primary write reports failure
the mirror is skipped, which leaves the hot view behind. A classification-based replay only
repairs the second direction: with the hot view already swapped it classifies as DONE and
writes nothing, so the durable side is never repaired.

Replay uses the evidence of the first adoption (`force_swap` with `replacement_specs`). It
requires both rows to fit the pre-swap or post-swap shape in each view. The persistent backend
compares both stored rows with the snapshot before writing either one. Redis performs the
comparison and update in one command, so a delete by another leader cannot be undone by replay.
Missing rows, an unconfirmed read, or a backend without conditional updates prevent replay.
The completion path alternates proof and conditional replay up to three times.

A swap that is not fully resolved keeps the active task entry, in state `kUnresolvedReplica`,
and keeps the dedup mark. The entry is the fence that stops the reclaimer and the garbage
collector from treating the destination as an orphan WRITING row and physically freeing
addresses the durable adopted source names. Removing the entry while the hot destination is
still WRITING would do exactly that. A background pass on the system worker class re-runs
proof and forced write, with a 200 ms interval for the first five attempts and 5 s thereafter.
Resolution runs at most once at a time per `(instance, block)`. Full resolution releases
both the entry and the dedup mark. Hot convergence alone can release the entry without
releasing the mark, except when verified adoption is waiting for retirement. If trim
removes both original rows, confirmed absence releases only the entry. If trim removes
only the destination and both views still show the original serving source with the old
addresses, resolution treats the swap as aborted and releases both the entry and mark.
These trim outcomes are checked under the shard lock and are not successful adoptions.
Cancellation and a repeated completion callback refuse a fenced entry (`kBusyCompleting`).

Each leadership term uses one scheduled resolution loop, even when several swaps need
attention. The loop stops when no unresolved swap remains. A stale pass exits before
touching metadata; stopping migration waits for admitted work before detaching indexers.

`RemoveInstance` abandons unresolved fences only after the instance's indexer has been
extracted. Until then the reclaimer can still obtain that indexer, and the reclaimer's
orphan-WRITING check has no grace period, so dropping the fence earlier would open a window
where a live address is physically freed — a window that becomes permanent if the registry
removal then fails. The bounded drain wait ignores fenced entries: cancellation returns busy
for them, so waiting for their convergence would time the removal out. Abandonment happens
before the detached trim, because trim goes through the same fenced admission and would
otherwise skip those rows and leak them.

`modifier_applied` records that the modifier built a swap payload. It does not prove that
storage admitted the write. A non-OK result after that point always takes the same
convergence path, regardless of the error code. Some failures precede the write; others
can occur after one view accepted it. The error code alone cannot authorize physical
cleanup or release of the dedup mark. If a write was rejected before dispatch, convergence
retries the swap instead of rolling back the copy.

When adoption is rejected before the modifier builds a payload, target cleanup reads the
hot view. An authoritative read could miss a just-created target while the async write is
still queued, leaving its allocation behind.

A crash after adoption persists and before retirement leaves a DELETING tombstone naming
only abandoned addresses. Retirement retries transient errors within the completion call.
It uses the same expected row on every attempt; a changed row is not a retry target.

The abandoned old addresses are not deleted; the draining node's exit reclaims them.
Storage usage therefore under-reports by the moved bytes until the node exits, and a
cancelled drain leaves those addresses unreferenced.

## Delete admission and the source fence

Refreshing a key label writes complete location rows. On cached persistent primaries other
than asynchronous Redis, the refresh checks both location maps under the shard lock and skips
a divergent key so it cannot publish just one row of a replica swap.

Adoption rewrites a serving source's addresses without changing its location ID. A stale
hot row can match the delete expectation even after the primary has adopted new addresses.
An authoritative preflight does not close that window: adoption can commit after it.

Except on cached asynchronous Redis, ordinary delete admission syncs older writes under the
same shard lock as the status CAS when the persistent backend is authoritative. If it has a
hot cache, it rejects rows that differ from their persistent values. This pre-write check does
not prove that the status write persists.

On a cached asynchronous Redis primary, ordinary delete admission and label refresh use the
hot view without a queue barrier or persistent comparison under the shard lock. These operations
can miss a difference in the persistent view. Online trim and replica resolution retain their
own persistence checks.

Capacity reclaim and GC read one fence snapshot per scan batch to filter candidates. Delete
admission takes a fresh snapshot for the selected blocks under one lock just before the status
CAS. It skips fenced rows outside the task-table lock. Other rows still require the comparison
under the metadata shard lock.

Only an exact migration cleanup request carries the identity of its copy task. It can
pass that task's fence even if the executor processes it before completion removes the
entry. It does not bypass a successor's fence or the fence on an unresolved swap.

Online trim uses its own cancellation generation. With a cached persistent primary, it
compares each selected hot row with the durable row under the shard lock. It rejects a row
if a durable sibling still names any of its addresses. After the status write, it reads
back the matching durable `DELETING` row before admitting physical release.
An explicit `RemoveCache` request that encounters a fence returns a retryable busy error
before changing any row in the batch. It reports admission, not physical completion.

Read-path prune carries the probed location snapshot as the delete expectation, and reads the
authoritative view for its preflight. Serialization happens only for locations confirmed
missing and about to be pruned, not on ordinary reads. Write-path prune carries the same
expectation at both `FilterWriteCache` sites.

Prune admission runs on a bounded background path, not on the requesting thread. The preflight
and its `Sync` would otherwise block a read or write that merely found missing data, even with
no node draining. `ReclaimerTaskSupervisor::SubmitDeferred` hands the request to a system-class
worker, deduplicates targets already in flight by `(instance, block, location)`, and sheds a
whole request above 65536 in-flight locations. Shedding is safe: later reads and writes
recollect the same targets, and the garbage collector rescans every round. Prune admission
and release run only in the generation that accepted the request. Demotion rejects stale
queued work and drains admitted work before detaching indexers.

Residuals: a crash can strand a DELETING tombstone and its byte charge. There is no general
sweep. Hot convergence without confirmed publication can drop the fence while keeping the
dedup mark. A later `RemoveCache` or trim can then submit the abandoned addresses for physical
deletion. Retirement itself never does so. If an unacknowledged deletion leaves no matching
hot row to remove, the charge can remain unsettled. The completion path reports unconfirmed
retirement as `replica_target_retire_pending`.

## Admission retries and window

A worker reserves replica slots before taking tasks from the ready queue. At capacity,
it waits for a free slot or shutdown. A busy block (`EC_EXIST`) is retried independently
of other tasks, without another read. The first delay is 100 ms; the delay doubles to a
limit of one second. Each task gets at most five retries. The queue limit includes
submitting and delayed tasks. Clearing the drain queue invalidates outstanding work by
generation. Accepted replicas
keep their source mark; asynchronous terminal failures and cancellation release it, and
so does a completion whose swap is fully resolved — proven in the authoritative view and
converged in the hot view, with the tombstone retired.

`kvcm.replication.min_remaining_ms` defaults to 10000 (10 seconds). It is read at
construction, not dynamically reloaded. Replica concurrency defaults to 16 and
accepts values from 1 to 256. Copy execution also depends on the shared migration
worker budget. Existing
environment overrides take precedence over defaults. Dedup remains keyed by
instance, block and real source location ID, and carries the admission generation so old
work cannot clear a newer generation's marks. The mark is released when a completed replica
resolved its swap: the source no longer names the abandoned addresses in either view, so a
second node entering drain within the same window must be able to produce a new task. This
holds whether some or all specs were moved, because in both cases the source stops naming the
old addresses. Source create time remains a copy completion validity check, not an extra
trigger dedup dimension.

`replica_deferred` records the first retry with source specs and the reason `block_busy`.
