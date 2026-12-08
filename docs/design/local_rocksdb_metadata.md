# Local RocksDB metadata backend

The RocksDB backend replaces the external metadata store for a single manager. It keeps the existing Instance, Key, CacheLocation, property and write-session models. The Local backend remains the online index; RocksDB stores the existing encoded location and property fields on a local disk.

This mode supports a single active manager and same-volume restart. Replication and recovery on a replacement machine require additional work. Coordination and registry configuration retain their existing behavior. Existing Redis metadata is not automatically imported.

## Configuration

Use the existing cached backend with a Local index and a RocksDB persistent backend:

```json
{
  "storage_type": "cached",
  "memory_primary": true,
  "storage_uri": "rocksdb:///var/lib/tair-kvcache/meta?persistent_type=rocksdb&capacity=1024"
}
```

Place this object in the existing `meta_storage_backend_config`. `capacity` is the Local backend's capacity in MiB. Changing the metadata backend does not change the data-storage URI or move cached payload bytes.

Normal startup does not require RocksDB-specific queue or batch parameters. For tuning, reuse these async Redis parameter names:

| Shared URI parameter | RocksDB default | Meaning |
| --- | --- | --- |
| `async_queue_count` | `1` | Number of write queues and writer threads sharing this Instance's database; valid range is 1–2048 |
| `async_max_size` | `102400` | Total maximum reserved/queued/in-flight Key operations across this Instance's write queues |
| `async_max_batch` | `204800` | Maximum Key entries combined in one background write |
| `async_sync_timeout_ms` | `30000` | Timeout for an explicit persistence-prefix wait, in milliseconds |

For example, append `&async_max_size=204800&async_max_batch=204800` to reuse existing capacity and batch-size settings. A multi-Key request consumes one capacity slot per active Key operation; repeated keys count separately. Empty location deletions are no-ops and consume no slots. Metadata and other empty jobs each reserve one slot so they cannot bypass the limit. Capacity is released only after the writer removes a completed or cancelled job. The queue-size metrics also use Key-operation units, matching async Redis. Redis applies its capacity per queue; RocksDB treats `async_max_size` as a total and does not multiply it by `async_queue_count`.

Each writer drains currently available jobs without an intentional batching delay. Redis's enqueue-wait and batch-wait settings do not configure the RocksDB writer. Internal defaults bound retained job memory to 64 MiB in total and each writer's write group to 64 jobs / 16 MiB. These byte budgets protect memory independently of the shared Key limits. A first accepted job larger than a batch limit runs alone; batch limits do not reject an otherwise admitted job.

Multiple queues are optional. For example, `&async_queue_count=4` runs four writers against the same database, WAL and local disk; it does not create four database copies. Keys route through `HashKey(key) % async_queue_count`, so all operations for the same Key retain one queue's order. Key and pending-byte budgets are divided evenly, with the remainder assigned to lower queue indices. Both total budgets must be at least the queue count. A request that concentrates on one queue may exhaust that queue while another has space.

Keep the default single queue unless measurements of the intended workload justify changing it. Concurrent producers can benefit from multiple writers, but batch size, Key skew, CPU and disk behavior determine the result. Extra writers also add thread and queue overhead and can reduce batch sizes. A persistence-only benchmark does not establish a general improvement in complete manager RPC performance.

Only three RocksDB-specific controls remain:

| URI parameter | Default | Purpose |
| --- | --- | --- |
| `rocksdb_async` | `true` | Return after Local and queue publication; `false` waits for the corresponding WAL write |
| `rocksdb_drop_on_queue_full` | `true` in asynchronous memory-primary mode | Preserve accepted ordinary memory operations when their persistence backup cannot fit in the queue; `false` rejects before changing Local |
| `rocksdb_queue_bytes` | `67108864` | Limit retained pending persistence-job memory in bytes, independently of Key count |

These controls are independent: `memory_primary` selects the authoritative view, rather than whether to wait for WAL; `force_deleting_async_enqueue` governs specific forced-deletion paths, rather than the ordinary-write overload policy; Local `capacity` budgets the online index in MiB, rather than pending persistence bytes.

Queue-full dropping defaults to strict admission in synchronous and non-memory-primary modes; explicitly enabling dropping there returns `EC_BADARGS`. Recovery, direct persistent, forced and per-instance metadata writes remain strict in all modes.

The following existing configuration fields and Local/indexer options continue to be used:

| Existing setting | Purpose |
| --- | --- |
| `storage_type=cached`, `storage_uri` | Combine the Local online index and selected persistent backend |
| `memory_primary=true` | Serve from Local after recovery and apply ordinary memory operations first |
| `persistent_type=rocksdb` | Select the new RocksDB backend through the existing backend-selection field |
| `cache_type=local` | Select the existing Local backend; this is already the default cache type |
| URI path | Locate the persistent database root, for example `rocksdb:///var/lib/tair-kvcache/meta` |
| `capacity` | Local online-index budget in MiB |
| `num_shard_bits`, `num_item_mutex_shard_bits` | Local data and item-lock shard sizing, expressed as powers of two |
| `sample_times` | Existing Local sampling control |
| `max_key_count`, `mutex_shard_num`, `batch_key_size` | Existing per-indexer Key capacity, lock-shard count and request-batch splitting |
| `persist_metadata_interval_time_ms` | Existing interval for auxiliary metadata snapshots |
| `force_deleting_async_enqueue` | Existing forced-enqueue policy for specific deletion paths |

Redundant configuration entry points have been removed, including their aliases:

| Removed parameter | Replacement |
| --- | --- |
| `rocksdb_path` | Put the local root in the `rocksdb://` URI path |
| `rocksdb_queue_items` | Use `async_max_size`, in Key-operation units |
| `rocksdb_max_batch_keys` | Use `async_max_batch` |
| `rocksdb_sync_timeout_ms` | Use `async_sync_timeout_ms` |
| `rocksdb_max_batch_jobs` | Internal 64-job grouping protection; tune logical batch size through `async_max_batch` |
| `rocksdb_max_batch_bytes` | Internal 16 MiB grouping protection; tune logical batch size through `async_max_batch` |

Supplying any removed name returns `EC_BADARGS` with a migration message, even when its replacement is also supplied. There is no legacy Job-capacity mode. Do not copy an old Job-count value directly into the Key limit: a 1024-Key job consumes 1024 Key slots. Removing the old entry points does not change the independent byte budget; retain `rocksdb_queue_bytes=268435456` when the intended pending-job budget is 256 MiB.

Each Instance uses a separate database directory below the configured root. IDs up to 123 bytes retain the existing `instance-<hex-encoded-instance-id>` name, which fits a 255-byte filesystem component. Longer IDs use `instance-sha256-<SHA-256 of the original ID bytes>` to keep the component length fixed. The threshold is in bytes, including for UTF-8 IDs. Preserve these directories across manager restarts. Database file locking prevents concurrent opens of the same directory. Stored format and the full original Instance identity are still checked before using an existing database.

The existing Redis and pure Local configurations keep their original behavior. RocksDB is registered as a persistent backend for `cached`, rather than as a replacement for the Local online index. Simple cached Instances can also use RocksDB with one named location spec and `memory_primary=false`. The existing restriction on combining `disable_write_session` with `memory_primary` is retained.

## Memory and write flow

The serving data stays in the existing Local backend. There is no additional generic full-record image or query directory. Pending encoded persistence jobs and RocksDB's own MemTable/read caches also use memory. In Running, cached RocksDB uses the following reserved Local-first write path for both values of `memory_primary`. With `memory_primary=false`, queue admission remains strict and `GetLocationsFromPrimary` continues to read RocksDB; Redis keeps its existing write order.

```text
Validate and prepare the requested location/property changes
  -> Reserve persistence queue space and encode the field changes
     (or prepare a dropped-backup result if the configured policy permits it)
  -> Apply the original Local operation
  -> Publish or count dropped backups only for items accepted by Local
  -> Return the original per-item result, subject to persistence admission errors

Each background writer, in its queue's reservation order:
  -> Take consecutive published jobs already available at the queue head
  -> Combine their changes in one WriteBatch, within the batch limits
  -> Write the changes and final sequence with WAL enabled, sync=true
  -> Complete the group and release its queue capacity
```

One writer serves each configured queue of an Instance database. It preserves job and field-operation order and does not pass an unpublished reservation at that queue's head. Another queue can make progress independently. A request spanning queues reserves all required capacity before changing Local; a strict rejection releases any provisional reservations and changes neither Local nor a subset of persistent records. Multi-queue scheduling does not introduce a cross-Key transaction or global write order.

All writers share database health. A write failure wakes waiters across queues, rejects further operations and does not publish the failed prefix as durable. Grouping amortizes a WAL synchronization across jobs; it does not increase the queue's capacity. RocksDB may also group concurrent writer calls internally, so writer-call counts are not disk-sync counts.

Queue reservation happens before the Local mutation. With `rocksdb_drop_on_queue_full=false`, a capacity rejection returns `EC_OUT_OF_LIMIT` with the Local index unchanged. An abandoned reservation is cancelled so it cannot block later jobs.

With `rocksdb_drop_on_queue_full=true`, an ordinary Running memory-primary write may update Local successfully even when its persistence backup cannot enter the queue. Local failures are still returned unchanged. Only the backup is dropped; it receives no persistence sequence and is not retried automatically. A Local-accepted deletion with `EC_NOENT` also counts as a dropped backup because an older persistent value may still need removal. Abandoned reservations and items rejected by Local do not count as dropped backups.

The policy applies only to queue-capacity exhaustion. Invalid requests, allocation failures and real RocksDB IO or corruption errors are not converted into successful writes. Dropping backups protects foreground availability during overload; increasing queue limits only absorbs a longer burst and does not increase sustained persistence throughput.

DELETING state transitions and maintenance deletes use non-droppable reservations. If a batch contains such a transition, the entire batch must reserve persistence capacity before changing Local. A full queue rejects that batch without changing the memory index; ordinary backups retain the configured drop policy.

With `rocksdb_async=true`, a successful response can precede WAL completion. A process crash can lose that acknowledged tail even when its disk survives. With `rocksdb_async=false`, the corresponding successful metadata write waits for its WAL. This setting does not change the other steps required by the original public operation.

A synchronous wait that exceeds `async_sync_timeout_ms` returns `EC_TIMEOUT`; its write may still complete. Local retains the admitted change, so the serving view cannot remain stale when that WAL write finishes. A successful synchronous response still requires WAL completion; a timeout is not a success. This unknown outcome does not permanently fence a healthy Instance. Actual backend IO or corruption failures still fence the Instance, including when they occur after a timeout.

Key, Location and storage-usage accounting follows the actual Local result even when publication times out. The internal applied result is recorded only after Local runs; reservation failures and recovery gating do not count as mutations. Empty-key reclamation tracks Local removal separately from completed persistence. This accounting does not turn a timeout into success or authorize physical reclamation.

Without dropped backups, `Sync(keys)` and `SyncAll()` wait for a snapshot of the real accepted persistence prefix of every queue, even in asynchronous mode. Both methods use the same global barrier and a shared timeout deadline; they may wait for unrelated earlier keys. An unpublished reservation in any queue remains a hole in that barrier. Persistent reads and scans likewise wait for the captured prefixes. Auxiliary-metadata writes first wait for all queue prefixes, then use strict admission through queue zero.

The first backup actually dropped after a Local-accepted change marks that backend object's backup as incomplete. Ordinary memory-index service continues, but explicit `Sync(keys)` and `SyncAll()` return `false`: draining the admitted jobs cannot prove that the dropped memory changes were persisted. This flag survives Close/Open on the same backend object. It conservatively pauses physical reclamation paths that require a successful Sync, including reclamation for unrelated keys. Indexer retirement also fails while this object cannot satisfy its SyncAll barrier. Direct and forced persistence operations remain strict, and internal disk reads and metadata operations can still wait for the actual admitted prefix. A successful later Merge or an empty queue does not clear the incomplete-backup flag.

Normal Close drains published jobs. Successful queue draining or resource closure does not mean that previously dropped backups were recovered. An unpublished reservation at Close immediately fails pending waits and makes Close unsuccessful. Concurrent Close calls are serialized; active disk readers finish before the database is released.

Instance retirement is separate from normal Close. Once requests have drained, retirement synchronizes writes and deletes the per-Instance counters, then closes and destroys only that Instance's database. A failed barrier leaves the database intact. If cleanup fails after preparation, the Instance remains pending removal and retry resumes cleanup after draining outstanding references; it does not repeat Trim or scan a closed database. RocksDB file locking prevents deleting an open database. Unknown files are retained, cleanup reports an error, and removal can be retried after resolving the residue. Ordinary shutdown continues to preserve the database for recovery.

`AsyncWriteStats.dropped_key_count` records Local-accepted key operations whose backups were dropped, including repeated updates to the same key. Queue-size metrics count reserved Key slots, including metadata and empty-job slots; flush-key metrics count applied Key entries. These sampled statistics can be reset by collection; a zero sample does not prove that no backup has ever been dropped.

With multiple queues, `max_async_queue_size` is the maximum occupancy of any queue and `avg_async_queue_size` is the integer mean across queues, rather than the total occupancy. Flush and dropped-Key statistics aggregate all writers of the Instance. The queues are sampled in turn, so a zero maximum is an observation of empty queues, not an all-queue persistence barrier or repair of previously dropped backups.

The existing async Redis reporting path also exports this count as `cache_manager_instance.async_dropped_key_count`, with `instance_group` and `instance_id` labels. The default Prometheus name is `kvcm_cache_manager_instance_async_dropped_key_count`. It is a gauge of drops during the collection interval, normally five seconds, rather than a lifetime counter. A value above zero indicates dropped backups; do not apply a counter rate function to it.

The first actual drop also emits a WARN containing `rocksdb persistence backup dropped`. Further warnings are limited to once per 30 seconds per backend object while drops continue. Each warning includes the Instance, operation, capacity-limit reason, current operation's dropped key count, lifetime dropped key count, incoming bytes, and the Job count, Key occupancy/capacity and byte occupancy/capacity captured when admission failed. For an oversized request, incoming bytes include the encoded prefix through the first entry that exceeds the limit, rather than the unencoded remainder. Reasons distinguish an exhausted Key limit (`queue_key_limit`), exhausted queued bytes (`queue_byte_limit`), and a single job exceeding the byte limit (`job_byte_limit`). Lifetime warning counts and throttling are independent of sampled metrics; every accepted dropped key still contributes to the metric. Logging happens after releasing the persistence-state lock and does not include keys, values or storage URIs.

Background write failures and native RocksDB corruption/IO failures remain sticky. The affected Instance rejects further metadata operations. A failed write is not skipped to publish a later durable prefix. Existing requests may already have changed memory, so an error must not be interpreted as proof that nothing happened.

## Stored values and Merge

A business key stores the original field map:

```text
L#location-id -> RedisLocationCodec-encoded location value
BP#property  -> original property value
```

The same codec also handles the existing compact location representation. Values are opaque bytes to the RocksDB merge operator; it does not parse location JSON, replay business decisions, or infer a diff between two JSON documents.

- `Put`: replace the complete field map for that key.
- `Upsert`: Merge the supplied fields.
- `DeleteLocations`: Merge erasures for the supplied location fields. A Key with an empty location-ID list is a no-op: it does not reserve queue capacity, allocate a persistence sequence, create a record, count a dropped backup or mark the backup incomplete.
- `Delete`: remove the whole business key.

Deleted or failed Local items retain the original conditional second-stage semantics. In particular, an admitted deletion with `EC_NOENT` can still remove an older persistent value. Empty field maps are treated consistently by lookup, existence checks and scans. When the relevant writes are admitted, recreating a deleted key cannot resurrect fields from its previous value. Dropped backups do not have this convergence guarantee.

Mixed location-deletion requests keep the original result positions. Only nonempty deletion lists enter persistence; strict admission failure leaves Local unchanged, reports the failure for active items and `EC_OK` for no-op items. No-op items do not trigger empty-key reclamation. An explicit reservation's Publish still preserves the supplied Local result for each no-op, including an earlier Local error.

The fixed merge operator is `kv_cache_manager.FieldMapMerge.v1`. Location/property records and auxiliary metadata keep their existing encoding. Each persistence batch records the writing queue's sequence together with its changes. Automatic RocksDB flush and compaction remain enabled; no periodic full-database compaction or 100 ms WAL timer is introduced.

New single-queue databases retain format `kvcm-fieldmap-v1`, including the original `S` sequence marker. Opening an existing v1 database with multiple queues atomically upgrades it to `kvcm-fieldmap-v2`: `Q` records the queue count and `S/0`, `S/1`, and subsequent markers record per-queue sequences. Opening a v2 database with a different queue count first validates the stored queue count and all old sequence markers, then atomically replaces them with the new count and zeroed sequences. RocksDB has already recovered the database's WAL before this transition. The stored Key records and auxiliary metadata are neither moved nor reconstructed from queue sequence numbers.

Changing a v2 database back to one queue is supported by the updated binary, but it remains v2 with `Q=1` and `S/0`. It is not a downgrade to the old on-disk format. Older binaries that support only v1 cannot open v2; rolling back the binary requires an appropriate pre-upgrade database or a separately validated migration. Missing or malformed queue/sequence markers cause corruption errors rather than being silently reset by a queue-count change.

## Restart recovery

On restart, RocksDB opens the same Instance directory and recovers its SST/WAL state. The existing cached-backend recovery scans persisted keys, decodes their location/property values, and fills the existing Local index. The manager keeps ordinary operations for that Instance unavailable until the recovery pass is complete. Auxiliary metadata reads needed by recovery remain available.

When dropping on a full queue is enabled, persisted metadata can omit successful memory updates or retain records and fields that memory has removed. Recovery can therefore produce missing or stale index entries, even after a graceful shutdown. Later partial Merge operations do not reconstruct dropped fields or deletions. Creating a new backend object removes the old object's in-memory incomplete-backup flag, but does not repair its database. This default policy in asynchronous memory-primary mode provides best-effort backups rather than complete recovery of the pre-restart Local index.

The query layer propagates recovery and persistence-health errors instead of reporting them as ordinary cache misses. Write sessions retain their original process-local lifecycle; persistence of a location does not make an old write session resumable. Auxiliary counters keep their existing periodic-snapshot behavior and may lag record changes after an abrupt exit. With dropped backups, these counters may differ in either direction from the persisted records and cannot prove backup completeness. Retiring an indexer waits for auxiliary-metadata deletion to reach WAL before releasing its backend.

A lost disk is outside this single-node recovery boundary. Keeping a second manager process without metadata replication does not provide replacement-machine recovery for this backend.

## Build and tests

The production Bazel graph builds pinned RocksDB 9.10.0 from its public source archive, with a fixed SHA-256 and without optional compression-library dependencies. Standalone and custom-workspace dependency declarations use the same public repository recipe.

From the public workspace, run the relevant targets using the repository's configured toolchain:

```sh
bazelisk test \
  //src/master/meta/test:meta_rocks_codec_test \
  //src/master/meta/test:meta_rocks_backend_test \
  //src/master/meta/test:meta_indexer_rocks_recovery_test \
  //src/master/meta/test:meta_storage_backend_manager_test \
  //src/master/manager/test:MetaSearcherTest \
  //src/master/manager/test:CacheManagerTest
```

The CPU-only Client/Master restart regression also exercises real payloads:

```sh
bazelisk test //integration_test/client_test:rocksdb_client_restart_test
```

It starts the production Master with private RocksDB and file-storage directories, then uses the C++ Client to register, allocate, save, finish, match, load and remove cached blocks. Both asynchronous and synchronous persistence modes check byte contents, Instance isolation, new writes after restart, and deleted metadata remaining absent after a second restart. Each Client step runs in a new process. Master restarts use graceful shutdown, which drains pending persistence jobs.

Setup polls the Meta query endpoint rather than treating election health as service readiness. Initial Client registration is followed by a query-readiness wait, and restarts wait for both Instances to finish recovery before running Client operations. Readiness waits are bounded; Client operations and payload comparisons are not retried.

This test connects the Client directly to the Master. It does not cover a Proxy, GPU, remote data-storage service, abrupt termination or machine replacement. Removal checks metadata visibility; it does not assert physical file reclamation.

The test target names and the current build configuration are defined by their BUILD files. Tests using isolated databases must use private temporary directories rather than a serving manager's database directory.
