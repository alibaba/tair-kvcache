# Local RocksDB metadata backend

RocksDB replaces Redis as the persistent metadata store for one active Manager. The existing Instance, Key, CacheLocation, property and write-session models stay the same. Local remains the serving index; RocksDB stores the existing encoded fields on local disk. Cached payload bytes still use the configured data-storage backend.

This mode supports same-volume restart. It does not replicate metadata, recover a lost disk, import Redis records or resume process-local write sessions. Registry and coordination configuration retain their existing behavior.

## Configuration

Select RocksDB through the existing `meta_storage_backend_config`:

```json
{
  "storage_type": "cached",
  "memory_primary": true,
  "storage_uri": "rocksdb:///var/lib/tair-kvcache/meta?persistent_type=rocksdb&capacity=1024"
}
```

The URI path selects the database root. `capacity` is the existing Local capacity in MiB, not a queue limit. Existing shard, batch, sampling, Key-capacity and metadata-snapshot settings continue to apply.

| URI parameter | Default | Meaning |
| --- | --- | --- |
| `async_queue_count` | `1` | Writer queues sharing one Instance database |
| `async_max_size` | `102400` | Queued/in-flight Key operations allowed per queue |
| `async_max_batch` | `204800` | Maximum Key entries grouped into one background write |
| `async_sync_timeout_ms` | `30000` | Timeout for explicit Sync / SyncAll |
| `rocksdb_max_background_jobs` | Automatic | Per-database limit on background flush and compaction jobs. Explicit values range from 2 to 64. |
| `rocksdb_max_subcompactions` | Automatic | Maximum parallel parts of one eligible compaction. Explicit values range from 1 to 8. |
| `rocksdb_async` | `true` | Return after enqueueing; `false` waits for the corresponding WAL write |

One writer keeps the RocksDB default job limit. With multiple writers the automatic limit is the smaller of the writer count and the available CPU count divided by eight, rounded down and clamped to 2–8. On Linux the estimate uses CPU affinity and the CPU quota when available. Automatic limits of four or more jobs enable two subcompactions. All other configurations, including explicit job limits, default to one subcompaction. Set the two options independently on primary and replica storage URIs. Shared thread pools, available CPU and disk throughput may reduce actual concurrency.

One Key operation consumes one slot, including repeated updates to the same Key. Empty location-deletion lists consume no slots. Auxiliary metadata jobs consume a slot. Capacity is released after a writer finishes the job. Each queue receives the full `async_max_size` Key capacity, matching async Redis; the total Key capacity is `async_queue_count * async_max_size`. The legacy `rocksdb_queue_bytes` option is ignored when reading existing URIs.

Writers drain available work without intentionally waiting for a batch. Internal limits of 64 jobs and 16 MiB bound each write group; an admitted first job larger than a group limit runs alone. Same-Key operations use `HashKey(key) % async_queue_count`. Different queues can progress independently; there is no cross-Key transaction or global write order. Keep the default queue count unless workload measurements justify more writers.

Each Instance has a separate database. IDs up to 123 bytes use `instance-<hex ID>`; longer IDs use `instance-sha256-<SHA-256 of ID>`. Opening checks the stored full identity and format. RocksDB file locking prevents concurrent opens of the same directory. Simple cached Instances retain their single named spec and `memory_primary=false` restrictions. Existing Redis/Local configurations and default backend selection are unchanged.

## Write order and completion

RocksDB uses the existing BackendManager routing:

| State and configuration | Write order |
| --- | --- |
| Running, `memory_primary=true` | Local first, then conditional persistence backup |
| Running, `memory_primary=false` | Persistent backend first, then mirror accepted items into Local |
| Recover | Existing persistent-first recovery path |

There is no reservation spanning the Local mutation. The backend filters the previous stage's per-item results and checks capacity when enqueueing. Failed Local items are not backed up. Deletions with `EC_NOENT` can still remove an older persistent value, preserving the existing conditional-delete contract.

Ordinary memory-primary backups are best effort: queue-full backups are dropped and counted, while the Manager keeps the Local result. The existing `AsyncWriteStats.dropped_key_count`, per-Instance reporting and throttled warning expose drops. A later partial Merge does not reconstruct dropped updates or deletions, so recovery can contain missing or stale metadata even after a graceful shutdown.

This policy follows the existing memory-primary/conditional-write contract; there is no separate `rocksdb_drop_on_queue_full` mode. Direct persistent writes report admission errors. `ForceUpsert` and `ForceDelete` use the existing forced-enqueue contract. The Manager's existing DELETING admission and the Executor's Sync-before-physical-delete flow remain in place.

With `rocksdb_async=true`, backend success reports enqueue acceptance and can precede WAL completion. With `rocksdb_async=false`, an admitted write waits for its own WAL completion without a separate foreground wait timeout. `async_sync_timeout_ms` does not make an ordinary synchronous write return a timeout while its job continues. These settings do not replace the Manager's existing result-selection rules: an ordinary Local-primary backup failure does not undo a successful Local mutation.

Each writer groups consecutive jobs into a RocksDB WriteBatch with WAL enabled and `sync=true`, atomically recording progress with the changes. A point read or `Sync(keys)` waits for earlier accepted writes on the queues that own those keys. Keys sharing a queue can still delay each other. Scans, `SyncAll()` and an empty key list wait on all queues. Explicit syncs share one timeout across the selected queues. A fatal write error still fails the entire database. A successful sync covers admitted work only. Auxiliary metadata deletion completes synchronously.

If `StartWriteCache` partially fails, the request marks accepted locations as DELETING and attempts to remove uncertain location IDs before returning. With cached RocksDB, a scheduler worker waits for persistence before physical cleanup. For uncertain writes the worker also checks that the attempted IDs are absent from RocksDB, since a dropped backup delete cannot be detected by a sync alone. Failed confirmation retains the affected URIs. A primary change cancels stale cleanup. When an instance has two pending rollback batches per scheduler worker, new allocations return `EC_OUT_OF_LIMIT`. Already allocated requests can still submit cleanup, and reads and writes requiring no allocation bypass this limit.

## Observing write pressure

For each reporting interval, `cache_manager_instance.async_flush_batch_count` and `async_flush_batch_bytes` report successful RocksDB batches and their total encoded size, including progress records. Divide bytes by the nonzero batch count to get mean batch size. `async_db_write_time_us` is the mean successful `DB::Write` duration, including waits inside RocksDB. Compare it with queue depth, drops, compaction backlog and device latency before tuning concurrency.

For requests with new locations and a nonempty trace ID, `StartWriteCache` samples roughly one trace in 1,024. Compare `allocate_us`, `index_us` and `new_keys` on the same trace to distinguish storage allocation from index updates.

## Stored values and recovery

A business Key stores the existing field map:

```text
L#location-id -> RedisLocationCodec-encoded location value
BP#property  -> original property value
```

`Put` replaces the field map, `Upsert` merges supplied fields, `DeleteLocations` erases selected location fields, and `Delete` removes the Key. The fixed merge operator is `kv_cache_manager.FieldMapMerge.v1`; it treats values as opaque bytes.

Single-queue databases retain `kvcm-fieldmap-v1`. Opening one with multiple queues upgrades it atomically to v2 with per-queue progress markers. Updated binaries can change the queue count, including returning to one queue, but the database remains v2. Older v1-only binaries cannot open that format. Key records are not repartitioned or reconstructed from progress markers.

After restart, RocksDB recovers SST/WAL state and the existing recovery fills Local. Reads during Recover use persistent fallback, partial updates use the existing fill-before-update path, and deletion tombstones prevent late recovery from reviving deleted Keys. No RocksDB-specific all-request health gate is added to Indexer, Searcher or CacheManager. Backend operations return existing error codes through existing error-handling paths.

Auxiliary counters retain their periodic-snapshot behavior and can lag records after abrupt exit. Ordinary Close drains admitted work and retains the database. RemoveInstance uses the existing Trim, residual cleanup, Sync and metadata-deletion flow, then closes the backend. An empty database directory and format/identity headers may remain; no directory-destruction or prepared-retirement states are added.

## Build and tests

The public Bazel graph builds pinned RocksDB 9.10.0 from a fixed source archive and SHA-256, without optional compression dependencies. Relevant targets are:

```sh
bazelisk test \
  //src/master/meta/test:meta_rocks_codec_test \
  //src/master/meta/test:meta_rocks_backend_test \
  //src/master/meta/test:meta_indexer_rocks_recovery_test \
  //src/master/meta/test:meta_storage_backend_manager_test \
  //src/master/manager/test:MetaSearcherTest \
  //src/master/manager/test:CacheManagerTest
```

The CPU-only native Client/Master restart test is:

```sh
bazelisk test //integration_test/client_test:rocksdb_client_restart_test
```

It uses private RocksDB/file-storage directories and a new Client process for every step. Async and sync modes check real payload bytes, Instance isolation, writes after restart and deleted metadata remaining absent after another restart. The fixture waits on the existing Meta request gate and queries without changing the shared Worker framework. These Master restarts are graceful; separate backend/indexer cases cover synchronized writes surviving abrupt termination. Proxy, GPU, remote payload services and machine replacement are outside this test.
