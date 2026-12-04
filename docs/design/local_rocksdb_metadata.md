# Local RocksDB metadata backend

The RocksDB backend replaces the external metadata store for a single manager. It keeps the existing Instance, Key, CacheLocation, property and write-session models. The Local backend remains the online index; RocksDB stores the existing encoded location and property fields on a local disk.

This mode supports a single active manager and same-volume restart. Replication and recovery on a replacement machine require additional work. Coordination and registry configuration retain their existing behavior. Existing Redis metadata is not automatically imported.

## Configuration

Use the existing cached backend with a Local index and a RocksDB persistent backend:

```json
{
  "storage_type": "cached",
  "memory_primary": true,
  "storage_uri": "rocksdb:///var/lib/tair-kvcache/meta?persistent_type=rocksdb&cache_type=local&capacity=1024&rocksdb_async=true"
}
```

Place this object in the existing `meta_storage_backend_config`. `capacity` is the Local backend's capacity in MiB. Changing the metadata backend does not change the data-storage URI or move cached payload bytes.

| URI parameter | Default | Meaning |
| --- | --- | --- |
| URI path, or `rocksdb_path` | required absolute path | Parent directory for the local databases |
| `rocksdb_async` | `true` | Return after Local publication and queue publication; `false` additionally waits for the corresponding WAL write |
| `rocksdb_queue_items` | `1024` | Maximum queued/reserved persistence jobs |
| `rocksdb_queue_bytes` | `67108864` | Maximum retained encoded job memory |
| `rocksdb_sync_timeout_ms` | `30000` | Timeout for a persistence-prefix wait |

Each Instance uses a separate `instance-<hex-encoded-instance-id>` database directory below the configured root. Preserve these directories across manager restarts. Database file locking prevents concurrent opens of the same directory. Stored format and Instance identity are checked before using an existing database.

The existing Redis and pure Local configurations keep their original behavior. RocksDB is registered as a persistent backend for `cached`, rather than as a replacement for the Local online index. The existing restriction on combining `disable_write_session` with `memory_primary` is retained.

## Memory and write flow

The serving data stays in the existing Local backend. There is no additional generic full-record image or query directory. Pending encoded persistence jobs and RocksDB's own MemTable/read caches also use memory.

```text
Validate and prepare the requested location/property changes
  -> Reserve bounded persistence queue space and encode the field changes
  -> Apply the original Local operation
  -> Publish only the items accepted by Local
  -> Return the original per-item result, subject to persistence admission errors

Background writer, in reservation order:
  -> Build one WriteBatch for the job
  -> Write the field changes and persistence sequence with WAL enabled, sync=true
  -> Complete the job and release queue capacity
```

Queue reservation happens before the Local mutation. A queue-capacity rejection therefore leaves the Local index unchanged. An abandoned reservation is cancelled so it cannot block later jobs. This mechanism does not wait for several client requests to accumulate.

With `rocksdb_async=true`, a successful response can precede WAL completion. A process crash can lose that acknowledged tail even when its disk survives. With `rocksdb_async=false`, the corresponding successful metadata write waits for its WAL. This setting does not change the other steps required by the original public operation.

`Sync(keys)` and `SyncAll()` wait for the real accepted persistence prefix, even in asynchronous mode. The current implementation uses a global prefix for both methods; it may wait for unrelated earlier keys. Normal Close drains published jobs. An unpublished reservation at Close immediately fails pending waits and makes Close unsuccessful. Concurrent Close calls are serialized; active disk readers finish before the database is released.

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
- `DeleteLocations`: Merge erasures for the supplied location fields.
- `Delete`: remove the whole business key.

Deleted or failed Local items retain the original conditional second-stage semantics. In particular, a deletion with `EC_NOENT` can still remove an older persistent value. Empty field maps are treated consistently by lookup, existence checks and scans. Recreating a deleted key cannot resurrect fields from its previous value.

The fixed merge operator is `kv_cache_manager.FieldMapMerge.v1`; the database marker is `kvcm-fieldmap-v1`. Metadata counters use a separate key. Each persistence batch records its sequence together with its changes. Automatic RocksDB flush and compaction remain enabled; no periodic full-database compaction or 100 ms WAL timer is introduced.

## Restart recovery

On restart, RocksDB opens the same Instance directory and recovers its SST/WAL state. The existing cached-backend recovery scans persisted keys, decodes their location/property values, and fills the existing Local index. The manager keeps ordinary operations for that Instance unavailable until the recovery pass is complete. Auxiliary metadata reads needed by recovery remain available.

The query layer propagates recovery and persistence-health errors instead of reporting them as ordinary cache misses. Write sessions retain their original process-local lifecycle; persistence of a location does not make an old write session resumable. Auxiliary counters keep their existing periodic-snapshot behavior and may lag record changes after an abrupt exit. Retiring an indexer waits for auxiliary-metadata deletion to reach WAL before releasing its backend.

A lost disk is outside this single-node recovery boundary. Keeping a second manager process without metadata replication does not provide replacement-machine recovery for this backend.

## Build and tests

The production Bazel graph builds pinned RocksDB 9.10.0 from its public source archive, with a fixed SHA-256 and without optional compression-library dependencies. Both standalone and parent-overlay dependency declarations use the same repository rule.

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
