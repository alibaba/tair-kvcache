# Prometheus Metrics Endpoint

KVCacheManager exposes a Prometheus-compatible metrics scrape endpoint
at `GET /metrics` on the Admin HTTP service port (set by `kvcm.service.admin_http_port`, shown as 6492 in examples).

Per storage backend, `data_storage.total_capacity_bytes` reports logical capacity in bytes (−1 before the first valid sample). For each group and storage type, `cache_manager_group_storage.usage_bytes`, `effective_quota` and `usage_ratio` expose usage, the current budget and their ratio. Automatic quotas also report `refresh_success` and `last_success_time_s`. With an unlimited group byte budget the group usage ratio uses the sum of effective type quotas.

Group and per-type quota usage ratios report `0` when the denominator is zero or unknown, even if usage is positive. The per-type `effective_quota` and the `reference_capacity` of an unlimited group distinguish the two cases. A value of `0` means zero capacity and `-1` means unknown capacity.

## Quick Start

With default settings, the endpoint is enabled automatically. Point
your Prometheus instance at the Admin HTTP port:

```yaml
# prometheus.yml
scrape_configs:
  - job_name: kvcache_manager
    scrape_interval: 15s
    metrics_path: /metrics
    static_configs:
      - targets: ["<host>:6492"]
```

Then query metrics with PromQL:

```promql
# Service QPS (rate over 1 minute)
rate(kvcm_service_query_counter[1m])

# GetCacheLocation block-level hit rate (5-minute window)
rate(kvcm_manager_get_cache_location_hit_block_counter[5m])
  / rate(kvcm_manager_get_cache_location_query_block_counter[5m])

# Storage usage per backend
kvcm_data_storage_storage_usage_ratio
```

## Configuration

The following config keys control the Prometheus endpoint and metric prefix:

| Key | Default | Description |
|---|---|---|
| `kvcm.metrics.enable_prometheus` | `true` | Enable/disable the `GET /metrics` endpoint |
| `kvcm.metrics.prefix` | empty | Unified metric prefix (env `kvcm_metrics_prefix`) shared across Prometheus and MetricsReporter backends (including extensions) |
| `kvcm.metrics.prometheus_prefix` | `kvcm` | Prometheus-specific prefix; overrides `kvcm.metrics.prefix` when set, otherwise falls back to `kvcm.metrics.prefix` (or `kvcm` if both are unset) |

Set via config file, `--env` flag, or environment variable:

```bash
# Disable the endpoint
kv_cache_manager_bin -e 'kvcm.metrics.enable_prometheus=false'

# Set a unified prefix across metrics backends (or export kvcm_metrics_prefix=myapp)
kv_cache_manager_bin -e 'kvcm.metrics.prefix=myapp'

# Override the Prometheus metric name prefix only
kv_cache_manager_bin -e 'kvcm.metrics.prometheus_prefix=myapp'
```

### Common tags from environment variables

The backend-independent setting `kvcm.metrics.env_tag_mappings` resolves
environment variables into process-level tags:

```bash
export APP_WORKSPACE=workspace_a
export APP_DEPLOYMENT=deployment_a
export kvcm_metrics_env_tag_mappings='workspace=APP_WORKSPACE,deployment_name=APP_DEPLOYMENT'
```

Use comma-separated `tag_name=ENV_NAME` mappings. Values are read at startup;
missing or empty variables are skipped. Nonempty values, including leading
and trailing whitespace, are preserved. Restart the process after changing
the mapping or source values. An empty setting adds no tags. Duplicate tag
names, empty names, or malformed mappings fail configuration parsing. The
setting supports the usual config-file, `-e`, and environment-variable
inputs and works independently of the reporter type.

Prometheus merges these tags at export time, including metrics without
existing labels:

```text
kvcm_service_query_counter{deployment_name="deployment_a",workspace="workspace_a"} 12345
```

Label names use the character conversion rules below. Metric labels take
precedence over common tags after conversion. Use deployment dimensions
such as workspace and deployment_name for common tags, and avoid names that
overlap existing business labels after conversion. Preserving a business
label on an individual sample can still collapse distinct series; the
service does not check for cross-series collisions.

When multiple common tags convert to the same label name, startup parsing
prints an ERROR with the duplicate label name, the overwritten value, and
the effective value. Only one value is retained, and startup continues.
For example, `host.name=ENV_A,host-name=ENV_B` both convert to `host_name`.
Avoid such collisions and do not rely on overwrite order. Common-tag name
conversion and collision handling run once at startup.
Common tags named `__*`, `le`, or `quantile` after conversion
are omitted to protect metric names and histogram/summary dimensions.
Startup prints one WARN per omitted tag with its original and normalized name;
metric-specific labels such as `le` are preserved. Values are escaped for
the Prometheus text format. Common tags are not stored in MetricsRegistry,
so `/api/getMetrics` continues to return the original metric tags.

Other metrics backends receive the same resolved key/value pairs through
common initialization parameters and can apply their own rules. Currently,
Prometheus implements common-tag output.

## Output Format

The endpoint outputs the Prometheus text exposition format
(`text/plain; version=0.0.4; charset=utf-8`).

Internal metric names (dotted, e.g. `service.query_counter`) are
translated to Prometheus-compatible names by replacing dots with
underscores and prepending the configured prefix:

```
service.query_counter  ->  kvcm_service_query_counter
meta_indexer.total_key_count  ->  kvcm_meta_indexer_total_key_count
```

`CounterValue` metrics are emitted as `# TYPE ... counter`.
`GaugeValue` metrics are emitted as `# TYPE ... gauge`.

`MetricsTags` (key-value pairs) are emitted as Prometheus labels:

```
kvcm_data_storage_storage_usage_ratio{type="hf3fs",unique_name="nfs_01"} 0.75
kvcm_cache_manager_group_usage_ratio{instance_group="default"} 0.42
```

### Label Conventions

To allow PromQL `join` / aggregation across the `data_storage.*`
metric family, every per-instance `data_storage.*` series uses the
same two labels:

- `type`: backend type, e.g. `hf3fs`, `nfs`, `pace`, `tair_mempool`.
- `unique_name`: the backend instance's `global_unique_name`.

```
kvcm_data_storage_create_counter{type="nfs",unique_name="nfs_01"} 100
kvcm_data_storage_create_keys_counter{type="nfs",unique_name="nfs_01"} 12800
kvcm_data_storage_healthy_status{type="nfs",unique_name="nfs_01"} 1
kvcm_data_storage_storage_usage_ratio{type="nfs",unique_name="nfs_01"} 0.6
```

## Example Output

```
# HELP kvcm_service_query_counter service.query_counter
# TYPE kvcm_service_query_counter counter
kvcm_service_query_counter 12345
# HELP kvcm_service_query_rt_us service.query_rt_us
# TYPE kvcm_service_query_rt_us gauge
kvcm_service_query_rt_us 523.5
# HELP kvcm_meta_indexer_total_key_count meta_indexer.total_key_count
# TYPE kvcm_meta_indexer_total_key_count gauge
kvcm_meta_indexer_total_key_count 42000
# HELP kvcm_data_storage_storage_usage_ratio data_storage.storage_usage_ratio
# TYPE kvcm_data_storage_storage_usage_ratio gauge
kvcm_data_storage_storage_usage_ratio{type="hf3fs",unique_name="store_01"} 0.6
kvcm_data_storage_storage_usage_ratio{type="nfs",unique_name="store_02"} 0.3
```

## Available Metrics

The endpoint exposes all metrics registered in the shared
`MetricsRegistry`. These include both per-query metrics (accumulated
counters and latest-value gauges) and interval metrics (refreshed
every `kvcm.metrics.report_interval_ms`, default 20s).

### Per-Query Metrics

| Metric | Type | Description |
|---|---|---|
| `service.query_counter` | counter | Total query count |
| `service.error_counter` | counter | Total error count |
| `service.query_rt_us` | gauge | Last query response time (us) |
| `service.request_queue_size` | gauge | Reserved; queue depth is not currently collected |
| `grpc.response_counter` | counter | Total gRPC responses, labeled by `server` (`meta`/`admin`), `method` (`Service/Method`), and `grpc_code` (standard status name); counted once per RPC |
| `grpc.request_queue_full` | counter | gRPC requests rejected when the selected worker queue is full, labeled by `rpc_service` (`meta`/`kv_meta`) |
| `manager.request_key_count` | gauge | Keys per request |
| `manager.prefix_match_len` | gauge | Prefix match length |
| `manager.get_cache_location_query_block_counter` | counter | Total blocks queried via GetCacheLocation (cumulative) |
| `manager.get_cache_location_hit_block_counter` | counter | Total blocks hit via GetCacheLocation (cumulative) |
| `manager.prefix_match_time_us` | gauge | Outer total latency for GetHostCacheState-style prefix matching (us) |
| `meta_searcher.indexer_get_time_us` | gauge | Wall time spent reading metadata through MetaIndexer (us) |
| `meta_indexer.get_io_time_us` | gauge | Wall-time union of metadata-backend call intervals; local mode includes LRU/locks/copies, excludes parallel projection, and does not imply Redis I/O |
| `meta_searcher.host_projection_time_us` | gauge | Wall-time union of GetHostCacheState visibility and host/spec projection callback intervals (us) |
| `meta_searcher.host_prefix_reduce_time_us` | gauge | GetHostCacheState normal/Mamba host-prefix reduction time (us) |
| `data_storage.create_keys_counter` | counter | Total created keys |

`grpc.response_counter` counts the final gRPC status the server prepares to send, including framework
`RESOURCE_EXHAUSTED` rejections when the thread quota is exhausted; this status can also indicate other
resource limits. When the main and Admin services share a gRPC port, both use `server=meta`. Business
errors in response bodies remain in `service.error_counter`.
`method` omits the protobuf package prefix, e.g. `MetaService/GetCacheLocation`; methods absent from the protobuf descriptors use `unknown`.

### Interval Metrics

The Meta request pool exports queue capacity, current depth, window maximum and time-weighted average depth,
running requests, queue wait MAX/AVG and execution time MAX/AVG (microseconds). Names are
`service.request_queue_capacity`, `service.request_queue_length`, `service.request_queue_length_max/avg`,
`service.request_running`, `service.request_wait_time_us_max/avg`, and `service.request_execution_time_us_max/avg`.
`service.request_completion_tokens` counts requests still holding a completion token. With the default split,
each pool reports its metrics with `path=fast` or `path=normal`. Single-pool mode omits the label.
`service.request_completed`, `service.request_rejected`, and `service.request_discarded` are cumulative counters;
`service.request_queue_wait_seconds` is a cumulative histogram. Empty timing windows report zero.
See [dispatch metric semantics](design/service_request_dispatch.md). Prometheus replaces dots with underscores
and adds the configured prefix.

| Metric | Type | Description |
|---|---|---|
| `is_leader` | gauge | Whether this node holds the leader lease (1/0), exported as `kvcm_is_leader` |
| `role_state` | gauge | Current leader lifecycle phase, exported as `kvcm_role_state{state="..."}`. The sampled phase is 1 and the other three are 0 |
| `meta_indexer.total_key_count` | gauge | Total keys across all indexers |
| `meta_indexer.total_cache_usage` | gauge | Estimated local metadata memory across all active indexers (bytes) |
| `data_storage.healthy_status` | gauge | Storage backend read availability (1/0) |
| `data_storage.writable_status` | gauge | Storage backend write availability (1/0); 0 in read-only mode |
| `data_storage.storage_usage_ratio` | gauge | Storage usage ratio. A value of 1 means full. TairMempool reports its cached ratio, using -1 before the first sample or when a sample cannot yield a ratio. A failed Meta request preserves the previous reading. Negative readings from backends without capacity support are skipped. Followers remove this metric on the next reporting interval after demotion. Health and writability are reported independently |
| `cache_manager.write_location_expire_size` | gauge | Expired write locations |
| `cache_manager_group.usage_ratio` | gauge | Group KVCM quota usage ratio (excluding EventReport) |
| `cache_manager_instance.key_count` | gauge | Per-instance key count |
| `cache_manager_instance.byte_size` | gauge | Per-instance KVCM quota bytes (excluding EventReport) |
| `cache_manager_instance.meta_cache_usage` | gauge | Estimated per-instance local metadata memory (bytes), labeled by `instance_group` and `instance_id` |

`cache_manager_instance.meta_cache_usage` is collected about every 5 seconds and exported as
`kvcm_cache_manager_instance_meta_cache_usage`. Both this gauge and `meta_indexer.total_cache_usage` read
each instance's latest LRU charge from the group budget sampler. The charge is zero until the first sample.
Caches without a group budget report live usage. Both gauges add separately measured RocksDB memory when
enabled. This memory does not count toward group watermarks. Redis-only mode reports zero.
The gauges update at different times, so the instance sum can temporarily differ from the total. These estimates
exclude some lock and allocator overhead and cannot determine process RSS. `byte_size` measures KVCache data quota usage.

`is_leader` is a node-level metric without storage labels. It reports ownership
of the leader lease (1/0), including promotion/recovery, and does not imply that
business APIs are ready. Reporting only observes role state and does not alter
request admission. Offline tools without a leader-state provider do not export it.

`role_state` observes `LeaderElector::GetRoleState()` on a separate lightweight thread at
`kvcm.metrics.report_interval_ms` (20 seconds by default, capped at one second for role sampling with metadata replication). It performs no network I/O and
holds no business/lifecycle lock, so a blocked recovery, cleanup or ordinary metrics report
cannot prevent phase sampling. All four fixed series are refreshed each interval; old
phases are reset to 0. A phase shorter than the reporting/scraping interval may not be observed.
This is sampled state, not a transition-event history. `is_leader` keeps its existing reporting
path; the two metrics are independent observations, not a transactional readiness snapshot.
`role_state` also works with the dummy reporter because it is published directly into the registry.

Example during promotion:

```text
kvcm_role_state{state="follower"} 0
kvcm_role_state{state="promoting"} 1
kvcm_role_state{state="leader"} 0
kvcm_role_state{state="demoting"} 0
```

To detect a prolonged transition, use this alert expression with a `for` duration such as
`5m`, adjusted to the expected recovery/cleanup time:

```promql
kvcm_role_state{state=~"promoting|demoting"} == 1
```

To select nodes reporting both lease ownership and the stable leader phase:

```promql
(kvcm_is_leader == 1)
and ignoring(state) (kvcm_role_state{state="leader"} == 1)
```

This combination does not guarantee request readiness, complete instance recovery or healthy
dependencies. The metric only exposes the existing state machine; it changes neither admission
nor election/recovery behavior.

For TairMempool, `healthy_status=1` means the backend is open for reads. A meta-service connectivity failure is reflected by `writable_status=0`, allowing read-only degradation. Writability follows the background health probe rather than changing immediately on a single request timeout.

Storage unload removes all metric series tagged with its unique name, including health, writability and capacity. Local sampling checks backend identity before publishing so unloaded backends cannot re-register old series. Unloaded backends are removed from the local registry rather than reporting artificial zero values. While a follower still has loaded backends, health and writability remain actual observations and capacity is omitted.

The available metrics depend on the active reporter.

The GetHostCacheState phase metrics above are nested:
`meta_indexer.get_io_time_us` is inside `meta_searcher.indexer_get_time_us`, and
the indexer/projection/reduction phases are inside `manager.prefix_match_time_us`.
Progressive local queries pipeline backend reads with projection, so these
intervals can overlap and must not be added together. `get_io_time_us` is a
historical name; with `storage_type=local` it contains no Redis network operation.

## Primary and standby monitoring

When `kvcm.meta_replication.enabled` is on, scrape the Admin HTTP port on **both** nodes directly. A scrape through the Ready address misses the standby. The examples assume the default `kvcm` metric prefix and a `kvcm-meta` job with unique replication groups within the job. Adjust names and grouping for your deployment.

```yaml
scrape_configs:
  - job_name: kvcm-meta
    scrape_interval: 15s
    metrics_path: /metrics
    static_configs:
      - targets: ["meta-a:6492", "meta-b:6492"]
rule_files:
  - /etc/prometheus/rules/kvcm_meta_alerts.yml
```

Check `up{job="kvcm-meta"}` and `kvcm_meta_replication_node_phase{job="kvcm-meta"}` for two targets per column. A serving node has phase 3, a positive `serving_epoch` and `accepting_requests=1`. A hot standby has phase 1 and `campaign_eligible=1`. Admission can pause while the leader still holds the lease. A busy single-threaded Admin endpoint can delay scrapes. Initial activation counts as an activation, and a killed process cannot report a demotion.

Use `kvcm_meta_replication_read_ready` to check query admission independently. A readable standby has `read_ready=1` and `accepting_requests=0`.

Import the [Grafana dashboard](examples/kvcm_meta_dashboard.json) and select the data source, job and group. Load the [rules](examples/kvcm_meta_alerts.yml) separately and configure notification routing. Start with the example thresholds and adjust them for the largest checkpoint and the expected recovery time. In `docs/examples`, run `promtool check rules kvcm_meta_alerts.yml` and `promtool test rules kvcm_meta_alerts_test.yml`. Verify deployment with a [planned handoff](api/admin_service.md#leader-demote) in a test group. See [recovery and disk metrics](design/metadata_failover_recovery.md#主备监控) for codes and units.

## QPS-style metrics

| Rate | Prometheus equivalent |
|---|---|
| `service.qps` | `rate(kvcm_service_query_counter[1m])` |
| `service.error_qps` | `rate(kvcm_service_error_counter[1m])` |
| `grpc.response_qps` | `rate(kvcm_grpc_response_counter[1m])`, preserving `server`, `method`, and `grpc_code` labels |
| `data_storage.create_qps` | `rate(kvcm_data_storage_create_counter[1m])` |
| `data_storage.create_keys_qps` | `rate(kvcm_data_storage_create_keys_counter[1m])` |

The underlying counter increases monotonically. Use `rate` to query the per-second rate.

Note that `data_storage.create_keys_qps` is also exported as a Prom
gauge with the latest *batch size* (not a per-second rate). Prefer
`rate(kvcm_data_storage_create_keys_counter[1m])` for the per-second
view, and the gauge only for "the most recent batch size" diagnostics.

## Architecture

The Prometheus endpoint is implemented as a lightweight serializer
(`PrometheusExporter`) that reads the existing `MetricsRegistry` at
scrape time. It does not use any external Prometheus client library.

```
Prometheus  --GET /metrics-->  AdminServiceHttp
                                  |
                                  v
                           PrometheusExporter::Expose()
                                  |
                                  v
                           MetricsRegistry::GetAllMetrics()
                                  |
                                  v
                           text/plain response
```

The endpoint is orthogonal to the `MetricsReporter` pipeline. Any
reporter type (`local`, `logging`, `dummy`) populates
the same `MetricsRegistry`, and the Prometheus endpoint reads from it.

### Active metadata Redis health checks

Both active Redis probes are enabled by default (`kvcm.metrics.redis_health_probe_enabled=true`). To disable them, set `kvcm.metrics.redis_health_probe_enabled=false` in the startup configuration and restart. When disabled, neither probe object nor thread is created, and neither Redis health metric is published. Existing business/election connections and ordinary metric reporting are unaffected.


`kvcm_meta_storage_redis_healthy_status{instance_group="...",host="redis.example",port="6379"}` reports the latest metadata Redis probe:
`1` means connection, required authentication, PING and configured database selection succeeded;
`0` means any step failed or timed out. It covers `redis`, `async_redis`, and the Redis persistent layer
of `cached` (including memory-primary async backups). Loaded Redis groups are probed even without
business requests or registered instances.

A dedicated thread and connection probe every `kvcm.metrics.report_interval_ms` (20 seconds by default,
plus probe duration). Connect and each socket operation have a 1-second timeout, without retries or data writes.
Groups sharing the same URI share a probe per cycle. Probing does not block `/metrics`, capacity collection,
or use the business connection pool. Targets are checked sequentially, so failures can lengthen a cycle.
Labels are `instance_group`, `host` and `port`, using the configured Redis endpoint without resolving
hostnames to IP addresses. Full URIs, credentials and query parameters are not exposed.
Targets include both loaded group configurations and the immutable configuration of existing
instances. Updating a group does not reconnect existing instances, so both old and new endpoints
remain monitored while needed. When a group/host/port has multiple live database or authentication
settings, its gauge is 1 only if all of them pass. Unused old endpoint series are removed.

Only the leader publishes probes for loaded groups. No series is published before the first probe, for
groups with no configured or runtime Redis dependency, or on followers. Removing the last dependency
or demotion removes its series at the next probe-thread check. Busy registry, indexer or lifecycle
locks skip collection/publication without waiting or inventing a failure. Network I/O holds none
of those locks. Shutdown cancels further probes and stops serving/releases leadership before
joining the outstanding probe thread. Absence does not imply health. This metric does not change request admission or verify business read/write permissions,
capacity, data integrity or all Redis shards, or cover
Registry / Coordination Redis.

Example alert (for expected leader series; alert on absence separately):

```promql
kvcm_meta_storage_redis_healthy_status == 0
```

### Coordination Redis health checks

`kvcm_coordination_redis_healthy_status{host="redis.example",port="6379"}` reports this node's
latest independent probe of `kvcm.coordination.uri`: `1` for successful connection, required
authentication, PING and configured database selection; `0` for failure or timeout.
The legacy `kvcm.distributed_lock.uri` option follows the existing configuration rules.
Labels expose only the configured host and port, never credentials, database or full URIs.

All four phases (follower, promoting, leader, demoting) publish this metric regardless of lease ownership.
It reuses the metadata Redis read-only probe on a separate thread and connection. It does not use
election/business connection pools, acquire business/lifecycle locks, write keys, or invoke lock
acquisition, renewal or release. A blocked metadata probe cannot block this probe. Election, request
admission, failure handling and existing metric names/labels are unchanged.

After each probe, the thread waits `max(kvcm.metrics.report_interval_ms, 1000)` milliseconds
(default 20 seconds). Each cycle opens one connection, sends PING, and optionally AUTH, another PING
and SELECT, without retries. Connect and each socket operation have a 1-second timeout; DNS resolution
uses the system resolver and is not bounded by this timeout. This is not a total probe deadline.
The cost is one extra thread and one short connection per cycle per Redis-coordinated node.
Non-Redis coordination backends create no probe thread. Shutdown cancels further probes before
the existing stop/lease-release flow, and joins the outstanding probe afterward.

There is no series before the first result or for memory/file/default coordination backends.
If coordination initialization prevents HTTP startup, the process cannot expose this metric either.
Absence does not mean healthy; monitor process/scrape absence separately. A value of 1 does not verify
Lua/write permissions, lease ownership or service readiness; monitor election state and readiness separately. Unlike metadata Redis health, do not restrict this alert to leaders:

```promql
kvcm_coordination_redis_healthy_status == 0
```
