# Prometheus Metrics 端点

KVCacheManager 在 Admin HTTP 服务端口（以 `kvcm.service.admin_http_port` 配置为准，示例为 6492）上提供了兼容 Prometheus
的指标抓取端点 `GET /metrics`。

每个存储后端通过 `data_storage.total_capacity_bytes` 上报总字节数，首次取得有效容量前为 -1。按 Group 和存储类型查看 `cache_manager_group_storage.usage_bytes`、`effective_quota` 和 `usage_ratio`，分别为用量、当前有效额度和两者之比。自动额度还提供 `refresh_success` 和 `last_success_time_s`。Group 总额度不限时，总水位用各类型有效额度之和作分母。

Group 和分类型的 quota 水位在分母为零或未知时都上报 `0`，即使已有用量。查看分类型的 `effective_quota` 或总额度不限时的 Group `reference_capacity` 可以区分这两种情况。其中 `0` 表示额度为零，`-1` 表示未知。

## 快速开始

默认配置下该端点自动启用。将 Prometheus 实例指向 Admin HTTP 端口即可：

```yaml
# prometheus.yml
scrape_configs:
  - job_name: kvcache_manager
    scrape_interval: 15s
    metrics_path: /metrics
    static_configs:
      - targets: ["<host>:6492"]
```

然后使用 PromQL 查询指标：

```promql
# 服务 QPS（1 分钟速率）
rate(kvcm_service_query_counter[1m])

# GetCacheLocation Block 级命中率（5 分钟窗口）
rate(kvcm_manager_get_cache_location_hit_block_counter[5m])
  / rate(kvcm_manager_get_cache_location_query_block_counter[5m])

# 每个后端的存储使用率
kvcm_data_storage_storage_usage_ratio
```

## 配置

以下配置项控制 Prometheus 端点及指标前缀：

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `kvcm.metrics.enable_prometheus` | `true` | 启用/禁用 `GET /metrics` 端点 |
| `kvcm.metrics.prefix` | 空 | 统一监控指标前缀（环境变量 `kvcm_metrics_prefix`），同时提供给 Prometheus 和各 MetricsReporter（含扩展后端） |
| `kvcm.metrics.prometheus_prefix` | `kvcm` | Prometheus 专用指标名称前缀；优先级高于 `kvcm.metrics.prefix`，未配置时回退到 `kvcm.metrics.prefix`（均未配置时为 `kvcm`） |

可通过配置文件、`--env` 启动参数或环境变量进行设置：

```bash
# 禁用端点
kv_cache_manager_bin -e 'kvcm.metrics.enable_prometheus=false'

# 统一设置所有监控后端的指标前缀（也可以用环境变量 kvcm_metrics_prefix=myapp）
kv_cache_manager_bin -e 'kvcm.metrics.prefix=myapp'

# 仅覆盖 Prometheus 指标名称前缀
kv_cache_manager_bin -e 'kvcm.metrics.prometheus_prefix=myapp'
```

### 公共环境变量 tag

公共配置 `kvcm.metrics.env_tag_mappings` 支持将环境变量解析为进程级 tag：

```bash
export APP_WORKSPACE=workspace_a
export APP_DEPLOYMENT=deployment_a
export kvcm_metrics_env_tag_mappings='workspace=APP_WORKSPACE,deployment_name=APP_DEPLOYMENT'
```

配置格式是 `tag名=源环境变量名`，多个映射以逗号分隔。启动时读取源变量，
变量不存在或值为空时跳过；非空值（包括首尾空白）保持原样。修改后需重启。
空配置不添加 tag，重复 tag 名、
空名或错误的映射语法会使配置解析失败。配置遵循 KVCM 的配置文件、`-e`
参数及系统环境变量入口，独立于 reporter 类型。

Prometheus 在导出阶段合并这些 tag，包括原本没有 tag 的指标：

```text
kvcm_service_query_counter{deployment_name="deployment_a",workspace="workspace_a"} 12345
```

label 名沿用下述字符转换规则；转换后与指标自身 label 重名时，指标自身的值优先。
公共 tag 应使用 workspace、deployment_name 等部署维度，转换后的名称不要与已有业务
label 重名。即使单条输出保留了业务 label，也可能让原本不同的序列变得相同；
服务不检查跨序列冲突。

多个公共 tag 转换为同一个 label 名时，启动解析会输出 ERROR，
打印重名的 label、被覆盖的值和最终生效的值，最终只保留一个值，服务继续启动。
例如 `host.name=ENV_A,host-name=ENV_B` 都转换为 `host_name`；配置者应避免这种重名，
不依赖冲突时的覆盖顺序。名称转换和公共 tag 冲突处理只在启动时执行。
公共 tag 中的保留 label 名 `__*`、`le` 和 `quantile` 被忽略，以保护指标名和
histogram/summary 的维度。启动时对每个被忽略的 tag 输出一行 WARN，说明原始 tag 名和
转换后的 label 名；指标自身的 `le` 等 label 正常保留。值按 Prometheus
文本格式转义。公共 tag 不写入 MetricsRegistry，因此 `/api/getMetrics` 返回原始 tag。

其他 metrics 后端可通过公共初始化参数获取相同的 tag key/value，并按各自规则处理；
当前已适配的输出后端是 Prometheus。

## 输出格式

端点输出 Prometheus 文本展示格式
（`text/plain; version=0.0.4; charset=utf-8`）。

内部指标名称（点分隔，如 `service.query_counter`）会被转换为
Prometheus 兼容的名称——将点替换为下划线，并添加配置的前缀：

```
service.query_counter  ->  kvcm_service_query_counter
meta_indexer.total_key_count  ->  kvcm_meta_indexer_total_key_count
```

`CounterValue` 类型的指标以 `# TYPE ... counter` 输出。
`GaugeValue` 类型的指标以 `# TYPE ... gauge` 输出。

`MetricsTags`（键值对）以 Prometheus 标签形式输出：

```
kvcm_data_storage_storage_usage_ratio{type="hf3fs",unique_name="nfs_01"} 0.75
kvcm_cache_manager_group_usage_ratio{instance_group="default"} 0.42
```

### Label 规范

为了让 `data_storage.*` 系列指标能在 PromQL 中互相 `join` /
聚合，所有按存储实例维度的 `data_storage.*` 序列统一使用两个
label：

- `type`：后端类型，例如 `hf3fs`、`nfs`、`pace`、`tair_mempool`。
- `unique_name`：后端实例的 `global_unique_name`。

```
kvcm_data_storage_create_counter{type="nfs",unique_name="nfs_01"} 100
kvcm_data_storage_create_keys_counter{type="nfs",unique_name="nfs_01"} 12800
kvcm_data_storage_healthy_status{type="nfs",unique_name="nfs_01"} 1
kvcm_data_storage_storage_usage_ratio{type="nfs",unique_name="nfs_01"} 0.6
```

## 输出示例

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

## 可用指标

该端点导出 `MetricsRegistry` 中注册的所有指标，包括逐请求指标（累积
计数器和最新值仪表）以及周期性指标（每 `kvcm.metrics.report_interval_ms`
刷新一次，默认 20 秒）。

### 逐请求指标

| 指标 | 类型 | 说明 |
|---|---|---|
| `service.query_counter` | counter | 总查询次数 |
| `service.error_counter` | counter | 总错误次数 |
| `service.query_rt_us` | gauge | 最近一次查询响应时间（微秒） |
| `service.request_queue_size` | gauge | 预留指标，当前未采集队列深度 |
| `grpc.response_counter` | counter | gRPC 响应总数，按 `server`（`meta`/`admin`）、`method`（`Service/Method`）和 `grpc_code`（标准状态码名称）区分，每个 RPC 计一次 |
| `grpc.request_queue_full` | counter | 选中的队列已满而拒绝的 gRPC 请求总数，按 `rpc_service`（`meta`/`kv_meta`）区分 |
| `manager.request_key_count` | gauge | 每次请求的 key 数量 |
| `manager.prefix_match_len` | gauge | 前缀匹配长度 |
| `manager.get_cache_location_query_block_counter` | counter | GetCacheLocation 查询的 Block 总数（累计） |
| `manager.get_cache_location_hit_block_counter` | counter | GetCacheLocation 命中的 Block 总数（累计） |
| `manager.prefix_match_time_us` | gauge | GetHostCacheState 等前缀匹配的外层总延迟（微秒） |
| `meta_searcher.indexer_get_time_us` | gauge | MetaSearcher 调用 MetaIndexer 读取 metadata 的墙钟时间（微秒） |
| `meta_indexer.get_io_time_us` | gauge | metadata backend 调用区间的墙钟并集；local 模式包含 LRU/锁/复制，不包含并行 projection，也不表示 Redis I/O |
| `meta_searcher.host_projection_time_us` | gauge | GetHostCacheState location 可见性及 host/spec projection 回调区间的墙钟并集（微秒） |
| `meta_searcher.host_prefix_reduce_time_us` | gauge | GetHostCacheState 普通/Mamba host 前缀归约时间（微秒） |
| `data_storage.create_keys_counter` | counter | 已创建 key 总数 |
| `cache_manager_instance.event_report_location_lifetime_min_us` | gauge | 最近有效 BLOCK_DELETE 批次中，成功删除的 Location 的最短存活时间（微秒） |
| `cache_manager_instance.event_report_location_lifetime_max_us` | gauge | 同一批次的最长存活时间（微秒） |
| `cache_manager_instance.event_report_location_lifetime_avg_us` | gauge | 同一批次的平均存活时间（微秒） |

`grpc.response_counter` 统计服务端准备发送的最终 gRPC 状态，包含线程配额耗尽时框架返回的
`RESOURCE_EXHAUSTED`；该状态也可能来自其他资源不足。主服务与 Admin 共用 gRPC 端口时统一记为
`server=meta`，业务响应体中的错误仍由 `service.error_counter` 统计。
`method` 省略 protobuf 包名前缀，例如 `MetaService/GetCacheLocation`；无法在 protobuf 描述中识别的方法统一记为 `unknown`。

### 周期性指标

Meta 工作池另提供 `service.request_queue_capacity`、`request_queue_length`、
`request_queue_length_max`、`request_queue_length_avg`、`request_running`，以及
`service.request_wait_time_us_max/avg`、`service.request_execution_time_us_max/avg`。
`service.request_completion_tokens` 统计尚未释放完成令牌的请求。双池模式为各池指标增加 `path=fast` 或 `path=normal` 标签，单池模式不加该标签。
MAX/AVG 按上报窗口计算，队列平均值按时间加权；无样本窗口为 0。
`service.request_completed`、`request_rejected`、`request_discarded` 是累计计数；
`service.request_queue_wait_seconds` 是累计 histogram。详见[请求分发指标口径](design/service_request_dispatch.md)。
Prometheus 指标名将点替换为下划线，并添加配置的前缀。

| 指标 | 类型 | 说明 |
|---|---|---|
| `is_leader` | gauge | 本节点是否持有 leader 租约（1/0），导出为 `kvcm_is_leader` |
| `role_state` | gauge | 选主生命周期阶段，导出为 `kvcm_role_state`；`state` 标签为 `follower`、`promoting`、`leader`、`demoting`，当前采样阶段为 1，其余为 0 |
| `meta_indexer.total_key_count` | gauge | 所有索引器的 key 总数 |
| `meta_indexer.total_cache_usage` | gauge | 所有活跃索引器的本地元数据估算内存总量（字节） |
| `data_storage.healthy_status` | gauge | 存储后端读取可用状态（1/0） |
| `data_storage.writable_status` | gauge | 存储后端写入可用状态（1/0）；只读降级时为 0 |
| `data_storage.storage_usage_ratio` | gauge | 存储使用率，1 表示已满。TairMempool 上报缓存的水位，首次采样前或样本无法计算水位时为 -1。Meta 请求失败时保留最近一次水位。未实现容量查询的后端返回负值时跳过更新。follower 在降级后的下一次上报周期移除该指标。健康状态及可写状态独立上报 |
| `cache_manager.write_location_expire_size` | gauge | 已过期的写入位置数量 |
| `cache_manager_group.usage_ratio` | gauge | 实例组 KVCM 配额容量使用率（不含 EventReport） |
| `cache_manager_instance.key_count` | gauge | 单实例 key 数量 |
| `cache_manager_instance.byte_size` | gauge | 单实例 KVCM 配额字节大小（不含 EventReport） |
| `cache_manager_instance.meta_cache_usage` | gauge | 单实例本地元数据估算内存（字节），标签为 `instance_group`、`instance_id` |

`cache_manager_instance.meta_cache_usage` 约每 5 秒采集一次，Prometheus 名称为
`kvcm_cache_manager_instance_meta_cache_usage`。该指标与 `meta_indexer.total_cache_usage` 都读取
Group 最近一次巡检记录的实例 LRU 用量。首次巡检前该值为 0，未绑定 Group 预算的缓存按实时用量统计。
启用 RocksDB 时，两项指标还会加上单独采集的 RocksDB 内存用量，这部分不计入 Group 水位。纯 Redis 模式为 0。
两项指标的上报时间不同，实例之和与总量可能暂时有差异。估算值不包含全部锁和分配器开销，不能用于推算进程 RSS。
`byte_size` 表示 KVCache 数据的配额用量。

`is_leader` 是无存储标签的节点级指标，表示是否持有 leader 租约（1/0），包含晋升恢复阶段，
不代表业务 API 已就绪。采集只观察角色状态，不改变请求准入；未安装 leader 状态回调的离线工具不导出该指标。

`role_state` 由独立轻量线程读取 `LeaderElector::GetRoleState()`，周期为
`kvcm.metrics.report_interval_ms`（默认 20 秒），启用主备复制后该采样周期最多为 1 秒。不访问网络、不持业务或生命周期锁，
恢复、清理或普通指标采集阻塞时仍可采样。每轮刷新固定的四条序列，旧阶段归零。
短于上报/抓取周期的阶段可能采不到；这是当前状态的周期采样，不是状态切换事件记录。
`is_leader` 保留原有采集路径，两者是独立采样，不是事务性的服务就绪快照。
`role_state` 直接写入指标注册表，使用 dummy reporter 时也会发布。

晋升期间的输出示例：

```text
kvcm_role_state{state="follower"} 0
kvcm_role_state{state="promoting"} 1
kvcm_role_state{state="leader"} 0
kvcm_role_state{state="demoting"} 0
```

检测晋升或降级耗时过长，可使用以下表达式，并设置例如 `for: 5m`，按预期恢复/清理耗时调整：

```promql
kvcm_role_state{state=~"promoting|demoting"} == 1
```

筛选同时报告持有租约且处于稳定主节点阶段的节点：

```promql
(kvcm_is_leader == 1)
and ignoring(state) (kvcm_role_state{state="leader"} == 1)
```

该组合不保证请求入口已就绪、所有实例恢复完成或依赖均健康；指标只暴露现有状态机，
不改变请求准入及选主、恢复、降级行为。

对于 TairMempool，`data_storage.healthy_status` 为 1 表示后端已打开、可提供读取；meta-service 连接异常由 `data_storage.writable_status=0` 表示，此时后端可进入只读模式。可写状态由后台健康探测更新，单次请求超时不代表指标立即变化。超时参数见[配置说明](configuration.md#tairmempool)。

存储卸载时同步移除带有其 unique_name 的所有指标序列，包括健康、可写和容量指标。Local 在途采样发布前校验后端身份，防止卸载后重新注册旧指标；已卸载后端的指标从本地注册表移除，不再用零值占位。follower 尚保留后端时，健康及可写指标继续反映实际状态，容量指标不输出。

指标列表取决于启用的 reporter。

上述 GetHostCacheState 分段指标是嵌套关系：`meta_indexer.get_io_time_us` 位于
`meta_searcher.indexer_get_time_us` 内，后者与 projection/reduce 又位于
`manager.prefix_match_time_us` 内。渐进 local 查询会流水化 backend read 与 projection，两者可能重叠，排障时
不能把它们相加。`get_io_time_us` 是历史命名；当实例使用 `storage_type=local` 时没有 Redis 网络调用。

## 主备监控

开启 `kvcm.meta_replication.enabled` 后，分别抓取每列两台 KVS-Meta 的 Admin HTTP 端点。只抓 Ready 地址会漏掉备机恢复和失主事件。已有采集任务时先检查两台机器的 `up`，再检查采集白名单和指标前缀，避免重复配置。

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

1. 将示例地址替换为两个节点的实际地址，合并到现有 Prometheus 配置。使用平台托管采集时，配置等价的两个采集目标。默认前缀为 `kvcm`。同一 job 中各列的 `replication_group` 必须唯一，多集群部署可按集群拆分 job。
2. 查询 `up{job="kvcm-meta"}` 和 `kvcm_meta_replication_node_phase{job="kvcm-meta"}`。每列应看到两个不同的 `instance`。正常主机处于阶段 3、`serving_epoch` 为正且 `accepting_requests=1`。热备处于阶段 1 且 `campaign_eligible=1`。单独查看 `kvcm_meta_replication_read_ready` 判断是否可接收查询。可读热备的 `read_ready=1`，`accepting_requests=0`。
3. 在 Grafana 导入[面板模板](examples/kvcm_meta_dashboard.json)，选择 Prometheus 数据源、job 和复制组。将[示例规则](examples/kvcm_meta_alerts.yml)放入配置的规则路径并加载，或导入平台规则管理器。告警接收人和通知渠道单独配置。若使用其他 job 名或前缀，同步调整模板和规则。
4. 在测试列做一次[计划交接](api/admin_service.md#leader-demote)，核对两个节点的角色互换、旧主手动降级计数和新主激活计数。首次启动也可能产生激活，进程重启会重置计数，使用 `increase` 在各节点上分别计算后再按列汇总。

```promql
sum by (job, replication_group) (
  increase(kvcm_meta_replication_leader_activations_total{job="kvcm-meta"}[15m])
)
```

示例规则以 15 分钟激活至少 3 次、磁盘水位 85% 和 90%、连续恢复失败至少 3 次为起点。请根据磁盘容量、最大快照和恢复耗时调整。两端都无法采集时优先排查采集失败，不能仅凭缺少样本断定主备均无法服务。服务发现已移除的目标不会持续产生 `up=0`，应额外核对平台部署清单。

角色与请求准入在进程内独立采样，其他周期指标按 `kvcm.metrics.report_interval_ms` 更新。单线程 Admin HTTP 忙时抓取可能延迟。短暂切换可能发生在两次抓取之间。事件计数可以补充判断，无法追溯进程被强杀前未被采集的数据。完整字段与故障码见[主备监控说明](design/metadata_failover_recovery.md#主备监控)。

从 `docs/examples` 运行 `promtool check rules kvcm_meta_alerts.yml` 和 `promtool test rules kvcm_meta_alerts_test.yml` 可校验规则。部署服务只会暴露指标，采集、面板和告警通知均由监控平台管理。

## QPS 类指标

| 速率 | Prometheus 等价 |
|---|---|
| `service.qps` | `rate(kvcm_service_query_counter[1m])` |
| `service.error_qps` | `rate(kvcm_service_error_counter[1m])` |
| `grpc.response_qps` | `rate(kvcm_grpc_response_counter[1m])`，保留 `server`、`method`、`grpc_code` 维度 |
| `event_report.qps` | `rate(kvcm_event_report_request_counter[1m])` |
| `event_report.error_qps` | `rate(kvcm_event_report_error_counter[1m])` |
| `data_storage.create_qps` | `rate(kvcm_data_storage_create_counter[1m])` |
| `data_storage.create_keys_qps` | `rate(kvcm_data_storage_create_keys_counter[1m])` |

用 `rate` 查询底层 counter 的每秒速率。

`event_report.*` 按固定标签 `instance_group`、`instance_id`、`type` 和
`event_type` 拆分。其中 `type` 为 `event_report_l1p5` 或
`event_report_l2`，`event_type` 为协议定义的六种事件类型之一（未知值
统一记为 `unknown`）。一个批量请求包含某事件类型时，该类型 QPS 计一次；
同一请求内同类型的多个 event 不重复计数。`event_report.request_rt_us`
记录整次 `ReportEvent` 请求的端到端耗时；请求失败时
`event_report.error_qps` 按该请求包含的事件类型分别计一次。

注：`data_storage.create_keys_qps` 在 Prom 侧也会以 gauge 形式
导出"最近一次批次大小"（不是每秒速率）。每秒速率请使用
`rate(kvcm_data_storage_create_keys_counter[1m])`，gauge 仅作
"最近一次批次大小"诊断用。

## 架构

Prometheus 端点通过一个轻量级序列化器（`PrometheusExporter`）实现，
在抓取时读取已有的 `MetricsRegistry`。不依赖任何外部 Prometheus
客户端库。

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
                           text/plain 响应
```

该端点与 `MetricsReporter` 管线正交。任何 reporter 类型（
`local`、`logging`、`dummy`）都向同一个 `MetricsRegistry` 写入数据，
Prometheus 端点从中读取。

### 元数据 Redis 主动健康探测

两类 Redis 主动探测默认开启（`kvcm.metrics.redis_health_probe_enabled=true`）。如需关闭，可在启动配置中设置 `kvcm.metrics.redis_health_probe_enabled=false`，重启生效。关闭时不创建探测对象和线程，也不发布这两类 Redis 健康指标；业务和选主连接、普通指标上报不受该开关影响。


`kvcm_meta_storage_redis_healthy_status{instance_group="...",host="redis.example",port="6379"}` 表示 KVCM 到该组元数据 Redis 的最近一次探测结果：
`1` 为连接、必要的认证、PING 和配置的 DB 选择均成功；`0` 为其中任一步失败或超时。
该指标覆盖 `redis`、`async_redis`，以及 `cached` 的 Redis 持久层（包括 memory-primary 异步备份），
即使没有业务请求或 Instance，也会对已加载的 Redis InstanceGroup 发起探测。

探测使用独立线程和连接，按 `kvcm.metrics.report_interval_ms` 周期运行（默认 20 秒，另加探测耗时），
连接及每次 socket I/O 超时均为 1 秒，不重试、不写入业务数据。相同 URI 的组每轮共享一次探测结果。
它不会阻塞 `/metrics`、容量采集或占用业务连接池；多 Redis 目标按顺序探测，故障时一轮可能超过配置周期。
标签包含 `instance_group`、`host` 和 `port`；地址取自配置中的 Redis URI，域名不解析成 IP。
不暴露完整 URI、认证信息或 query 参数。探测目标包含组的当前配置和已有实例实际初始化时的配置：
更新组配置不会重连已有实例，因此仍被使用的旧地址和新地址会同时受到监控。
同一组/host/port 对应多个 DB 或认证配置时，全部探测成功才汇报 1；不再使用的旧地址序列才会移除。

仅 leader 发布该指标。首次探测完成前、既无配置也无运行时 Redis 依赖的组、follower 均不发布；
最后一个依赖被移除或节点降为 follower 后，旧序列在探测线程下一次检查时移除，不能把缺失解释为健康。
注册表、索引器或生命周期锁忙时跳过采集/发布，不等待、不将忙误报为故障；网络 I/O 不持有这些锁。
停机先取消后续探测，原有停服和释放 leader 流程完成后再等待正在进行的探测线程退出。
本指标不改变请求准入，也不代表 Redis 业务读写权限、容量、数据完整性或所有分片均正常，
不覆盖 Registry / Coordination Redis。

告警示例（仅适用于预期由 leader 发布的序列；缺失应另设告警）：

```promql
kvcm_meta_storage_redis_healthy_status == 0
```

### 选主协调 Redis 健康指标

`kvcm_coordination_redis_healthy_status{host="redis.example",port="6379"}` 表示本节点对
`kvcm.coordination.uri` 指定 Redis 的最近一次独立探测结果：`1` 为连接、必要的认证、
PING 和配置的 DB 选择成功，`0` 为失败或超时。旧配置 `kvcm.distributed_lock.uri` 仍按原有规则生效。
标签仅包含配置的 host 和 port，不暴露凭据、DB 或完整 URI。

该指标在 follower、promoting、leader、demoting 阶段都采集，不依赖是否持锁。
它复用元数据 Redis 的只读探测实现，但拥有独立线程和连接，不占用选主或业务连接池，
不调用抢锁、续约、解锁或写入接口，不持业务/生命周期锁；元数据探测阻塞也不会阻塞它。
原有选主、请求准入、故障处理、元数据指标的名称及标签均不变。

每轮完成后等待 `max(kvcm.metrics.report_interval_ms, 1000)` 毫秒，默认 20 秒。
每轮新建一个连接并执行 PING，必要时增加 AUTH、再次 PING 和 SELECT；无重试。
连接和每次 socket I/O 超时为 1 秒，DNS 解析仍受系统 resolver 控制，这不是整轮探测的总超时。
开销为每个 Redis 协调节点一个线程及每轮一个短连接；不配置 Redis 协调后端时不创建探测线程。
停机先取消后续探测，完成原有停服/释放 leader 流程后再等待探测退出。

首轮探测完成前、使用 memory/file/默认协调后端时无此序列；进程若因协调后端初始化失败
而未启动 HTTP 服务，也无法暴露该指标。缺失不能当作健康，应另设进程/采集缺失告警。
`1` 不证明 Lua 脚本/写权限、租约或服务就绪状态正常；选主状态和服务就绪状态需要独立监控。与元数据指标不同，此告警不要限定 leader：

```promql
kvcm_coordination_redis_healthy_status == 0
```
