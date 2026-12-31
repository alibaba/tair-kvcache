# KVCM 环境变量自动初始化

KVCM 启动时，若目标 Instance Group 不存在，可从环境变量创建 Storage 和 Group。已有同名 Group 时，普通重启不会覆盖现有配置；需要按环境变量更新时，显式执行同步命令。

## 1. 先配置环境变量

在平台中设置下列环境变量。**每个变量的值都是一个 JSON 对象字符串**，不是 JSON 文件路径。

| 环境变量 | 作用 | 何时填写 |
|---|---|---|
| `KVCM_L1P5_STORAGE` | 创建 L1.5 EventReport Storage | 需要 L1.5 时 |
| `KVCM_L2P_STORAGE` | 创建 L2 EventReport Storage | 需要 L2 时 |
| `KVCM_PACE_STORAGE` | 创建 PACE Storage | 需要 PACE 时 |
| `KVCM_INSTANCE_GROUP` | 首次创建公共 Instance Group；显式同步时可更新 | 配置了任一 Storage 时必填 |

三个 Storage 变量可以单独设置，也可以组合。它们的 `unique_name` 必须各不相同。没有配置任何 Storage 时，Bootstrap 跳过资源初始化，不会创建、更新或删除已有资源。

首次初始化空注册表时，Master 优先使用显式指定的 `kvcm.startup_config` 文件。未指定文件时，若 Master 收到非空的 `KVCM_INSTANCE_GROUP` 和至少一个非空的 Storage 环境变量，则跳过内置资源，由 Bootstrap 创建业务资源。否则 Master 创建 `nfs_01` 存储和 `default` 组，组内本地索引容量固定为 64 MiB。重启时从注册表恢复，配置与旧版内置模板完全一致的 `default` 组也按 64 MiB 计入预算，保留原记录。

升级或调低内存上限前，请检查已有组的索引额度，必要时先缩小或删除不再使用的空组。若恢复时各组所需的索引容量总和超出 Master 预算，整批恢复失败，所有实例均不会发布。此时无法在线调整组配置，需先恢复足够的内存预算并重新启动 Master。

**环境变量何时生效**

- **普通启动只做首次初始化**：同名 Group 不存在时，创建所需的 Storage 和 Group；同名 Group 已存在时，跳过整个初始化。比如手工用 `kvcm_ops update_instance_group` 修改 quota 后，普通重启会保留这个修改。
- **需要用环境变量更新已有 Group 时，显式同步一次**：在 Leader 容器中执行 `python3 -m kvcm_ops bootstrap --reconcile`。命令会比较并更新受管理字段，输出操作结果；如果提示需要重启 KVCM，再由执行者重启。
- **手工创建的同名 Group 也视为已初始化**：普通启动不会因为它并非由 bootstrap 创建，就自动接管或覆盖它。

以下组合只改变 Storage 类型；Group 的 quota、reclaim、`metadata_backend_mode` 和 Meta Redis 参数保持一致，数值需按实际部署调整。**`metadata_backend_mode` 不会自动默认为 `3`**；需要该值时必须显式填写。

### 组合示例：只配置 L2

以下是 shell 写法；在平台中配置时，将单引号**内**的 JSON 分别作为变量值：

```bash
export KVCM_L2P_STORAGE='{"unique_name":"vineyard_s_test"}'
export KVCM_INSTANCE_GROUP='{"name":"group_test","quota_capacity":7476679068870,"reclaim_used_percentage":0.8,"metadata_backend_mode":3,"meta_storage_backend_config":"cached,redis://default:<password>@redis.example.com:6379?db=4&cluster_name=group_test"}'
```

将 Redis 地址和 `<password>` 替换为实际配置。`cluster_name` 是必填的 URI 参数；采用 `cached` 模式时，其余常用参数会按第 2 节的 URI 参数表自动补齐。主 Storage 优先级为 **PACE → L1.5 → L2**；已配置的 L1.5/L2 还会加入 EventReport candidates。

### 纯内存 Meta 示例：只配置 L2

```bash
export KVCM_L2P_STORAGE='{"unique_name":"vineyard_s_test"}'
export KVCM_INSTANCE_GROUP='{"name":"group_test","meta_storage_backend_config":"local,local://?capacity=65536&num_shard_bits=15&sample_times=1024"}'
```

`local` 不需要 Redis 地址或 `cluster_name`；也可简写为 `"meta_storage_backend_config":"local"`，此时由 Master 自动计算容量和分片位数，`sample_times` 默认为 1024。纯内存 Meta 数据不会从旧 Redis 迁移，重启后也不会由 local 后端持久化恢复。

### 组合示例：PACE + L2

需要 PACE 存储并同时接收 L2 EventReport 时，可在平台中注入：

```json
{
  "KVCM_PACE_STORAGE": "{\"unique_name\":\"tairmempool_s_test\",\"domain\":\"empty\",\"timeout\":30,\"service_discovery_url\":\"spectrum://v-example?cache_time=30&retry_time=3&timeout=5000&port=12348\"}",
  "KVCM_L2P_STORAGE": "{\"unique_name\":\"vineyard_s_test\"}",
  "KVCM_INSTANCE_GROUP": "{\"name\":\"group_test\",\"quota_capacity\":7476679068870,\"reclaim_used_percentage\":0.8,\"metadata_backend_mode\":3,\"meta_storage_backend_config\":\"cached,redis://default:<password>@redis.example.com:6379?db=4&cluster_name=group_test\"}"
}
```

### 组合示例：L1.5 + L2

同时接收 L1.5 和 L2 EventReport、且不使用 PACE 时，可配置：

```json
{
  "KVCM_L1P5_STORAGE": "{\"unique_name\":\"subscriber_s_test\"}",
  "KVCM_L2P_STORAGE": "{\"unique_name\":\"vineyard_s_test\"}",
  "KVCM_INSTANCE_GROUP": "{\"name\":\"group_test\",\"quota_capacity\":7476679068870,\"reclaim_used_percentage\":0.8,\"metadata_backend_mode\":3,\"meta_storage_backend_config\":\"cached,redis://default:<password>@redis.example.com:6379?db=4&cluster_name=group_test\"}"
}
```

这组配置以 L1.5 为主 Storage，L1.5 和 L2 都加入 EventReport candidates。

### 完整组合示例：PACE + L1.5 + L2

同时配置全部四个环境变量时，可在平台中注入：

```json
{
  "KVCM_PACE_STORAGE": "{\"unique_name\":\"tairmempool_s_test\",\"domain\":\"empty\",\"timeout\":30,\"service_discovery_url\":\"spectrum://v-example?cache_time=30&retry_time=3&timeout=5000&port=12348\"}",
  "KVCM_L1P5_STORAGE": "{\"unique_name\":\"subscriber_s_test\"}",
  "KVCM_L2P_STORAGE": "{\"unique_name\":\"vineyard_s_test\"}",
  "KVCM_INSTANCE_GROUP": "{\"name\":\"group_test\",\"quota_capacity\":7476679068870,\"reclaim_used_percentage\":0.8,\"metadata_backend_mode\":3,\"meta_storage_backend_config\":\"cached,redis://default:<password>@redis.example.com:6379?db=4&cluster_name=group_test\"}"
}
```

这组配置以 PACE 为主 Storage；L1.5 和 L2 都加入 EventReport candidates。将 Redis 地址、`<password>` 和 PACE 服务发现地址替换为实际配置。

## 2. JSON 字段与默认值

### L1.5 / L2 Storage

| 字段 | 必填 | 默认值 |
|---|---|---:|
| `unique_name` | 是 | 无 |
| `heartbeat_timeout_ms` | 否 | 30000 |
| `cleanup_grace_ms` | 否 | 300000 |
| `liveness_check_interval_ms` | 否 | 5000 |
| `snapshot_min_interval_ms` | 否 | 30000 |

### PACE Storage

| 字段 | 必填 | 默认值或限制 |
|---|---|---|
| `unique_name` | 是 | 无 |
| `domain` | 是 | 无 |
| `timeout` | 是 | 必须是正整数 |
| `service_discovery_url` | 否 | 空字符串 |
| `media_type` | 否 | 新建时为 0，仅支持 0、2 |

更新同名 PACE Storage 时，如果没有配置 `media_type`，会保留已有值；如果显式配置了不同的值，则直接报错。需要切换介质时应使用新的 `unique_name`。PACE SSD/media type 5 不在当前范围。

### Instance Group

| 字段 | 必填 | 默认值 |
|---|---|---:|
| `name` | 是 | 无 |
| `meta_storage_backend_config` | 是 | 无 |
| `user_data` | 否 | Group 名称 |
| `quota_capacity` | 否 | 新建 PACE Group 且两个额度字段均省略时为 `-1`，其他新建场景为 1000000000 |
| `quota_config` | 否 | PACE 默认按后端容量自动计算。总额有限且省略该列表时，主存储类型使用同额固定额度 |
| `max_instance_count` | 否 | 512 |
| `empty_instance_idle_timeout_seconds` | 否 | 新建时默认 `0`，关闭静默回收。显式同步时省略则保留原值 |
| `reclaim_policy` | 否 | `POLICY_LRU` |
| `reclaim_used_percentage` | 否 | 0.8 |
| `max_key_count` | 否 | 1000000000 |
| `mutex_shard_num` | 否 | 131072 |
| `batch_key_size` | 否 | 1024 |
| `metadata_backend_mode` | 否 | 新建时不写入；更新已有 Group 时移除旧值 |

要为新组启用一天的[静默空实例回收](idle_empty_instance_gc.md#2-组配置与静默窗口)，可在 `KVCM_INSTANCE_GROUP` 的 JSON 中加入 `"empty_instance_idle_timeout_seconds": 86400`。该字段使用非负整数，单位为秒。普通启动跳过同名组。执行 `bootstrap --reconcile` 时，显式传 `0` 可关闭回收，省略该字段则保留现有超时。同步命令仍按原规则处理其他受管理字段。

配置了 `KVCM_PACE_STORAGE` 时，新建 Group 可同时省略 `quota_capacity` 和 `quota_config`。此时 Group 总字节数不限，`ST_TAIRMEMPOOL` 使用 `mode: "auto"` 和 `ratio: 0.9`，额度随关联后端总容量变化。仅配置 EventReport 时仍使用固定额度。已有 Group 在两项都省略时保留原额度，包括执行 `--reconcile` 时。

下面的 Group 使用关联 TairMempool 容量的 50%，Group 总字节数不限。

```bash
export KVCM_INSTANCE_GROUP='{"name":"group_test","meta_storage_backend_config":"local","quota_capacity":-1,"quota_config":[{"storage_type":"ST_TAIRMEMPOOL","mode":"auto","ratio":0.5}]}'
```

`quota_config` 按存储类型配置额度。支持容量查询的后端可以使用 `mode: "auto"` 和 `ratio`（大于 0 且不超过 1）。固定额度使用 `capacity`（字节）。
普通启动只创建缺失的 Group。对已有 Group 执行 `--reconcile` 时，传入的列表会替换全部分类型配置，`[]` 会清空列表。只传列表会保留现有总额。
如果只传 `quota_capacity`，`-1` 会保留各类型额度，非负值会给主存储类型设置同额的固定额度。

`meta_storage_backend_config` 支持 `redis,redis://...`、`cached,redis://...`、`cached,rocksdb:///绝对路径`、`local,local://?capacity=65536&num_shard_bits=15&sample_times=1024`，以及简写 `local`。Redis URI 必须包含 `cluster_name`。local URI 不需要 Redis 地址或参数。`local` 和 `cached` 省略容量或分片位数时，Master 会自动计算省略的项。显式填写时，`sample_times` 必须是正整数，`capacity` 支持正整数（MiB）或 `auto`，`num_shard_bits` 支持 0～19 的整数或 `auto`。`local` 和 `cached` 在省略 `capacity` 或设置 `capacity=auto` 时可用 `group_index_capacity_ratio` 指定组内所有实例共享的容量比例（默认 0.75）。进程总预算比例由 Master 启动配置 `kvcm.max_total_index_capacity_ratio` 指定（默认 0.80），详见[本地索引自动配置](../configuration.md#本地索引自动配置)。

容量、分片和索引水位写在 `meta_storage_backend_config` 的 URI 中，例如 `local,local://?group_index_capacity_ratio=0.6&enable_index_watermarks=true&index_reclaim_ratio=0.5`。Bootstrap 校验后原样传给 Master，仅为 `redis` 和 `cached` 补齐其他缺失的 URI 参数。`quota_capacity` 等 Group 字段直接配置在 `KVCM_INSTANCE_GROUP` JSON 中。

例如，`"meta_storage_backend_config":"cached,rocksdb:///var/lib/kvcm/meta?capacity=4096"` 使用本地内存索引和 [RocksDB 持久化](local_rocksdb_metadata.md)。Bootstrap 自动补齐 `persistent_type=rocksdb` 和 `cache_type=local`，不添加 Redis 连接和队列参数。RocksDB 默认异步写入，设置 `rocksdb_async=false` 可等待 WAL 写入完成。重启恢复需要复用同一数据卷，切换后端不会迁移 Redis 中的元数据。

RocksDB 后台 Flush 和 Compaction 的任务总上限 `rocksdb_max_background_jobs` 默认为 16（范围 2～64），单次 Compaction 的子任务并行度上限 `rocksdb_max_subcompactions` 默认为 4（范围 1～8）。可在 `KVCM_INSTANCE_GROUP` 中单独覆盖任一项，例如 `"meta_storage_backend_config":"cached,rocksdb:///var/lib/kvcm/meta?rocksdb_max_background_jobs=8&rocksdb_max_subcompactions=2"`。省略的参数由后端在开库时采用默认值。

| URI 参数 | 代码默认值 | 适用类型 |
|---|---:|---|
| `timeout_ms` | 1000 | Redis URI |
| `retry_count` | 3 | Redis URI |
| `capacity` | `auto` | `local`、`cached` |
| `group_index_capacity_ratio` | 0.75 | `local`、`cached` 自动组容量 |
| `enable_index_watermarks` | `false` | `local`、`cached` 组的索引回收和停写开关 |
| `index_reclaim_ratio` | 0.60 | `local`、`cached` 组回收水位 |
| `index_stop_write_ratio` | 0.90 | `local`、`cached` 组停写水位 |
| `index_resume_write_ratio` | 0.80 | `local`、`cached` 组恢复写入水位 |
| `num_shard_bits` | `auto` | `local`、`cached` |
| `sample_times` | 1024 | `local`、`cached` |
| `persistent_type` | Redis URI 为 `async_redis`，RocksDB URI 为 `rocksdb` | `cached` |
| `cache_type` | `local` | `cached` |
| `async_queue_count` | 64 | `cached` 且使用 `async_redis` |
| `async_max_batch` | 204800 | `cached` 且使用 `async_redis` |
| `async_max_size` | 204800 | `cached` 且使用 `async_redis` |
| `async_enqueue_timeout_ms` | 10 | `cached` 且使用 `async_redis` |
| `async_wait_us` | 1000000 | `cached` 且使用 `async_redis` |

通过 Bootstrap 创建 Group 时，显式传入的 URI 参数优先。直接调用 `create_instance_group` 使用 RocksDB 时需显式指定 `persistent_type=rocksdb`。已有 Group 中保存的显式值继续生效，例如 `async_queue_count=32`。旧的 `cached` 配置若依赖省略 `persistent_type` 时同步写 Redis，升级前需显式填写 `persistent_type=redis`。

## 3. 普通启动：只初始化缺失的 Group

KVCM 的 Admin 服务健康后，启动脚本优先运行发行包内 `kvcm_ops` wheel 提供的 bootstrap，避免预装的旧版工具覆盖默认配置。未附带 wheel 的镜像沿用预装工具。使用这类镜像或手工执行 `python3 -m kvcm_ops bootstrap` 时，请确认工具与 Master 版本配套。

启动脚本会从实际使用的服务配置文件、`-e` 启动参数和进程环境变量中确定 Admin HTTP 端口，并让健康检查与 bootstrap 使用同一端口。

1. **没有配置 Storage 环境变量**：不做资源初始化。
2. **同名 Group 已存在**：视为已初始化，直接跳过；不会检查或修改任何 Storage、Group。手工创建的 Group 也一样。
3. **同名 Group 不存在**：复用配置相同的同名 Storage，创建缺失的 Storage，再创建 Group。如果同名 Storage 的配置冲突，则报错，不覆盖它。

只有 Leader 写入资源。Follower 不写入，晋升为 Leader 后才执行上述检查。

**普通重启不会让新的环境变量覆盖已有 Group。** 因此，手工修改的 quota 等配置在重启后仍保留；已有部署升级后也继续使用 Registry 中的配置。启动过程不会因为 bootstrap 再自动重启 KVCM。

## 4. 需要环境变量覆盖已有配置时

修改环境变量后，在 **Leader 容器**中手工运行一次：

```bash
python3 -m kvcm_ops bootstrap --reconcile
```

如果手工执行时 Admin HTTP 端口不是默认的 `6492`，传入实际地址，例如 `python3 -m kvcm_ops bootstrap --reconcile --host http://127.0.0.1:6500`。

同步命令会比较 Registry 和环境变量，并在日志中记录创建或更新的资源：

- 环境变量指定的 Storage 或 Group 不存在时创建，配置有变化时更新，相同则跳过。Group 中不由 bootstrap 管理的字段会保留；环境变量中省略的字段按第 2 节所列规则处理。
- 改名会创建新资源，旧资源不会删除。删除部分 Storage 环境变量会移除 Group 对它们的引用，但仍保留旧 Storage。
- 删除全部 Storage 环境变量时不执行同步，不会修改已有资源。
- 在纯远端索引和本地索引之间切换时，先清理已有实例。切换存储后端不会迁移旧 Meta 数据。

**何时需要重启？** 对于 `local` 和 `cached`，仅修改组容量（`capacity`、`group_index_capacity_ratio`）、索引水位开关或三项水位，无需重启。已有实例继续使用原分片数。仅修改 Storage、quota、reclaim 或 candidates 也无需重启。

如果组内已有实例，且改动涉及后端连接、`num_shard_bits`、`max_key_count`、`mutex_shard_num` 或 `batch_key_size` 等需要重建索引的配置，同步命令会提示重启并返回退出码 `3`。

## 5. 失败时如何处理

先检查环境变量是否有效：JSON 格式和字段类型是否正确、必填字段是否齐全、Storage 的 `unique_name` 是否重复。首次初始化时，已有同名 Storage 若配置冲突会报错；显式同步时，同名 PACE Storage 的 `media_type` 不能改变。

普通启动时，bootstrap 每次失败后等待 5 秒再试，直到初始化成功、KVCM 进程退出或启动脚本收到停止信号。等待期间 KVCM 继续运行。如果 TairMempool 尚未注册有效地址，后续重试会复用配置匹配的 Storage，等缺失的 Storage 添加成功后再创建 Group，无需重启 KVCM。

配置错误也会持续触发重试，可通过容器标准输出或标准错误中的 bootstrap 日志排查。手工执行 `bootstrap`（含 `--reconcile`）时，启动脚本的重试机制不生效。

日志不会打印完整 Redis URI 或密码。

## 附录：不使用 bootstrap 时的手工命令

按第 1 节配置环境变量时，无需执行以下命令。若选择手工创建，可参考 PACE + L2 的例子：先创建两个 Storage，再创建 Group。手工创建时，KVCM 后端会使用第 2 节的 URI 默认值。

<details>
<summary>展开查看 PACE + L2 手工命令</summary>

```bash
python3 -m kvcm_ops add_storage -u tairmempool_s_test pace \
  --domain empty \
  --timeout 30 \
  --service_discovery_url 'spectrum://v-example?cache_time=30&retry_time=3&timeout=5000&port=12348'

python3 -m kvcm_ops add_storage -u vineyard_s_test event_report_l2

python3 -m kvcm_ops create_instance_group \
  -n group_test \
  -s tairmempool_s_test \
  --user_data 'group_test' \
  --max_instance_count 512 \
  --quota_capacity 7476679068870 \
  --quota_configs ST_TAIRMEMPOOL,7476679068870 \
  --reclaim_policy POLICY_LRU \
  --reclaim_used_percentage 0.8 \
  --data_storage_strategy CPS_PREFER_TAIR_MEMPOOL \
  --max_key_count 1000000000 \
  --mutex_shard_num 131072 \
  --batch_key_size 1024 \
  --meta_storage_backend_config 'cached,redis://default:<password>@redis.example.com:6379?db=4&cluster_name=group_test' \
  --extra_info '{"metadata_backend_mode":3}' \
  --event_report_storage_candidates vineyard_s_test
```

</details>
