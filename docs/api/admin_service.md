# KVCacheManager AdminService API curl Examples

## Basic Usage
1. Add Account
2. Add Storage
3. Create Instance Group
   1. add storage name into storage_candidates
4. Register Instance (Optional)
   1. can be done by meta service
   2. use instance group created above

Storage is globally shared. 
When creating an InstanceGroup, you can set which Storage is visible to the current InstanceGroup. 
Instances belong to a specific InstanceGroup.

## Add Storage
```bash
curl -g -vvv -X POST http://localhost:6492/api/addStorage \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_201",
    "storage": {
        "global_unique_name": "test_file_storage",
        "nfs": {
            "root_path": "/tmp/my_tmp_dir",
            "key_count_per_file": 8
        },
        "check_storage_available_when_open": true
    }
}'

curl -g -vvv -X POST http://127.0.0.1:6492/api/addStorage \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_3fs_01",
    "storage": {
        "global_unique_name": "3fs_01",
        "threefs": {
            "cluster_name": "",
            "mountpoint": "/data/",
            "root_dir": "kvcache/",
            "key_count_per_file": 8,
            "touch_file_when_create": false
        },
        "check_storage_available_when_open": false
    }
}'
```

TairMempool Storage（`ST_TAIRMEMPOOL` / `ST_TAIRMEMPOOL_SSD`）可以在 `tair_mem_pool`
对象中设置 `"skip_confirmed_missing_backend_delete": true`。默认 `false`，即 GC 对已判定
不存在的 URI 仍发送 Backend Delete；设为 `true` 才跳过这些 URI 的后端删除。

TairMempool 的 `tair_mem_pool.allocate_concurrency` 控制后端批量分配的并行度，默认 `0`，
省略或 `0` 自动使用可用 CPU 数的两倍；显式正数范围为 `1..64`，自动值不受此上限限制。
后端合并同尺寸请求后并发调用原有 `Create`；配置保留 `0`，不写入当前机器计算出的值。
线程池与 HTTP 超时说明见[配置指南](../configuration.md#tairmempool)。

## Enable Storage
```bash
curl -g -vvv -X POST http://localhost:6492/api/enableStorage \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_202",
    "storage_unique_name": "test_file_storage"
}'
```

## Disable Storage
```bash
curl -g -vvv -X POST http://localhost:6492/api/disableStorage \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_203",
    "storage_unique_name": "test_file_storage"
}'
```

## Remove Storage
```bash
curl -g -vvv -X POST http://localhost:6492/api/removeStorage \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_204",
    "storage_unique_name": "test_file_storage"
}'
```

## Update Storage
```bash
curl -g -vvv -X POST http://localhost:6492/api/updateStorage \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_205",
    "storage": {
        "global_unique_name": "test_file_storage",
        "nfs": {
            "root_dir": "data",
            "key_count_per_file": 8
        }
    },
    "check_storage_available_when_open": true,
    "force_update": false
}'
```

## List Storage
```bash
curl -g -vvv -X POST http://localhost:6492/api/listStorage \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_206"
}'
```

## Create Instance Group

`reclaim_strategy.instance_reclaim_budget_policy` 可选 `GROUP_LRU`（默认，跨 Instance 按访问时间逐出）、`USAGE_PROPORTIONAL`（用量比例预算加跨轮轮转）和 `FIXED_PER_INSTANCE`（旧固定预算）。已有显式配置不会被新默认值覆盖。Group LRU 仅支持 `POLICY_LRU` 或 `POLICY_UNSPECIFIED`；升级、旧客户端零值和回滚约束见[配置指南](../configuration.md)。以下示例显式选择容量比例模式。

```bash
curl -g -vvv -X POST http://localhost:6492/api/createInstanceGroup \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_207",
    "instance_group": {
        "name": "test_group",
        "storage_candidates": ["test_file_storage"],
        "global_quota_group_name": "default_quota",
        "max_instance_count": 100,
        "quota": {
            "capacity": 107374182400,
            "quota_config": [
                {
                    "storage_type": "ST_NFS",
                    "capacity": 107374182400
                }
            ]
        },
        "cache_config": {
            "reclaim_strategy": {
                "storage_unique_name": "test_file_storage",
                "reclaim_policy": "POLICY_LRU",
                "trigger_strategy": {
                    "used_size": 1073741824,
                    "used_percentage": 0.8
                },
                "trigger_period_seconds": 60,
                "reclaim_step_size": 1073741824,
                "reclaim_step_percentage": 10,
                "instance_reclaim_budget_policy": "USAGE_PROPORTIONAL"
            },
            "data_storage_strategy": "CPS_PREFER_3FS",
            "meta_indexer_config": {
                "max_key_count": 10000000,
                "mutex_shard_num": 1024,
                "meta_storage_backend_config": {
                    "storage_type": "local",
                    "local_path": "/tmp/meta"
                }
            }
        },
        "user_data": "test user data",
        "version": 1
    }
}'

curl -g -vvv -X POST http://localhost:6492/api/createInstanceGroup \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "abc",
    "instance_group": {
        "name": "hf3fs_group",
        "storage_candidates": ["3fs_01"],
        "global_quota_group_name": "default_quota",
        "max_instance_count": 100,
        "quota": {
            "capacity": 107374182400,
            "quota_config": [
                {
                    "storage_type": "ST_3FS",
                    "capacity": 107374182400
                }
            ]
        },
        "cache_config": {
            "reclaim_strategy": {
                "storage_unique_name": "3fs_01",
                "reclaim_policy": "POLICY_LRU",
                "trigger_strategy": {
                    "used_size": 107374182400,
                    "used_percentage": 0.8
                },
                "trigger_period_seconds": 60,
                "reclaim_step_size": 1073741824,
                "reclaim_step_percentage": 10,
                "delay_before_delete_ms": 1000,
                "instance_reclaim_budget_policy": "USAGE_PROPORTIONAL"
            },
            "data_storage_strategy": "CPS_PREFER_3FS",
            "meta_indexer_config": {
                "max_key_count": 10000,
                "mutex_shard_num": 1024,
                "meta_storage_backend_config": {
                    "storage_type": "local",
                    "storage_uri": ""
                }
            }
        },
        "user_data": "test user data",
        "version": 1
    }
}'
```

## Update Instance Group

`GROUP_LRU` 支持在 `instance_group.cache_config.reclaim_strategy` 下设置 `"group_lru_location_read_batch_size": 1024`。这是该组按全局冷序划分的初筛窗口大小，单位为 key，范围为 1 到 65536。提交完整配置时，省略或设为 `0` 恢复默认值 256。更新从下一轮回收生效。使用 [kvcm_ops](../configuration.md) 更新时，省略 `--group_lru_location_read_batch_size` 保留现值。

可在 `instance_group` 顶层设置布尔字段 `adaptive_reclaim_enabled`。设为 `true`（省略时默认开启）开启自适应回收，`false` 恢复原有删除上限。更新前先获取完整组配置，保留其余字段，`current_version` 填原版本，`version` 加一。已接纳的批次和执行中的 Trim 沿用原模式。[生效范围](../design/free_busy_backpressure.md#按实例组在线切换)

使用 `kvcm_ops` 更新时，`--adaptive_reclaim_enabled` 支持 `true` 和 `false`。省略该参数会保留当前设置。

开启自适应回收的组可以在线调整对存储后端上报基准回收负载能力（Location 数与字节数）的缩放倍率（有限正数），以及收到明确 busy 反馈时的乘性衰减系数。

| `instance_group` 顶层字段 | 默认值 | `kvcm_ops` 参数 |
|---|---:|---|
| `adaptive_reclaim_locations_scale` | `1.0` | `--adaptive_reclaim_locations_scale` |
| `adaptive_reclaim_bytes_scale` | `1.0` | `--adaptive_reclaim_bytes_scale` |
| `adaptive_reclaim_decay_factor` | `0.95` | `--adaptive_reclaim_decay_factor` |

缩放倍率独立生效，支持小于 `1.0` 压低并发或大于 `1.0` 放大并发（最终仍受进程级在途硬上限 `pending_location_limit_per_group_type` / `pending_bytes_limit_per_group_type` 约束）。`adaptive_reclaim_decay_factor` 显式取值范围为 `[0.5, 1.0]`：每次收到明确 busy 时将当前有效窗口乘以该系数（最低衰减至初始基准窗口的 `50%` 后不再继续降低），观察期成功后按其倒数对称恢复；设为 `1.0` 时遇到 busy 保持原窗口不降速。提交完整组配置时，省略字段或设为 `0` 恢复默认值。用 CLI 更新时，省略参数保留现值，传 `0` 恢复默认。

```bash
curl -g -vvv -X POST http://localhost:6492/api/updateInstanceGroup \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_208",
    "instance_group": {
        "name": "test_group",
        "storage_candidates": ["test_file_storage"],
        "global_quota_group_name": "default_quota",
        "max_instance_count": 100,
        "quota": {
            "capacity": 107374182400,
            "quota_config": [
                {
                    "storage_type": "ST_NFS",
                    "capacity": 107374182400
                }
            ]
        },
        "cache_config": {
            "reclaim_strategy": {
                "storage_unique_name": "test_file_storage",
                "reclaim_policy": "POLICY_LRU",
                "trigger_strategy": {
                    "used_size": 1073741824,
                    "used_percentage": 0.8
                },
                "trigger_period_seconds": 60,
                "reclaim_step_size": 1073741824,
                "reclaim_step_percentage": 10,
                "delay_before_delete_ms": 1000,
                "instance_reclaim_budget_policy": "USAGE_PROPORTIONAL"
            },
            "data_storage_strategy": "CPS_PREFER_3FS",
            "meta_indexer_config": {
                "max_key_count": 10000000,
                "mutex_shard_num": 1024,
                "meta_storage_backend_config": {
                    "storage_type": "redis",
                    "storage_uri": "redis://xxxx:xxxx@r-xxxx.redis.zhangbei.rds.aliyuncs.com:6379"
                }
            }
        },
        "user_data": "test user data",
        "version": 2
    },
    "current_version": 1
}'
```

## Remove Instance Group
```bash
curl -g -vvv -X POST http://localhost:6492/api/removeInstanceGroup \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_209",
    "name": "test_group"
}'
```

## Get Instance Group
```bash
curl -g -vvv -X POST http://localhost:6492/api/getInstanceGroup \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_210",
    "name": "test_group"
}'
```

对于使用本地 LRU 的实例组，成功响应在 `instance_group` 同级增加只读的 `cache_sizing`，保留原始 `storage_uri`。例如，`capacity=auto&num_shard_bits=auto` 使用默认比例时返回以下字段（节选）。

```json
{
    "cache_sizing": {
        "capacity_auto": true,
        "num_shard_bits_auto": true,
        "capacity_ratio": 0.75,
        "max_total_capacity_ratio": 0.8
    }
}
```

`python -m kvcm_ops get_instance_group -H <admin_url> -n <group>` 展示当前[组配置策略](../configuration.md#本地索引自动配置)。容量和分片位数独立设置。自动项显示 `auto`，查询时不读取容器限额。固定项在 API 中返回 `capacity_mib` 或 `num_shard_bits`，分片位数为 0 表示一片。固定容量时 API 省略 `capacity_ratio`，命令显示 `null`。`max_total_capacity_ratio` 始终取 Master 当前的全局配置。

## List Instance Group
```bash
curl -g -vvv -X POST http://localhost:6492/api/listInstanceGroup \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_211"
}'
```

## Get Cache Meta
```bash
curl -g -vvv -X POST http://localhost:6492/api/getCacheMeta \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_212",
    "instance_id": "instance1",
    "block_keys": [123],
    "token_ids": [456],
    "block_mask": {
        "offset": 0
    },
    "detail_level": 1,
    "include_checksums": true
}'
```

`include_checksums` 默认为 `false`。显式开启后，返回的每个 `location_specs[]` 可携带该 spec 独立的
`checksum`；非空表示返回了校验值。checksum 为不透明字符串，空字符串或字段省略表示未返回校验值。

## Remove Cache
```bash
curl -g -vvv -X POST http://localhost:6492/api/removeCache \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_212",
    "instance_id": "instance1",
    "block_keys": [123],
    "token_ids": [456],
    "block_mask": {
        "offset": 0
    }
}'
```

## Register Instance

`disable_write_session` is an optional boolean. Omitted on a new instance, it defaults to false.
Set it to true for single-spec EventReport metadata with local storage or cached Redis/async Redis.
Both modes require `memory_primary=false`. Ordinary write sessions and migration are unsupported.
RemoveCache/TrimCache delete metadata only.
The setting is persisted per instance: omission on re-registration preserves it, and an explicit different
value is rejected. InstanceGroup configuration is unchanged.

```bash
curl -g -vvv -X POST http://localhost:6492/api/registerInstance \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_213",
    "instance_group": "test_group",
    "instance_id": "instance1",
    "model_deployment": {
        "model_name": "test_model",
        "dtype": "FP8",
        "use_mla": false,
        "tp_size": 1,
        "dp_size": 1,
        "pp_size": 1,
        "extra": "extra_info",
        "user_data": "user_data"
    },
    "block_size": 128,
    "default_query_type": "QT_PREFIX_MATCH",
    "location_spec_infos": [
        {"name": "tp0", "size": 1024}
    ]
}'
```
`default_query_type` is optional. When `GetHostCacheState` does not set request-level `query_type`, the service uses this registered value.

## Remove Instance
```bash
curl -g -vvv -X POST http://localhost:6492/api/removeInstance \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_214",
    "instance_group": "test_group",
    "instance_id": "taobao_keman_test_instance_id",
"
}'
```

## Get Instance Info
```bash
curl -g -vvv -X POST http://localhost:6492/api/getInstanceInfo \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_215",
    "instance_id": "instance1"
}'
```

当实例的本地 LRU 已创建时，成功响应在 `instance_info` 同级返回 `cache_sizing`。以下为容器限额 1000 MiB、自动比例 0.75 的示例（节选）。

```json
{
    "cache_sizing": {
        "capacity_auto": true,
        "num_shard_bits_auto": true,
        "capacity_mib": "750",
        "num_shard_bits": 8,
        "capacity_ratio": 0.75,
        "max_total_capacity_ratio": 0.8
    }
}
```

`capacity_mib` 表示 LRU 容量上限，与实际内存使用量不同。它在 Protobuf 中为 uint64，HTTP JSON 使用十进制字符串。`python -m kvcm_ops get_instance -H <admin_url> -i <id>` 将上述容量和分片位数显示为 `auto(actual:750 MiB)` 和 `auto(actual:8)`。

修改组配置后，已有索引继续报告初始化时的模式、分片位数和比例，直至重建。尚未绑定 LRU、仅有预留额度或不使用本地索引的实例省略 `cache_sizing`。两个查询都不修改配置。

## List Instance Info
```bash
curl -g -vvv -X POST http://localhost:6492/api/listInstanceInfo \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_216",
    "instance_group_name": "test_group"
}'
```

## Add Account
```bash
curl -g -vvv -X POST http://localhost:6492/api/addAccount \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_217",
    "user_name": "test_user",
    "password": "test_password",
    "role": "ROLE_ADMIN"
}'
```

## Delete Account
```bash
curl -g -vvv -X POST http://localhost:6492/api/deleteAccount \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_218",
    "user_name": "test_user"
}'
```

## List Account
```bash
curl -g -vvv -X POST http://localhost:6492/api/listAccount \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_219"
}'
```

## Get Metrics
```bash
curl -g -vvv -X POST http://localhost:6492/api/getMetrics \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_220"
}'
```

## Check Health
Check service health status, including whether it's the Leader node and elector status.

```bash
curl -g -vvv -X POST http://localhost:6492/api/checkHealth \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_223"
}'
```

## Get Manager Cluster Info
Get Manager cluster information, including Leader node info, lease expiration time, etc.

```bash
curl -g -vvv -X POST http://localhost:6492/api/getManagerClusterInfo \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_224"
}'
```

## Leader Demote
Actively demote the current Leader node to trigger a new Leader election.

```bash
curl -g -vvv -X POST http://localhost:6492/api/leaderDemote \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_225"
}'
```

## Get Leader Elector Config
Get Leader elector configuration information.

```bash
curl -g -vvv -X POST http://localhost:6492/api/getLeaderElectorConfig \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_226"
}'
```

## Update Leader Elector Config
Update Leader elector configuration, such as campaign delay time.

```bash
curl -g -vvv -X POST http://localhost:6492/api/updateLeaderElectorConfig \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "trace_id_227",
    "campaign_delay_time_ms": 100000
}'
```
