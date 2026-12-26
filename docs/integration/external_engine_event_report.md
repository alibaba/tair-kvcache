# 外部引擎经 EventReport + Sidecar 接入 KVCM

本文描述非 vLLM / SGLang 生态的外部推理引擎(自研引擎、会话级缓存引擎等)如何接入 KVCM:引擎内部自管缓存数据面,KVCM 作为**缓存账本(控制面)**统一承载配额、逐出策略与可观测性;一个独立的 Sidecar 进程把引擎的缓存状态按 [ReportEvent 契约](../api/report_event.md) 上报为全局索引。

该模式已在生产环境中验证:ggml 系自研引擎 Strata(消费级单卡跑量化 MoE 模型,内置驻留/驻留换出/落盘三级会话缓存)+ KVCM main,详见 [社区案例 #601](https://github.com/alibaba/tair-kvcache/issues/601)。

## 适用场景

- 引擎缓存是**文件/会话粒度**(整会话状态落盘),无法像 vLLM 那样按 block 读写;
- 只需要账本能力(容量水位、逐出审计、Prometheus 指标、为多引擎共享预留地基),不需要 KVCM 代理数据面读写;
- 要求引擎对 KVCM **零依赖**:KVCM 不可用时引擎缓存功能完全不受影响。

若引擎具备 block 级 KV 读写能力且希望 KVCM 直接管理数据面,请改用 [Client SDK](../api/meta_service.md) 或 vLLM/SGLang Connector 路径,不要使用本模式。

## 架构

```text
clients → 外部引擎(OpenAI 兼容服务)
            ├─ L1 驻留 / L2 内存驻留 / L3 会话落盘(spill 目录)
            └─ kvcm-sidecar(Python,纯标准库,systemd 常驻)
                 ├─ 周期扫描 spill 目录 → registerInstance + reportEvent
                 │    EVENT_BLOCK_SNAPSHOT(权威全量)/ EVENT_BLOCK_ADD / EVENT_BLOCK_DELETE
                 │    spec.uri = event_report://<host>/ssd/<key>?size=N&path=…
                 └─ :9402/metrics(Prometheus:文件数/字节/事件数/KVCM 可达性)
KVCM master:strata_group(+ ST_EVENT_REPORT_L2 仓库;EventReport 不参与配额水位,容量由引擎侧管理)
```

分工:**引擎是数据面与逐出执行者**(自身 LRU + 落盘成本模型),**KVCM 是控制面**(配额账本、全局索引、指标与审计),Sidecar 是二者的桥。KVCM 重启后,Sidecar 重新 registerInstance 并重发全量快照,账本自动重建。

## 部署步骤

### 1. 启动 KVCM master(单机,免 Redis)

用环境变量自动初始化(详见 [KVCM 环境变量自动初始化](../design/kvcm_env_startup_bootstrap.md)),`meta_storage_backend_config` 取 `local` 即纯内存模式:

```bash
export KVCM_L2P_STORAGE='{"unique_name":"engine_spill_report"}'
export KVCM_INSTANCE_GROUP='{"name":"engine_group","quota_capacity":17179869184,"reclaim_used_percentage":0.8,"meta_storage_backend_config":"local"}'
bin/start_server.sh   # 启动脚本在 Admin 健康后自动执行 kvcm_ops bootstrap
```

### 2. 配置并启动 Sidecar

Sidecar 位于 [tools/integration/kvcm_event_sidecar.py](../../tools/integration/kvcm_event_sidecar.py),仅依赖 Python3 标准库:

```bash
export KVCM_META_HTTP=http://127.0.0.1:6382
export KVCM_ADMIN_HTTP=http://127.0.0.1:6492
export KVCM_GROUP=engine_group
export KVCM_INSTANCE=my-engine-qwen35b          # 稳定实例名(勿含 pid)
export KVCM_HOST_IP_PORT=127.0.0.1:8000
export KVCM_SPILL_ROOTS=/data/engine/spill      # 冒号分隔多个目录
python3 tools/integration/kvcm_event_sidecar.py
```

启动即注册实例并发送首份全量快照;此后每个扫描周期(默认 2s)对比清单变化,变化即重发权威快照。KVCM 不可达时按指数退避重试,引擎不受影响。

### 3. 验证

```bash
# Admin 侧:实例已注册、组内可见
curl -s -X POST http://127.0.0.1:6492/api/listInstanceInfo \
  -H 'Content-Type: application/json' \
  -d '{"trace_id":"t1","instance_group_name":"engine_group"}'

# Sidecar 指标
curl -s http://127.0.0.1:9402/metrics
```

## 与引擎落盘生命周期的配合

- 引擎的会话文件可能是**瞬态**的(restore 后即删、同聊天新 turn 落盘即 supersede 旧文件),轮询间隔建议 ≤2s;若引擎可输出结构化 spill/restore 事件,直接转成 `EVENT_BLOCK_ADD/DELETE` 增量更精确。
- 快照是权威语义:Sidecar 每次以当前目录清单为准重发快照即可,无需与引擎逐文件对账;误报的 location 按"读失败即 miss"处理,无正确性风险。
- `block_key` 由文件路径哈希生成(v1 不解析会话文件内 token);若引擎能输出 token 序列,建议改用与 vLLM Connector 一致的逐 token 链式哈希(见 `py_connector/vllm/location_query_manager.py::manager_block_keys`),以便未来跨引擎命中。

## 已知边界

- 引擎落盘层的跨重启回读策略由引擎自身决定(部分引擎对"同文档分叉 prompt"不自动回读),KVCM 账本如实反映目录清单,不改变引擎行为;
- 容量口径:**EventReport 类存储不参与 KVCM 的配额水位判断**(`StorageUsageData::GetStorageUsage` 排除该类型,reclaimer 亦跳过其 storage-type 水位线)——KVCM 侧配置的 `quota_config` 对本模式不产生强制作用。缓存的容量与逐出由引擎自身的 LRU/落盘成本模型负责,账本只承担索引与观测;若需要强制容量上限,应在引擎侧设置(如 spill 预算旗标)。
