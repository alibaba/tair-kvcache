# integration 工具

面向[外部引擎经 EventReport + Sidecar 接入 KVCM](../../docs/integration/external_engine_event_report.md) 模式的配套工具。

## kvcm_event_sidecar.py

扫描引擎会话缓存落盘目录,以 EventReport 订阅者身份向 KVCM 上报缓存状态(权威全量快照 + 增量),并暴露 Prometheus 指标。仅依赖 Python3 标准库。

```bash
KVCM_SPILL_ROOTS=/data/engine/spill \
KVCM_GROUP=engine_group \
KVCM_INSTANCE=my-engine \
python3 kvcm_event_sidecar.py
```

全部配置项见脚本头部注释;KVCM 不可达时指数退避重试,不影响引擎。

## openai_ttft_demo.py

对任意 OpenAI 兼容端点做"冷/热 TTFT 对比"演示:同一长文档换问题,展示前缀缓存命中后的首字加速(剧本 A1→B1→A2→B2,A2 为会话被挤出后切回的"缓存复活"时刻)。

```bash
python3 openai_ttft_demo.py --base-url http://127.0.0.1:8000 \
    --model qwen4-35b-a3b --api-key xxx --tokens 40000
```

## 实测参考

单机 RTX 3090 / 量化 MoE 模型 / 5.7 万 token 文档:会话切换冷 8.22s → 热 1.41s(5.8×);KVCM + sidecar 开销可忽略(每 2s 一次目录扫描与一次快照上报)。完整数据见 [社区案例 #601](https://github.com/alibaba/tair-kvcache/issues/601)。
