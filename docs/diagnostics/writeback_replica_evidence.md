# 补写跳过的副本计数取证

该诊断仅观察现有计数，不改变副本资格、遍历顺序、存在性检查次数或淘汰行为。

## 开启范围

默认关闭。仅在诊断 KVCM 进程设置：

- `KVCM_WRITEBACK_DIAGNOSTIC_INSTANCE`：精确 instance ID，必填。
- `KVCM_WRITEBACK_DIAGNOSTIC_KEYS`：可选，逗号分隔的有符号十进制 block key，不含空格。为空时对目标实例所有 key 采样。
- `KVCM_WRITEBACK_DIAGNOSTIC_KEYS_PER_SECOND`：每进程每秒采样 key 次数，默认 1，上限 10。未跳过的判定也占预算，防止额外扫描。

这些环境变量首次读取后缓存，改动需要按部署流程重启进程。不要全量开启 DEBUG 或打印请求 token/prompt。

## 记录字段

`WritebackReplicaCandidate` 是每条候选位置的独立 JSON 日志：

- trace/request/instance、64 位字符串 block key、spec group；
- 遍历 sequence、完整 location ID/type/status/spec URI；
- `existence_checked`、`existence_passed`（未执行为 null）；
- `check_kind`：V6D 是 `node_and_snapshot_visibility`，不是远程对象 GET；其他存储走现有存在性回调，其空 URI/后端缺失的原有放行分支也不等于数据验证；
- `counted`、`count_after` 与未计入的 `reason`；
- `source_client_ip`、`reporter_host`、`source_identity_basis=transport_client_ip_and_v6d_mem_medium`；
- `is_evicting_source`：仅对 `v6d-evict-batch-` 开头的请求，按 EventReport L2 的 mem 位置登记地址与本次客户端 IP 比对。在 V6D 与引擎同推理容器且直连 KVCM 的场景中用于识别本次淘汰源；不具备来源身份的请求为 null。经 NAT/代理时不得将其作为显式来源声明。

`WritebackReplicaOutcome` 记录同一 request/key 的位置总数、阈值及最终 skip（包含 tiered target 的覆写结果）。按 sequence 回放 `counted=true` 的条目，才是本次实际计入的副本，不能从返回位置或日志先后猜测。Outcome 的 candidates 应与收到的候选行数一致，否则该样本不完整。

日志未重新执行检查，也没有向 V6D 增加 GET。物理可读性仍需关联同一对象的 P2P 成功/失败、写入和删除；`existence_passed=true` 不能解释成实际拉取成功。若需要证明判定当刻可读，须另设计有界读取探针。

## 取证流程

1. 核实运行镜像 commit，确认候选和 Outcome 日志已进入 kvcm-root。
2. 从 `final_skip[1]` 选择 key，收齐该 request/key 的全部候选，保存实际 counted 条目、状态、检查结果及来源比对。
3. 关联 StartWrite mask 与 batch index、FinishWrite、BLOCK_DELETE、V6D 淘汰日志，避免把 commit_succeeded 当实际写入数。
4. 关联之后对同 key/spec 的位置查询和完整对象 P2P 日志，并核对 Prefill 最终 token 统计。
5. 若计入位置存在但加载失败，区分检查未执行、节点可见性通过、存储 URI 存在检查通过；分别核查登记代次/快照、物理对象生命周期和并发淘汰。
6. 日志只能证明新采集的判定，不能补回此前没有记录的历史计数成员。
