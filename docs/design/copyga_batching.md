# PACE 置换复制合批

## 基线

本分支 `fengfei/copyga-v10-sync-20261224` 直接基于 `release/kvcm_v10@d8b6a334`。
该基线的代码树与原测试分支 `f9c5db42` 完全一致。保留 v10 已有回移修复，依次移植
`d0f9d13b`（只复制 draining spec 并原子裁剪源）、`4772a953`（同步 Copy 合批）、
`5f4ae49b`（并行准备与原子准入），再加入本地完成扫描和容量通知改进。
配套内源 SDK 至少需要 `a1087a98`（包含 `4d69362c` 的拆批/逐项回包适配与 Expect 修复），
核心分支不携带本机 SDK 链接。

完成上述功能移植后，本分支保留只复制 draining 分片并原子裁剪源 location 的修复；后续性能改动不改变筛选或去重。ReplicationTrigger 明确使用 SYNC，因此本次实现同步迁移合批，异步操作的查询、取消和任务所属 Meta 路由维持原协议。

## 流程

MigrationManager::BatchSubmit 完成原有分配、AddLocation、预留绑定和逐项激活后，将同步复制列表交给 SchedulePlanExecutor::SubmitCopyBatch。在进入共享执行线程之前，按 instance、执行存储、延迟兼容性聚合现成任务；不按 Provider 节点对等满，也不跨 instance。

每批仍对每个 location 返回独立 future，保留原顺序。一次 DataStorageManager::Copy 展开多 location 的 URI 向量，结果按预先记录的偏移与长度还原。每个 location 所需 URI 全成功后才交给原有迁移完成流程发布。单项走原 Submit 快速路径；残余小批立即发出。

没有新增等待凑批的线程、周期性唤醒或跨 Dispatch 队列。单次准备列表已经提供合批机会，首版等待时间为0。只有实测 ready GA 的到达分布后，才考虑引入跨轮、最多约2ms的聚合等待，不能让16个迁移worker都阻塞等待32项。

内源 TairMempoolBackend 对每次实际 Meta RPC 再按 GA 数与字节数拆批，覆盖单个 location 超大、或其他调用者直接调用 Copy 的情况。单GA大于字节上限时单独发送，不拆物理GA。Meta 自行按源/目标 Provider 对分组。

## 配置与预算

- KVCM_MIGRATION_COPY_BATCH_MAX_GAS：默认32，限制在1～32。
- KVCM_MIGRATION_COPY_BATCH_MAX_BYTES：默认8388608（8 MiB），最小1字节；单个GA允许单独超出此值。

保留既有 location 并发准入、Prepare 预留、migration worker budget 和异步在途字节预算。本次新增的是单批限制，不能将其视为新的全局GA/字节速率准入。合批消耗一个worker，不提高worker总量；逻辑copy并发仍由原copy_max_concurrency控制。若每个location仅含1GA且逻辑并发仅16，不能保证能形成32GA满批；验证时可独立调整逻辑并发，不应为此占满共享执行线程。

## 结果与失败边界

PACE 回包有原始index时按index映射，兼容旧版无index的有序结果。重复、越界index或错误基数不发布成功；传输失败或顶层failed如果仍有完整逐项结果，保留其中明确成功项。有显式terminal/drained/safe_to_reuse_dst字段时必须满足这些字段，不能仅凭success字符串覆盖矛盾的安全状态。

任务中任何URI失败仅影响其所属location。缺失、异常和无法确认的结果传递为unconfirmed，不作为成功或停止写入的证据；完成监控对同步与异步统一检查安全标志。清理沿用基线普通Delete和Provider allocation-lifetime保护，不新增强制释放或整批重试。

取消、停止只影响对应promise，队列尚未执行时完成所有future；已经执行的批次不因其中一个location取消而中断其他location。

## 验证

新增核心回归：65个任务按32/32/1合并拆分，字节限制，instance隔离，部分失败不污染成功项，短回包、停止和future完成。
内源新增：66GA分32/32/2、字节限制、HTTP失败中逐项成功保留、乱序index、重复index、矛盾的drain证明。

本次功能回归不等于KVCM端到端吞吐达标。后续在测试环境记录每批GA/字节/Provider对数、RPC并发、逻辑活跃任务和完成GA/s，再测实际分布及10分钟峰值。前面的2.1～2.4万GA/s是单Provider对的接口满批短测，不能直接套到KVCM实际调度吞吐。

回归结果：debug + ASAN（detect_odr_violation=0），外源 manager 包16个测试目标全部通过；配套内源核心及PACE后端169个测试目标中168个通过、1个跳过，零失败。以上包含既有用例与新增合批边界用例，不代表端到端吞吐验证。

## 同步路径后续改进（2026-12-24）

- 准备线程可配置范围为1～16，默认仍为1；location并发范围为1～256，默认仍为16。
- 并发额度满时等待真实任务释放通知，仍由BatchSubmit原子检查和预约；等待最多1ms，不改变Stop屏障。
- 冲突重试退避100ms降为1ms，避免整个准备线程长时间空等。
- 完成监控逐个非阻塞扫描future，整轮没有完成进展才等待200us。
- 本分支继续同步申请目标GA，不包含异步分配原型、parallel_create实验或本机性能诊断代码。

历史最高短测配置为准备线程6、location并发64、prepare batch4、迁移执行预算16。
最高38,476.8GA/s是旧测试树30秒记录，不能据此宣称本新分支已完成相同吞吐或600秒验收。
