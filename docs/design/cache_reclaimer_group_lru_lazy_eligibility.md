# Group LRU 按需资格检查（Lazy Eligibility Check）

设计草案，已按评审意见更新。基线 `main@f168ebd0`，2026-12-14。仅涉及 [Group LRU](cache_reclaimer_group_lru.md) 的候选选择。

## 1. 核心改动

**把采样去重后的 key 按 Group 全局 LRU 排序，从最冷端分批检查 Location，选够就停。**

| 阶段 | 当前实现 | 本次改动 |
|---|---|---|
| 采样与去重 | 按 Instance 分配预算，采样并合并访问时间 | 不变 |
| 排序与预算 | 初筛全池，按合格数算目标，排序截取 | 先排序，按实际去重采样数算目标 |
| 资格初筛 | 检查全部唯一采样 key | 从最冷端按批检查，选满即停 |
| 初筛超时 | 下轮优先检查等待项 | 保留轮转，若有其他完整非空样本，下轮跳过超时 Instance 一次 |
| 提交 | 按顺序拆批，重读 Location，复核状态和额度 | 不变 |

单 Instance 实际采到 4,000 个不同 key，目标 1,000 个且全部合格时，预计初筛从 **16 批、4,000 个 key 降至 4 批、1,024 个 key**。提交前仍重读选中的 1,000 个 key。这里的批次指 Reclaimer 调用维护读取接口的次数。

## 2. PR 边界

- 生产代码集中在 [cache_reclaimer_group_lru.cc](../../src/master/manager/cache_reclaimer_group_lru.cc) 的候选收集、排序和初筛。[cache_reclaimer.h](../../src/master/manager/cache_reclaimer.h) 只调整相关私有声明，并在每个 Group 的轮转状态中增加一个可选的 Instance ID。提交循环保持原样。
- 直接复用 [FilterLocIDImpl](../../src/master/manager/cache_reclaimer.cc)、采样 worker、轮转队列和现有指标。不修改公共过滤函数、MetaIndexer、存储后端、异步删除执行器或其他逐出策略。
- 不新增配置、公共接口、指标、日志字段或性能探针。读取量通过单测桩和隔离实验验证。实现时只同步 [Group LRU 主设计](cache_reclaimer_group_lru.md) 和 [配置说明](../configuration.md) 中受影响的行为描述。

## 3. 删除目标

**把 `GroupLruBatchSize` 的输入从合格数换成实际去重采样数 `U`。** 正常路径只算一次，合格率低也不再缩减目标。若初筛读取失败，沿用局部失败规则，扣除失败 Instance 的样本后重算目标。

沿用 `BuildGroupLruPlan` 和 `GroupLruBatchSize`。设 `N` 为有效 Instance 数，`S_cfg` 为配置采样量，`B_cfg` 为 `del_batch_size`，`R` 为最小采样比。先由现有计划完成零值、乘法溢出、Group 总量及单 Instance 上限检查。

```text
S        = max(S_cfg, B_cfg × R)
B_theory = B_cfg × N
U        = 本轮参与选择的各 Instance 完整采样、去重后的 key 数之和
T        = GroupLruBatchSize(plan, U)
         = 0                                            当 U = 0
         = min(B_theory, max(1, floor(U × B_cfg / S)))  当 U > 0
```

用合池后的数组长度作为初始 `U`。采样失败或按第 5.4 节临时跳过的 Instance 不入池，其份额不转给其他 Instance。`out_successful_sampling_size` 是成功 Instance 的计划份额，不能直接用。保留原有宽整数乘法和非空小样本至少一个名额的规则。

单 Instance，`S=4,000`，`B_cfg=1,000`，下表假定水位和额度充足，状态不变。全池合格数仅用于解释和离线对照，线上无需提前知道。

| 实际唯一采样 U | 全池合格数 | 旧上限 | 新目标 T | 新方案最多选中 |
|---:|---:|---:|---:|---:|
| 4,000 | 4,000 | 1,000 | 1,000 | 1,000 |
| 4,000 | 2,000 | 500 | 1,000 | 1,000 |
| 4,000 | 1,000 | 250 | 1,000 | 1,000 |
| 4,000 | 400 | 100 | 1,000 | 400 |
| 3,200 | 3,200 | 800 | 800 | 800 |
| 3 | 1 | 1 | 1 | 1 |
| 0 | 0 | 0 | 0 | 0 |

**低合格率的取舍**　全池合格数不超过 `T` 时，合格 key 可能全部入选，包括较热的 key。合格数小于 `T` 时需要扫完全池，等于 `T` 时仍可能提前选满。保留上述预算规则，按第 8.2 节验证热点保留情况。实际删除仍受提交复核和额度约束。

例如两个 Instance 的 `S_cfg=6,000`、`B_cfg=1,000`、`R=4`，实际唯一采样共 9,000 个，则 `S=6,000`，`T=1,500`，理论上限为 2,000。排序后这 1,500 个名额可以全部落到同一个 Instance。

## 4. 按冷序选择

### 4.1 先合并采样结果，再排序

`CollectGroupLruCandidates` 只合入全部采样分片成功的 Instance，复用 `GroupLruCandidate`。沿用以下规则。

- 按 `(instance_id, block_key)` 去重，重复时取最新访问时间。不同 Instance 的同名 key 独立。
- 单个 key 的访问时间缺失、非法或非正时按 0 处理。整个分片读取失败时丢弃该 Instance 的部分结果。
- 沿用 `(lru_time_us, instance_id, block_key)` 升序比较器。把这次排序移到初筛前，初筛后无需再排。

### 4.2 每次处理最多 256 个全局位置

1. 从有序候选中取接下来最多 256 个位置。只为这一段按 Instance 归组，记录每个 key 的原位置。
2. 遇到待判定的位置时，读取该 Instance 在本段内的 key。复用 `FilterLocIDImpl(eligibility_only=true, maintenance_read=true)`，按原位置记录是否合格，释放本批 Location。
3. 按全局顺序选取合格 key。达到目标立即停止，包括当前段内尚未发起的其他 Instance 读取。仍有缺口才处理下一段。

例如冷序为 `A/1 → B/1 → A/2 → C/1`，目标为 2。即使第一次读 A 得知两个 key 都合格，也要先判断 B/1。若 B/1 合格，最终选中 A/1、B/1，C 无需读取。

**已知取舍**　多 Instance 高度交错时，小批次可能增多。例如 8 个 Instance 各提供 4,000 个 key，严格交替且全部合格，目标 8,000 个。按上述规则推算，初筛读 8,192 个 key，调用 `32 × 8 = 256` 次。原路径读 32,000 个 key，调用 `8 × 16 = 128` 次。隔离验证需同时比较读取量和调用次数。跨段合并留待有实测需求时单独评估。

## 5. 超时、轮转与初筛失败

### 5.1 收集超时与暂停、停止

采样、排序和初筛共用 `future_timeout_ms` 确定的截止时间（默认 60 秒）。不提前截断采样。已进入 I/O 的采样任务在实际退出前仍占用在途名额。

- 每批初筛前后检查截止时间。**到期后不再发起采样或初筛读取，已正常选满的结果仍可交付。** 若初筛中断，只保留截止前已检查完全部样本的 Instance。用它们的样本重算 `U` 和 `T`，按冷序选取至多 `T` 个合格 key，包括当前段内已读但尚未选取的结果。没有完整结果时不提交。
- 每批初筛前后和交付前检查运行状态。**暂停或停止时放弃所有未提交结果。** 已接受的请求沿用现有生命周期。

**已知问题（Known issue）**　当前实现可以边等 A 采样，边检查已完成采样的 B。改成全局排序后再初筛，若 A 耗尽收集时间，B 即使已采样完成，本轮也无法提交删除。若实际运行中观察到此类超时影响回收进度，再单独提 PR 处理。

### 5.2 复用现有轮转

保持基础份额、按 key 数加权分配、覆盖子集和采样轮转。若队首有等待优先标记，且出现在当前段必查的位置内，仍可先读它。例如还差 10 个，接下来的 10 个位置都得检查。优先读取不改变全局选择顺序，也不额外读取较热的批次。

- 正常选满或扫完全池时，所有完整采样并参与比较的 Instance 都让出本轮机会（计入 `yielded`），包括因选满而免读的项。否则免读项会挤到队首，影响后续采样公平性。
- 采样失败、已尝试读取、按第 5.4 节主动跳过的项均让出机会。收集超时时，未获检查机会的项保留等待顺序，已开始采样但超时的优先项仍须让出。
- 沿用 `prioritize_location_waiter = plan.partial`。正常选满造成的免读不会单独触发 `partial`。线程池已满且本轮未发起采样时，队列和标记均保持不变。

### 5.3 初筛读取失败只跳过对应 Instance

沿用 [Group LRU 的局部失败规则](cache_reclaimer_group_lru.md)。单个 Instance 的 Location 读取失败时，其他 Instance 仍可按冷序回收。

| 情况 | 处理 |
|---|---|
| 截止时间前已确认某 Instance 采样失败 | 沿用原逻辑，用其他完整样本计算 `U` |
| key 已消失（`EC_NOENT`）、Location 为空或全部受保护 | 该 key 已判定为不合格，可以继续向后检查 |
| 截止时间前初筛 Location 读取报错或结果长度不符 | 本轮排除该 Instance，移除它此前已选的 key，跳过它的后续批次，按剩余样本重算目标 |
| 初筛调用跨过收集截止时间 | 按第 5.1 节结束初筛，按第 5.4 节记录超时项 |

保留其他 Instance 已选 key 的相对顺序。超过新目标时只保留最冷的前 `T` 个。仍有缺口且未超时时，从当前段内尚未处理的最冷位置继续，跳过失败项，复用其他项已读结果。本段耗尽后才进入下一段。所有 Instance 都失败时不提交。

例如 A、B 各采到 4,000 个不同 key，采样比为 4，初始目标为 2,000。B 读取失败后，目标降为 1,000，只在 A 中按冷序选择。此时只能保证剩余 Instance 范围内的 LRU。

### 5.4 初筛超时的 Instance 下一轮让出一次机会

如果最冷的前 `T` 个 key 都属于 A，且每轮读 A 都耗尽收集时间，较热的 B 即使排在轮转队首也没有读取机会。为此只在 `GroupLruRotationState` 中记录一个超时 Instance ID。

1. 只有初筛 `FilterLocIDImpl` 在截止前发起、返回时已到期，且 Reclaimer 仍在运行、未暂停，才记录该批的 Instance ID。截止前返回的读取错误、采样或排序超时、批间到期和提交复核均不触发。
2. 下一轮照常采样。合池前取出并清除标记。若其他 Instance 有完整、非空的样本，本轮跳过 A，A 不参与预算、排序、初筛和提交。若只有 A 有有效样本，则照常处理 A。A 已移除或本轮未采到时，标记同样失效。
3. 再下一轮 A 恢复正常参与。只有新的初筛超时才会再次记录标记。标记随 Group 的轮转状态一起清理。

例如 A、B 各采到 4,000 个不同 key，采样比为 4。第一轮读 A 超时，第二轮仅用 B 的 4,000 个 key 计算目标 1,000，第三轮重新比较 A、B。即使 A 已恢复，第二轮也可能选到较热的 B。若 A 持续超时，仍可能隔轮耗尽时限。

## 6. 保留资格规则和提交行为

初筛仍以至少一个 Location 可删为合格条件。沿用活跃 WRITING、迁移目标、EventReport、在途 Location、多副本和冷热分层的既有保护规则。未读的 key 不触发维护 touch，可能影响后续轮次的采样，不额外扫描补偿。

选中列表交给原有[异步删除路径](cache_reclaimer_async_delete.md)。连续同 Instance 拆批、提交前重读、去重、水位检查、Location 数、字节数、handler 限制和 credit 记账均不变。

**初筛与复核的边界**　初筛决定谁能入选。提交复核只处理已选列表。按现有行为，某段复核读取失败会跳过该段，可能继续处理列表内较热的后续段，不从列表外补位。本次不改变该异常分支。

## 7. 现有指标的口径

- `group_lru_candidate_count` 从全池合格数变为已检查的合格数，含末批未选中的合格 key。按 Instance 暂存，交付时只汇总保留的 Instance。整轮失败、暂停或停止时不累加。最终选中数仍由 `group_lru_selected_block_count` 记录。
- `group_lru_sampled_key_count` 仍按分片累计，含重复项和采样后临时跳过的样本。它不能直接用作 `U` 或已检查候选合格率的分母。
- 因选满而免读的 Instance 计入收集成功。按第 5.4 节临时排除的项不计入收集成功，本轮记 `partial`，不重复记失败或超时。`group_lru_skipped_instance_count` 仍只统计未开始采样的项。收集超时当轮记一次 `deadline`，仅实际失败项计入失败数。
- `group_lru_collect_duration_us` 为采样合并与初筛耗时之和。排序只计入 `group_lru_sort_duration_us`，超时或全部失败提前返回也要扣除本轮已执行的排序耗时。提交、accepted 数和年龄指标沿用原口径。维护 touch 和在途重复过滤按实际发生次数计数。

## 8. 验证计划

基线 `f168ebd0` 已在隔离环境完成两个 Bazel 目标，`CacheReclaimerTest` 183 个用例、`group_lru_traffic_test` 5 个用例均通过。以下为实现后的验收计划，尚无新方案测试或 A/B 结果。

### 8.1 正确性与读取量

在 [CacheReclaimerTest](../../src/master/manager/test/cache_reclaimer_test.cc) 的维护读取桩中按次记录 Instance 和完整 key 列表。初筛与提交复核分别断言，不能仅看最终删除数。用固定资格快照生成全池参考结果，比较有序的 `(instance_id, block_key)` 列表。

| 场景 | 关键断言 |
|---|---|
| 单 Instance，4,000 个唯一样本，目标 1,000 | 全合格时初筛 4 批共 1,024 个，复核 1 批 1,000 个。若最冷 100 个不合格，其余合格，则初筛 5 批共 1,280 个，选第 101 至 1,100 个 |
| 合格率很低或为零 | 仅最后 400 个合格时初筛 16 批共 4,000 个，选中 400 个。全不合格时同样读完，零复核、零提交、零 credit |
| 采样不足、分片重复和小尾部 | 计划 4,000，返回 3,600，去重 3,200，目标 800。重复取最新时间，非法时间归零。覆盖零样本、仅一个可删 key、非默认采样比和总量裁剪 |
| 多 Instance 交错与时间相同 | 覆盖同名 key、跨 256 边界、乱序完成和同段提前停止。结果与按新预算全池过滤后取前 T 项一致 |
| 初筛局部失败 | B 的第 2 批报错或长度不符时，移除其第 1 批的结果和合格计数，不再读 B。同段其余冷 key 不遗漏、不重读。按新目标截取或补读，全部失败时零提交 |
| 初筛耗尽时限 | 超时后不再发起初筛。保留其他已完整检查的 Instance，丢弃超时项和未完成项。验证新目标、顺序和耗时口径。暂停或停止时零新增提交 |
| 临时跳过一轮 | A 占满最冷的前 `T` 个位置且持续超时。第 2 轮仍采样 A、B，只读 B 并按 B 的样本计预算，第 3 轮重新尝试 A。覆盖 A 恢复、被移除、仅 A 有样本和普通报错不触发标记 |
| 并发状态与准入 | 复核时遇到 WRITING、迁移目标、在途或已消失的副本不误删。覆盖多副本、冷热层、各级额度、水位恢复和第 6 节的复核失败行为 |
| 运行状态与公平性 | 覆盖超时、暂停、停止、在途任务计数、等待项移除、线程池满和队列轮转 |

现有单测按下表核对。表中省略公共前缀 `TestGroupLru`。

| 用例 | 验证重点 |
|---|---|
| `FiltersProtectedLocationsBeforeTopBAndCreditsOnlyDeletedKeys` | 新目标为 4，提交 a/4 至 a/7。a/4 保留 EventReport 副本，预计删除 3 个完整 key |
| `ZeroTimeCandidatesStillRequireDeletableLocations` | 提交 b/2 至 b/5，预计删除 4 个完整 key。缺失项和已在途的 b/1 仍受保护 |
| `DoesNotRefillOutsideTopBAfterLocationChanges` | 在 A 初筛抽取快照后、复核前移除 a/1 和 a/2，避免依赖固定的第 2 次读取。仍断言零提交、无补位 |
| `BulkReadFailureIsNotMissingLruTime` | A 采样失败、B 初筛报错时，C 仍提交两个 key，失败计数为 2 |
| `DeadlineRetainsCompleteInstancesAndRealInflightCount`、`SlowInstanceDoesNotBlockHealthySamplingFragments` | 第 5.1 节的慢采样问题影响原来的当轮提交断言。保留健康分片可继续采样和真实在途计数的验证，确认到期后无新初筛、不标记 Location 超时 |
| `LocationTimeoutRotatesBeforeFasterSampler` | 去掉 B 采样等待 A 初筛的依赖。用 A 持续超时验证 B 在下一轮实际提交，随后 A 恢复参与 |
| `PriorityWaiterSamplingTimeoutYieldsNextRound` | A 采样超时后让出。分别覆盖 B 位于必查范围内时优先读、在范围外时按冷序免读 |
| `RemovedWaiterPreservesNextLocationPriority` | 移除原队首，设置访问时间使 b/1 排在 a/1 后且位于必查范围。先读完 B 的 10 个样本，A 超时后按缩减的目标交付 b/1、b/2 |
| `OversizedGroupRotatesCoveredSubset` | 3 个 Instance 每轮覆盖 2 个、选 1 个，连续 6 轮各采样 4 次，验证正常免读也让出机会 |

### 8.2 性能对照

压测、故障注入和 profiling 仅在隔离环境执行。用相同构建参数、后端、配额、写压和种子，对比同一基线与只包含本次改动的版本。

- 积压测试从 160 万 key、90% 水位起写 14 秒，比较相同的 10 个有积压的完整秒。持续流量从 100 万 key、50% 水位起写 60 秒。均用 36 个写线程、每秒 1,500 次写入、每次 64 块，配对比较实际成功新增量。
- 逐轮区分原始及去重采样数、初筛与复核的读取量和批次、资格检查数、收集和排序耗时、相邻两轮开始时间差。比较每秒成功逻辑删除的 Location 数和字节数、CPU 核秒、前台写入 P50/P99、错误率及逻辑水位曲线。
- 低合格率下覆盖单存储类型超限和连续受保护的冷 key。复用[持续流量测试](../../integration_test/reclaimer/group_lru_traffic_test.py)的 `hot_missing` 和 `final_snapshot_lru_inversion_fraction`，比较热点保留率与最终快照 LRU 倒置比例。
- 在 Redis 后端补测 100、512 个 Instance 的冷序交错，分别报告初筛读取的 key 数、调用次数和耗时。例如 `S=1,000`、`B_cfg=100`，512 个 Instance 严格交替，各提供 128 个唯一样本，目标为 6,553。全合格时每段内每个 Instance 仅有一个 key，按选满即停推算，初筛调用从 512 次增至 6,553 次。实际延迟以测量为准。
- 旧实验中按需读取提高吞吐约 42.4%，当时已启用其他基础优化。当前 main 的收益以新 A/B 为准。

功能回归沿用 [持续流量验证](../../integration_test/reclaimer/group_lru_validation.md)。

```bash
bazel test //src/master/manager/test:CacheReclaimerTest \
  //integration_test/reclaimer:group_lru_traffic_test --test_output=errors
```
