#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "kv_cache_manager/common/env_util.h"
#include "kv_cache_manager/common/timestamp_util.h"
#include "kv_cache_manager/common/unittest.h"
#include "kv_cache_manager/config/migration_strategy.h"
#include "kv_cache_manager/data_storage/data_storage_manager.h"
#include "kv_cache_manager/data_storage/data_storage_uri.h"
#include "kv_cache_manager/manager/migration_manager.h"
#include "kv_cache_manager/manager/replication_trigger.h"
#include "kv_cache_manager/meta/cache_location.h"
#include "kv_cache_manager/metrics/metrics_registry.h"
#include "stub.h"

using namespace kv_cache_manager;

namespace {

constexpr char kInstance[] = "replication_instance";
// URI 的 hostname 就是 storage 的 unique_name，因此这里的 fake URI 必须以 kStorage 为 host。
constexpr char kStorage[] = "pace_01";
constexpr char kOtherStorage[] = "cold_01";

// 手写 backend：只提供排空判定所需的两个能力，其余纯虚函数给平凡实现。
// 对齐 MockDataStorageBackend 的形状，但不引 gmock —— 排空判定需要在读路径上被
// 高频调用，用普通成员变量比 EXPECT_CALL 更容易断言调用次数。
class FakeDrainingBackend : public DataStorageBackend {
public:
    explicit FakeDrainingBackend(std::shared_ptr<MetricsRegistry> metrics_registry)
        : DataStorageBackend(std::move(metrics_registry)) {
        SetOpen(true);
        SetAvailable(true);
    }

    void SetDraining(bool draining) { draining_.store(draining, std::memory_order_release); }
    // 所有 URI 返回同一个截止时间；0=未排空，-1=排空但截止时间未知。
    void SetDeadlineMs(int64_t deadline_ms) { deadline_ms_ = deadline_ms; }
    // 非空时按下标循环取值，用于构造「同一 location 的多 spec 落在不同节点」的场景。
    void SetDeadlinePattern(std::vector<int64_t> pattern) { deadline_pattern_ = std::move(pattern); }
    int deadline_call_count() const { return deadline_calls_.load(std::memory_order_relaxed); }

    DataStorageType GetType() override { return DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL; }
    bool Available() override { return true; }
    double GetStorageUsageRatio(const std::string & /*trace_id*/) const override { return 0.0; }
    ErrorCode DoOpen(const StorageConfig & /*config*/, const std::string & /*trace_id*/) override { return EC_OK; }
    ErrorCode Close() override { return EC_OK; }
    std::vector<std::pair<ErrorCode, DataStorageUri>> Create(const std::vector<std::string> &keys,
                                                             size_t /*size_per_key*/,
                                                             const std::string & /*trace_id*/,
                                                             std::function<void()> /*cb*/) override {
        return std::vector<std::pair<ErrorCode, DataStorageUri>>(keys.size(), {EC_OK, DataStorageUri{}});
    }
    std::vector<ErrorCode> Delete(const std::vector<DataStorageUri> &uris,
                                  const std::string & /*trace_id*/,
                                  std::function<void()> /*cb*/) override {
        return std::vector<ErrorCode>(uris.size(), EC_OK);
    }
    std::vector<bool> Exist(const std::vector<DataStorageUri> &uris) override {
        return std::vector<bool>(uris.size(), true);
    }
    std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &uris) override {
        return std::vector<ErrorCode>(uris.size(), EC_OK);
    }
    std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &uris) override {
        return std::vector<ErrorCode>(uris.size(), EC_OK);
    }

    bool HasDrainingNodes() const override { return draining_.load(std::memory_order_acquire); }
    std::vector<int64_t> GetDrainingDeadlineMs(const std::vector<std::string_view> &uris) override {
        deadline_calls_.fetch_add(1, std::memory_order_relaxed);
        std::vector<int64_t> result;
        result.reserve(uris.size());
        for (std::size_t i = 0; i < uris.size(); ++i) {
            result.push_back(deadline_pattern_.empty() ? deadline_ms_
                                                       : deadline_pattern_[i % deadline_pattern_.size()]);
        }
        return result;
    }

private:
    std::atomic<bool> draining_{false};
    int64_t deadline_ms_ = 0;
    std::vector<int64_t> deadline_pattern_;
    mutable std::atomic<int> deadline_calls_{0};
};

// 拦截 MigrationManager::SubmitReplicaBatch，捕获 worker 组装出的 MigrationRequest。
namespace replication_capture_stub {
std::vector<MigrationManager::MigrationRequest> g_requests;
MigrationManager::CopyConcurrencyLimit g_limit{"", SIZE_MAX};
std::vector<ErrorCode> g_results;
std::atomic<int> g_calls{0};
std::function<std::vector<ErrorCode>(const std::vector<MigrationManager::MigrationRequest> &)> g_handler;

void Reset() {
    g_requests.clear();
    g_limit = MigrationManager::CopyConcurrencyLimit{"", SIZE_MAX};
    g_results.clear();
    g_calls = 0;
    g_handler = {};
}

std::vector<ErrorCode> SubmitReplicaBatch_stub(void * /*obj*/,
                                               const std::string & /*trace_id*/,
                                               std::vector<MigrationManager::MigrationRequest> requests,
                                               const MigrationManager::CopyConcurrencyLimit &limit) {
    ++g_calls;
    g_limit = limit;
    if (g_handler) {
        g_requests = requests;
        return g_handler(requests);
    }
    if (!g_results.empty()) {
        const std::size_t count = requests.size();
        g_requests = std::move(requests);
        g_results.resize(count, g_results.back());
        return g_results;
    }
    g_requests = std::move(requests);
    return std::vector<ErrorCode>(g_requests.size(), EC_OK);
}
} // namespace replication_capture_stub

std::string MakePaceUri(int64_t block_key, uint16_t node_id, uint64_t size = 1024) {
    return "pace://" + std::string(kStorage) + "/" + std::to_string(block_key) + "?size=" + std::to_string(size) +
           "&node_id=" + std::to_string(node_id);
}

} // namespace

class ReplicationTriggerTest : public TESTBASE {
public:
    void SetUp() override {
        metrics_registry_ = std::make_shared<MetricsRegistry>();
        data_storage_manager_ = std::make_shared<DataStorageManager>(metrics_registry_);
        draining_backend_ = std::make_shared<FakeDrainingBackend>(metrics_registry_);
        other_backend_ = std::make_shared<FakeDrainingBackend>(metrics_registry_);
        // storage_map_ 是私有的；本 target 用 -fno-access-control 直接注入 fake backend。
        data_storage_manager_->storage_map_[kStorage] = draining_backend_;
        data_storage_manager_->storage_map_[kOtherStorage] = other_backend_;
        // SubmitBatch 需要一个 MigrationManager 实例；请求形状由 stub 捕获，因此这里
        // 只要求它可构造，不要求它有 meta indexer。
        migration_manager_ = std::make_shared<MigrationManager>(nullptr, nullptr, data_storage_manager_);
        replication_capture_stub::Reset();
    }

    void TearDown() override {
        if (trigger_ != nullptr) {
            trigger_->Stop();
            trigger_.reset();
        }
        data_storage_manager_->storage_map_.clear();
    }

    // 测试里不拉起 loop / worker 线程：直接置 running_ 并手动刷新快照，保证断言完全确定性。
    std::shared_ptr<ReplicationTrigger> MakeTrigger(bool mark_draining = true, int64_t deadline_ms = 0) {
        draining_backend_->SetDraining(mark_draining);
        draining_backend_->SetDeadlineMs(deadline_ms);
        trigger_ = std::make_shared<ReplicationTrigger>(migration_manager_, data_storage_manager_, metrics_registry_);
        trigger_->running_.store(true, std::memory_order_release);
        trigger_->RefreshDrainingSnapshot();
        return trigger_;
    }

    static CacheLocationConstPtr MakeLocation(const std::string &location_id,
                                              const std::string &uri,
                                              CacheLocationStatus status = CLS_SERVING,
                                              int64_t create_time = 4321) {
        std::vector<LocationSpec> specs;
        if (!uri.empty()) {
            specs.emplace_back("TP0", uri);
        }
        auto location = std::make_shared<CacheLocation>(
            location_id, status, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, specs.size(), specs);
        location->set_create_time(create_time);
        return location;
    }

    static CacheLocationConstPtr MakeMultiSpecLocation(const std::string &location_id,
                                                       const std::vector<std::string> &uris) {
        std::vector<LocationSpec> specs;
        specs.reserve(uris.size());
        for (std::size_t i = 0; i < uris.size(); ++i) {
            specs.emplace_back("TP" + std::to_string(i), uris[i]);
        }
        auto location = std::make_shared<CacheLocation>(
            location_id, CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, specs.size(), specs);
        location->set_create_time(4321);
        return location;
    }

    void Serve(const KeyVector &keys, const CacheLocationVector &locations) {
        trigger_->OnCacheLocationsServed(kInstance, keys, locations, "trace_read");
    }

    ReplicationTrigger::ReplicationTask MakeTask(int64_t block_key, int64_t deadline_ms) {
        ReplicationTrigger::ReplicationTask task;
        task.instance_id = kInstance;
        task.block_key = block_key;
        task.src_location_id = "loc_" + std::to_string(block_key);
        task.storage_name = kStorage;
        task.deadline_ms = deadline_ms;
        task.enqueue_time_ms = TimestampUtil::GetCurrentTimeMs();
        task.trace_id = "trace_read";
        task.src_specs.emplace_back("TP0", MakePaceUri(block_key, 3));
        task.src_create_time = 4321;
        return task;
    }

    std::vector<ReplicationTrigger::ReplicationTask> TakeQueuedBatch() {
        std::vector<ReplicationTrigger::ReplicationTask> batch;
        std::lock_guard<std::mutex> lock(trigger_->queue_mutex_);
        while (!trigger_->queue_.empty()) {
            batch.push_back(std::move(trigger_->queue_.front()));
            trigger_->queue_.pop_front();
        }
        return batch;
    }

    uint64_t CounterValue(const std::string &name) { return metrics_registry_->GetCounter(name).Get(); }

    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    std::shared_ptr<FakeDrainingBackend> draining_backend_;
    std::shared_ptr<FakeDrainingBackend> other_backend_;
    std::shared_ptr<MigrationManager> migration_manager_;
    std::shared_ptr<ReplicationTrigger> trigger_;
};

// 开关默认关闭：Start 不置 running_，读路径钩子只付一次 relaxed load。
TEST_F(ReplicationTriggerTest, TestDisabledByDefaultDoesNothing) {
    trigger_ = std::make_shared<ReplicationTrigger>(migration_manager_, data_storage_manager_, metrics_registry_);
    ASSERT_FALSE(trigger_->enabled_);
    draining_backend_->SetDraining(true);
    trigger_->Start();
    ASSERT_FALSE(trigger_->IsRunning());

    trigger_->OnCacheLocationsServed(kInstance, {1}, {MakeLocation("loc_1", MakePaceUri(1, 3))}, "trace");
    ASSERT_TRUE(trigger_->queue_.empty());
    ASSERT_EQ(0u, CounterValue("replication.marked_total"));
    ASSERT_EQ(0, draining_backend_->deadline_call_count());
}

TEST_F(ReplicationTriggerTest, TestBackendReadsPreserveKeysAndCompleteSourceSpecs) {
    const int64_t deadline_ms = TimestampUtil::GetCurrentTimeMs() + 600000;
    ASSERT_TRUE(MakeTrigger(true, deadline_ms) != nullptr);
    const auto other = MakeLocation("other", "pace://" + std::string(kOtherStorage) + "/7?node_id=9");
    const auto first = MakeMultiSpecLocation("loc_7", {MakePaceUri(7, 3), MakePaceUri(7, 4)});
    const auto second = MakeLocation("loc_42", MakePaceUri(42, 3));
    // A miss, multiple backends, and a null location must not shift key alignment.
    const LocationsPerKey locations = {{}, {other, first}, {nullptr, second}};
    trigger_->OnBackendCacheLocationsServed(kInstance, {99, 7, 42}, locations, "backend_read");
    trigger_->OnBackendCacheLocationsServed(kInstance, {99, 7, 42}, locations, "backend_read_again");

    ASSERT_EQ(2u, trigger_->queue_.size());
    EXPECT_EQ(7, trigger_->queue_[0].block_key);
    EXPECT_EQ("loc_7", trigger_->queue_[0].src_location_id);
    EXPECT_EQ(2u, trigger_->queue_[0].src_specs.size());
    EXPECT_EQ(deadline_ms, trigger_->queue_[0].deadline_ms);
    EXPECT_EQ(42, trigger_->queue_[1].block_key);
    EXPECT_EQ("loc_42", trigger_->queue_[1].src_location_id);
    EXPECT_EQ(2u, CounterValue("replication.marked_total"));
}

TEST_F(ReplicationTriggerTest, TestBackendReadsSkipStoppedAndNonDrainingTriggers) {
    ASSERT_TRUE(MakeTrigger(false) != nullptr);
    const LocationsPerKey locations = {{MakeLocation("loc_7", MakePaceUri(7, 3))}};
    trigger_->OnBackendCacheLocationsServed(kInstance, {7}, locations, "no_draining");
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_EQ(0, draining_backend_->deadline_call_count());

    draining_backend_->SetDraining(true);
    trigger_->RefreshDrainingSnapshot();
    trigger_->running_.store(false, std::memory_order_release);
    trigger_->OnBackendCacheLocationsServed(kInstance, {7}, locations, "stopped");
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_EQ(0, draining_backend_->deadline_call_count());
}

// 同一个 block 被读 100 次只入队一次：热 key 放大必须被去重挡在队列之外。
TEST_F(ReplicationTriggerTest, TestMarkDeduplicatesRepeatedReads) {
    const int64_t deadline_ms = TimestampUtil::GetCurrentTimeMs() + 600000;
    ASSERT_TRUE(MakeTrigger(true, deadline_ms) != nullptr);
    ASSERT_EQ(1u, trigger_->GetSnapshot()->first_seen_ms.size());

    const auto location = MakeLocation("loc_7", MakePaceUri(7, 3));
    for (int i = 0; i < 100; ++i) {
        Serve({7}, {location});
    }
    ASSERT_EQ(1u, trigger_->queue_.size());
    ASSERT_EQ(1u, trigger_->mark_dedup_.size());
    ASSERT_EQ(1u, CounterValue("replication.marked_total"));
    ASSERT_EQ(0u, CounterValue("replication.mark_dropped_total"));
    ASSERT_GT(draining_backend_->deadline_call_count(), 0);

    const auto &task = trigger_->queue_.front();
    ASSERT_EQ(std::string(kInstance), task.instance_id);
    ASSERT_EQ(7, task.block_key);
    ASSERT_EQ("loc_7", task.src_location_id);
    ASSERT_EQ(std::string(kStorage), task.storage_name);
    ASSERT_EQ(deadline_ms, task.deadline_ms);
    ASSERT_EQ(4321, task.src_create_time);
    ASSERT_EQ(1u, task.src_specs.size());
}

// 非排空 storage、非 SERVING、空 id、空 spec 一律跳过，且不触发任何 deadline 查询。
TEST_F(ReplicationTriggerTest, TestMarkSkipsIneligibleLocations) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);

    Serve({1}, {MakeLocation("loc_1", "pace://" + std::string(kOtherStorage) + "/1?size=1024&node_id=3")});
    Serve({2}, {MakeLocation("loc_2", MakePaceUri(2, 3), CLS_WRITING)});
    Serve({3}, {MakeLocation("", MakePaceUri(3, 3))});
    Serve({4}, {MakeLocation("loc_4", "")});
    Serve({5}, {nullptr});

    ASSERT_TRUE(trigger_->queue_.empty());
    ASSERT_EQ(0u, CounterValue("replication.marked_total"));
    ASSERT_EQ(0, draining_backend_->deadline_call_count());
}

// 队列满即丢弃：绝不阻塞读线程，也绝不越过容量上限。
TEST_F(ReplicationTriggerTest, TestQueueCapacityDropsWithoutBlocking) {
    ScopedEnv queue_capacity("kvcm.replication.queue_capacity", "2");
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    ASSERT_EQ(2, trigger_->queue_capacity_);

    for (int64_t block_key = 1; block_key <= 5; ++block_key) {
        Serve({block_key}, {MakeLocation("loc_" + std::to_string(block_key), MakePaceUri(block_key, 3))});
    }
    ASSERT_EQ(2u, trigger_->queue_.size());
    ASSERT_EQ(2u, trigger_->mark_dedup_.size());
    ASSERT_EQ(2u, CounterValue("replication.marked_total"));
    ASSERT_EQ(3u, CounterValue("replication.mark_dropped_total"));
}

// 去重表满时丢弃新标记，而不是淘汰既有键（淘汰会让已复制的热块重新入队）。
TEST_F(ReplicationTriggerTest, TestDedupCapacityDropsNewMarks) {
    ScopedEnv dedup_capacity("kvcm.replication.mark_dedup_capacity", "2");
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    ASSERT_EQ(2, trigger_->mark_dedup_capacity_);

    for (int64_t block_key = 1; block_key <= 5; ++block_key) {
        Serve({block_key}, {MakeLocation("loc_" + std::to_string(block_key), MakePaceUri(block_key, 3))});
    }
    ASSERT_EQ(2u, trigger_->queue_.size());
    ASSERT_EQ(2u, trigger_->mark_dedup_.size());
    ASSERT_EQ(3u, CounterValue("replication.mark_dropped_total"));
}

// PACE 报 -1（排空但截止时间未知）时用「首次观察时刻 + 兜底宽限」推算截止时间。
TEST_F(ReplicationTriggerTest, TestUnknownDeadlineFallsBackToGrace) {
    ScopedEnv fallback_grace("kvcm.replication.fallback_grace_ms", "480000");
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    const int64_t before_ms = TimestampUtil::GetCurrentTimeMs();
    ASSERT_TRUE(MakeTrigger(true, -1) != nullptr);
    const int64_t after_ms = TimestampUtil::GetCurrentTimeMs();

    Serve({11}, {MakeLocation("loc_11", MakePaceUri(11, 3))});
    ASSERT_EQ(1u, trigger_->queue_.size());
    const int64_t first_seen_ms = trigger_->GetSnapshot()->first_seen_ms.at(kStorage);
    ASSERT_GE(first_seen_ms, before_ms);
    ASSERT_LE(first_seen_ms, after_ms);
    ASSERT_EQ(first_seen_ms + 480000, trigger_->queue_.front().deadline_ms);
}

// 一个 location 的多 spec 可能落在不同节点：只要任一 spec 排空就复制，
// 截止时间取非零值的最小值（0 表示该 spec 所在节点未排空）。
TEST_F(ReplicationTriggerTest, TestDeadlineIsEarliestOverDrainingSpecs) {
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    draining_backend_->SetDeadlinePattern({0, 5000, 9000});

    const auto location = MakeMultiSpecLocation("loc_12", {MakePaceUri(12, 1), MakePaceUri(12, 2), MakePaceUri(12, 3)});
    Serve({12}, {location});
    ASSERT_EQ(1u, trigger_->queue_.size());
    ASSERT_EQ(5000, trigger_->queue_.front().deadline_ms);

    // 全部 spec 都未排空时不复制。
    draining_backend_->SetDeadlinePattern({0, 0, 0});
    Serve({13}, {MakeMultiSpecLocation("loc_13", {MakePaceUri(13, 1), MakePaceUri(13, 2)})});
    ASSERT_EQ(1u, trigger_->queue_.size());
}

// 排空快照变空即窗口结束：去重键与排队任务一起清掉。
TEST_F(ReplicationTriggerTest, TestEmptySnapshotClearsMarksAndQueue) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    for (int64_t block_key = 1; block_key <= 3; ++block_key) {
        Serve({block_key}, {MakeLocation("loc_" + std::to_string(block_key), MakePaceUri(block_key, 3))});
    }
    ASSERT_EQ(3u, trigger_->queue_.size());
    ASSERT_EQ(3u, trigger_->mark_dedup_.size());

    draining_backend_->SetDraining(false);
    trigger_->RefreshDrainingSnapshot();
    ASSERT_TRUE(trigger_->GetSnapshot()->first_seen_ms.empty());
    ASSERT_TRUE(trigger_->queue_.empty());
    ASSERT_TRUE(trigger_->mark_dedup_.empty());

    // 窗口重开后同一个 block 可以重新被标记。
    draining_backend_->SetDraining(true);
    trigger_->RefreshDrainingSnapshot();
    ASSERT_EQ(1u, trigger_->GetSnapshot()->first_seen_ms.size());
    Serve({1}, {MakeLocation("loc_1", MakePaceUri(1, 3))});
    ASSERT_EQ(1u, trigger_->queue_.size());
}

// 窗口不足的任务必须在任何分配之前被丢弃，并清掉去重键让后续读能重试。
TEST_F(ReplicationTriggerTest, TestWindowCutoffDropsBeforeSubmission) {
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);

    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    // min_remaining_ms 默认 10000：deadline 差 1ms 即判窗口不足。
    std::vector<ReplicationTrigger::ReplicationTask> batch;
    batch.push_back(MakeTask(21, now_ms + trigger_->min_remaining_ms_ - 1));
    trigger_->mark_dedup_.insert(ReplicationTrigger::DedupKey{kInstance, 21, "loc_21"});
    trigger_->SubmitBatch(std::move(batch));

    ASSERT_EQ(0, replication_capture_stub::g_calls.load());
    ASSERT_EQ(1u, CounterValue("replication.window_expired_total"));
    ASSERT_TRUE(trigger_->mark_dedup_.empty());
}

// 边界另一侧：窗口刚好够（+1ms）就必须提交，不得误丢。
TEST_F(ReplicationTriggerTest, TestWindowBoundarySubmits) {
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);

    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    std::vector<ReplicationTrigger::ReplicationTask> batch;
    batch.push_back(MakeTask(22, now_ms + trigger_->min_remaining_ms_ + 1));
    trigger_->mark_dedup_.insert(ReplicationTrigger::DedupKey{kInstance, 22, "loc_22"});
    trigger_->SubmitBatch(std::move(batch));

    ASSERT_EQ(1, replication_capture_stub::g_calls.load());
    ASSERT_EQ(0u, CounterValue("replication.window_expired_total"));
    // EC_OK 是成功态：去重键粘性保留，避免热块每次读都重新占用一次提交准入。
    ASSERT_EQ(1u, trigger_->mark_dedup_.size());
}

// worker 组装出的 MigrationRequest：源与目标同 storage、保留源端、同步执行、带完整源快照。
TEST_F(ReplicationTriggerTest, TestAssembledRequestKeepsSourceOnSameStorage) {
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    ScopedEnv concurrency("kvcm.replication.max_concurrency", "64");
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);

    std::vector<ReplicationTrigger::ReplicationTask> batch;
    batch.push_back(MakeTask(31, TimestampUtil::GetCurrentTimeMs() + 600000));
    trigger_->SubmitBatch(std::move(batch));

    ASSERT_EQ(1, replication_capture_stub::g_calls.load());
    ASSERT_EQ(1u, replication_capture_stub::g_requests.size());
    const auto &request = replication_capture_stub::g_requests.front();
    ASSERT_EQ(std::string(kInstance), request.instance_id);
    ASSERT_EQ(31, request.block_key);
    ASSERT_EQ("loc_31", request.src_location_id);
    ASSERT_EQ(std::string(kStorage), request.src_storage_name);
    // 加副本而非迁移：源与目标是同一个已注册 storage，且源端必须保留。
    ASSERT_EQ(request.src_storage_name, request.dst_storage_name);
    ASSERT_EQ(MigrationRetention::MIGRATION_RETENTION_KEEP_BOTH, request.retention);
    ASSERT_EQ(MigrationCopyExecutionMode::SYNC, request.copy_execution_mode);
    ASSERT_TRUE(request.is_replica_request);
    ASSERT_FALSE(request.src_specs.empty());
    ASSERT_EQ(4321, request.src_create_time);
    // 复制请求不带 group 名：额度按「全部复制任务」统计，配额准入由 MigrationManager 自行解析。
    ASSERT_TRUE(request.instance_group_name.empty());
    ASSERT_EQ(64u, replication_capture_stub::g_limit.max_concurrency);
    ASSERT_TRUE(replication_capture_stub::g_limit.instance_group_name.empty());
}

// Terminal failure releases only its own source mark; admission pressure retains
// the task and its queue reservation until automatic retry or window expiry.
TEST_F(ReplicationTriggerTest, TestDedupLifecycleFollowsSubmissionResult) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    Serve({41}, {MakeLocation("loc_41", MakePaceUri(41, 3))});
    replication_capture_stub::g_results = {EC_ERROR};
    EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
    EXPECT_TRUE(trigger_->mark_dedup_.empty());
    EXPECT_TRUE(trigger_->pending_tasks_.empty());

    Serve({42}, {MakeLocation("loc_42", MakePaceUri(42, 3))});
    replication_capture_stub::g_results = {EC_OUT_OF_LIMIT};
    EXPECT_TRUE(trigger_->SubmitBatch(TakeQueuedBatch()));
    EXPECT_EQ(1u, trigger_->mark_dedup_.size());
    EXPECT_EQ(1u, trigger_->queue_.size());
    EXPECT_EQ(1u, trigger_->pending_tasks_.size());
    EXPECT_EQ(1u, CounterValue("replication.retry_total"));

    replication_capture_stub::g_results = {EC_OK};
    EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch())); // No intervening read.
    EXPECT_TRUE(trigger_->pending_tasks_.empty());
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_EQ(1u, trigger_->mark_dedup_.size());
    Serve({42}, {MakeLocation("loc_42", MakePaceUri(42, 3))});
    EXPECT_TRUE(trigger_->queue_.empty()); // Repeated read of the same source stays deduplicated.
}

TEST_F(ReplicationTriggerTest, TestSameBlockSourcesAreIndependent) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    auto n0 = MakeLocation("n0", MakePaceUri(7, 3));
    auto n1 = MakeLocation("n1", MakePaceUri(8, 3));
    auto same_id = MakeLocation("n0", MakePaceUri(9, 3), CLS_SERVING, 4322);
    trigger_->OnBackendCacheLocationsServed(kInstance, {7}, {{n0, n1, same_id}}, "read");
    trigger_->OnBackendCacheLocationsServed(kInstance, {7}, {{n0, n1, same_id}}, "read_again");
    ASSERT_EQ(2u, trigger_->queue_.size());
    EXPECT_EQ(2u, trigger_->mark_dedup_.size());
    EXPECT_EQ(2u, trigger_->pending_tasks_.size());
    EXPECT_EQ(4321, trigger_->queue_[0].src_create_time); // Preserve CAS snapshot, not a dedup dimension.

    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    replication_capture_stub::g_results = {EC_OK, EC_EXIST};
    EXPECT_TRUE(trigger_->SubmitBatch(TakeQueuedBatch()));
    ASSERT_EQ(1u, trigger_->queue_.size());
    EXPECT_EQ("n1", trigger_->queue_[0].src_location_id);
    replication_capture_stub::g_results = {EC_OK};
    EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
    EXPECT_TRUE(trigger_->pending_tasks_.empty());
    EXPECT_EQ(2u, trigger_->mark_dedup_.size());
}

TEST_F(ReplicationTriggerTest, TestRetryReservationCannotBeStolenByNewReads) {
    ScopedEnv capacity("kvcm.replication.queue_capacity", "1");
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Serve({7}, {MakeLocation("n0", MakePaceUri(7, 3))});
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    replication_capture_stub::g_handler = [this](const auto &requests) {
        EXPECT_TRUE(trigger_->queue_.empty()); // The original task is in flight.
        Serve({8}, {MakeLocation("other", MakePaceUri(8, 3))});
        EXPECT_TRUE(trigger_->queue_.empty()); // Capacity includes the in-flight reservation.
        return std::vector<ErrorCode>(requests.size(), EC_OUT_OF_LIMIT);
    };
    EXPECT_TRUE(trigger_->SubmitBatch(TakeQueuedBatch()));
    ASSERT_EQ(1u, trigger_->queue_.size());
    EXPECT_EQ(7, trigger_->queue_.front().block_key);
    EXPECT_EQ(1u, CounterValue("replication.mark_dropped_total"));
}

TEST_F(ReplicationTriggerTest, TestRetryExpiresWithoutAnotherRead) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Serve({7}, {MakeLocation("n0", MakePaceUri(7, 3))});
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    replication_capture_stub::g_results = {EC_OUT_OF_LIMIT};
    EXPECT_TRUE(trigger_->SubmitBatch(TakeQueuedBatch()));
    ASSERT_EQ(1u, trigger_->queue_.size());
    trigger_->queue_.front().deadline_ms = TimestampUtil::GetCurrentTimeMs() + trigger_->min_remaining_ms_ - 1;
    EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
    EXPECT_EQ(1, replication_capture_stub::g_calls.load());
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_TRUE(trigger_->pending_tasks_.empty());
    EXPECT_TRUE(trigger_->mark_dedup_.empty());
    EXPECT_EQ(1u, CounterValue("replication.window_expired_total"));
}

TEST_F(ReplicationTriggerTest, TestClearedBatchCannotRetryOrEraseNewGeneration) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    for (const auto result : {EC_OUT_OF_LIMIT, EC_ERROR, EC_OK}) {
        trigger_->ClearMarksAndQueue();
        Serve({7}, {MakeLocation("n0", MakePaceUri(7, 3))});
        replication_capture_stub::g_handler = [this, result](const auto &requests) {
            trigger_->ClearMarksAndQueue();                      // Drain ended while admission was running.
            Serve({7}, {MakeLocation("n0", MakePaceUri(7, 3))}); // New generation, same identity.
            return std::vector<ErrorCode>(requests.size(), result);
        };
        EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
        EXPECT_EQ(1u, trigger_->queue_.size());
        EXPECT_EQ(1u, trigger_->pending_tasks_.size());
        EXPECT_EQ(1u, trigger_->mark_dedup_.size());
        EXPECT_EQ(0, trigger_->queue_.front().retry_count);
    }
}

TEST_F(ReplicationTriggerTest, TestWorkerRetriesWithoutReadsAndRespectsBatchConcurrency) {
    ScopedEnv concurrency("kvcm.replication.max_concurrency", "2");
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Serve({1, 2, 3},
          {MakeLocation("n0", MakePaceUri(1, 3)),
           MakeLocation("n1", MakePaceUri(2, 3)),
           MakeLocation("n2", MakePaceUri(3, 3))});
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    std::atomic<int> accepted{0};
    std::atomic<bool> oversized{false};
    replication_capture_stub::g_handler = [&accepted, &oversized](const auto &requests) {
        if (requests.size() > 2)
            oversized.store(true);
        if (replication_capture_stub::g_calls.load() == 1) {
            return std::vector<ErrorCode>(requests.size(), EC_OUT_OF_LIMIT);
        }
        accepted.fetch_add(requests.size());
        return std::vector<ErrorCode>(requests.size(), EC_OK);
    };
    trigger_->worker_thread_ = std::thread([this] { trigger_->WorkerLoop(); });
    for (int i = 0; i < 400 && accepted.load() < 3; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    trigger_->Stop(); // Joins before the stub and captures leave scope.
    EXPECT_EQ(3, accepted.load());
    EXPECT_FALSE(oversized.load());
    EXPECT_EQ(3, replication_capture_stub::g_calls.load());
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_TRUE(trigger_->pending_tasks_.empty());
}

// Start/Stop 幂等，且 Stop 会 join 掉 worker 与快照线程。
TEST_F(ReplicationTriggerTest, TestStartStopIdempotent) {
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    draining_backend_->SetDraining(true);
    draining_backend_->SetDeadlineMs(TimestampUtil::GetCurrentTimeMs() + 600000);
    trigger_ = std::make_shared<ReplicationTrigger>(migration_manager_, data_storage_manager_, metrics_registry_);

    trigger_->Start();
    ASSERT_TRUE(trigger_->IsRunning());
    trigger_->Start(); // 第二次是 no-op
    ASSERT_TRUE(trigger_->IsRunning());
    ASSERT_EQ(1u, trigger_->GetSnapshot()->first_seen_ms.size());

    trigger_->Stop();
    ASSERT_FALSE(trigger_->IsRunning());
    ASSERT_TRUE(trigger_->GetSnapshot()->first_seen_ms.empty());
    trigger_->Stop(); // 第二次是 no-op
    ASSERT_FALSE(trigger_->IsRunning());

    // Stop 之后读路径钩子立即返回。
    trigger_->OnCacheLocationsServed(kInstance, {1}, {MakeLocation("loc_1", MakePaceUri(1, 3))}, "trace");
    ASSERT_TRUE(trigger_->queue_.empty());
}

// 越界配置落回默认值，而不是被夹到边界上。
TEST_F(ReplicationTriggerTest, TestOutOfRangeConfigFallsBackToDefault) {
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    ScopedEnv concurrency("kvcm.replication.max_concurrency", "65");
    ScopedEnv batch_size("kvcm.replication.batch_size", "0");
    ScopedEnv min_remaining("kvcm.replication.min_remaining_ms", "-5");
    ScopedEnv dedup("kvcm.replication.mark_dedup_capacity", "0");
    trigger_ = std::make_shared<ReplicationTrigger>(migration_manager_, data_storage_manager_, metrics_registry_);
    ASSERT_TRUE(trigger_->enabled_);
    ASSERT_EQ(16, trigger_->max_concurrency_);
    ASSERT_EQ(32, trigger_->batch_size_);
    ASSERT_EQ(10000, trigger_->min_remaining_ms_);
    ASSERT_EQ(1000000, trigger_->mark_dedup_capacity_);
    ASSERT_EQ(100000, trigger_->queue_capacity_);
}

// 下划线形式的 key 是点号形式的回退，两者都遵循同一套默认值与范围校验。
TEST_F(ReplicationTriggerTest, TestUnderscoreEnvFallback) {
    ScopedEnv enabled("kvcm_replication_enabled", "true");
    ScopedEnv concurrency("kvcm_replication_max_concurrency", "64");
    trigger_ = std::make_shared<ReplicationTrigger>(migration_manager_, data_storage_manager_, metrics_registry_);
    ASSERT_TRUE(trigger_->enabled_);
    ASSERT_EQ(64, trigger_->max_concurrency_);
}

TEST_F(ReplicationTriggerTest, TestWantSourceCandidatesGate) {
    // 未开启：Start 不置 running_，开关恒 false。
    trigger_ = std::make_shared<ReplicationTrigger>(migration_manager_, data_storage_manager_, metrics_registry_);
    trigger_->Start();
    ASSERT_FALSE(trigger_->WantSourceCandidates());

    // 运行中但无排空：仍 false。
    ASSERT_TRUE(MakeTrigger(false, 0) != nullptr);
    ASSERT_TRUE(trigger_->IsRunning());
    ASSERT_FALSE(trigger_->WantSourceCandidates());

    // 运行中且有排空：true。
    draining_backend_->SetDraining(true);
    trigger_->RefreshDrainingSnapshot();
    ASSERT_TRUE(trigger_->WantSourceCandidates());

    // 排空结束：回到 false。
    draining_backend_->SetDraining(false);
    trigger_->RefreshDrainingSnapshot();
    ASSERT_FALSE(trigger_->WantSourceCandidates());

    // 重新排空后 Stop：回到 false。
    draining_backend_->SetDraining(true);
    trigger_->RefreshDrainingSnapshot();
    ASSERT_TRUE(trigger_->WantSourceCandidates());
    trigger_->Stop();
    ASSERT_FALSE(trigger_->WantSourceCandidates());
}

TEST_F(ReplicationTriggerTest, TestAsyncReplicaFailureReleasesDedup) {
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    trigger_->RegisterReplicaTerminalCallback();
    trigger_->mark_dedup_.insert(ReplicationTrigger::DedupKey{kInstance, 61, "loc_61_a"});
    trigger_->mark_dedup_.insert(ReplicationTrigger::DedupKey{kInstance, 61, "loc_61_b"});
    ASSERT_EQ(2u, trigger_->mark_dedup_.size());

    // 受理后终态失败：只释放对应源 location 的去重键，另一个源保留。
    migration_manager_->NotifyReplicaTerminalFailure(kInstance, 61, "loc_61_a");
    ASSERT_EQ(1u, trigger_->mark_dedup_.size());
    ASSERT_EQ(0u, trigger_->mark_dedup_.count(ReplicationTrigger::DedupKey{kInstance, 61, "loc_61_a"}));
    ASSERT_EQ(1u, trigger_->mark_dedup_.count(ReplicationTrigger::DedupKey{kInstance, 61, "loc_61_b"}));

    // Stop 注销回调并清空去重表：此后终态失败不再触碰去重表（weak_ptr 亦防回调已析构的 trigger）。
    trigger_->Stop();
    trigger_->mark_dedup_.insert(ReplicationTrigger::DedupKey{kInstance, 62, "loc_62"});
    migration_manager_->NotifyReplicaTerminalFailure(kInstance, 62, "loc_62");
    ASSERT_EQ(1u, trigger_->mark_dedup_.size());
    ASSERT_EQ(1u, trigger_->mark_dedup_.count(ReplicationTrigger::DedupKey{kInstance, 62, "loc_62"}));
}

TEST_F(ReplicationTriggerTest, TestReplicaTerminalCallbackThroughStartAndRealFailure) {
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    draining_backend_->SetDraining(true);
    draining_backend_->SetDeadlineMs(TimestampUtil::GetCurrentTimeMs() + 600000);
    trigger_ = std::make_shared<ReplicationTrigger>(migration_manager_, data_storage_manager_, metrics_registry_);
    trigger_->Start(); // Start 内部注册终态回调
    ASSERT_TRUE(trigger_->IsRunning());

    MigrationManager::CopyTaskContext ctx;
    ctx.instance_id = kInstance;
    ctx.block_key = 71;
    ctx.src_location_id = "loc_71";
    ctx.is_replica_request = true;
    const ReplicationTrigger::DedupKey key{kInstance, 71, "loc_71"};

    // 真实受理后失败：经 Start 注册的回调释放去重键。
    trigger_->mark_dedup_.insert(key);
    migration_manager_->FinishCopyTaskAsFailed(ctx, "copy_failed", /*record_completion=*/true);
    ASSERT_EQ(0u, trigger_->mark_dedup_.count(key));

    // 受理前拒绝（record_completion=false）：不是终态，不通知，去重键保留。
    trigger_->mark_dedup_.insert(key);
    migration_manager_->FinishCopyTaskAsFailed(ctx, "rejected_before_acceptance", /*record_completion=*/false);
    ASSERT_EQ(1u, trigger_->mark_dedup_.count(key));

    // 副本已存在（promotion_sync_unconfirmed）：notify_replica_failure=false，保持粘性，
    // 否则会反复重复复制。成功终态同理不通知（CompleteCopyTaskAsSucceeded 无 notify）。
    migration_manager_->FinishCopyTaskAsFailed(
        ctx, "promotion_sync_unconfirmed", /*record_completion=*/true, /*notify_replica_failure=*/false);
    ASSERT_EQ(1u, trigger_->mark_dedup_.count(key));

    trigger_->Stop();
}
