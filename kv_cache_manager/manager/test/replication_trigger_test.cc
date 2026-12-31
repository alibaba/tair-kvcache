#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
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
#include "kv_cache_manager/meta/spec_storage/location_spec_storage.h"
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
    // 打开后走 spec 零拷贝路径；两条路径共用同一套 deadline 取值，便于对比结论一致。
    void SetSupportsSpecs(bool supports) { supports_specs_ = supports; }
    // 故意短返回一个元素，用于验证「长度不符即退回 URI 路径」。
    void SetSpecsShortResult(bool short_result) { specs_short_result_ = short_result; }
    int specs_deadline_call_count() const { return specs_deadline_calls_.load(std::memory_order_relaxed); }
    std::size_t last_specs_input_count() const { return last_specs_input_count_; }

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

    bool SupportsGetDrainingDeadlineMsSpecs() const noexcept override { return supports_specs_; }
    // 只读 SpecCount()，不重组 URI —— 这正是快路径要省掉的开销。
    // 结果按 storages 顺序、每个 storage 内按 spec 下标展平。
    std::vector<int64_t> GetDrainingDeadlineMsSpecs(const std::vector<const LocationSpecStorage *> &storages) override {
        specs_deadline_calls_.fetch_add(1, std::memory_order_relaxed);
        last_specs_input_count_ = storages.size();
        std::vector<int64_t> result;
        for (const LocationSpecStorage *storage : storages) {
            const std::size_t spec_count = storage != nullptr ? storage->SpecCount() : 0;
            for (std::size_t i = 0; i < spec_count; ++i) {
                result.push_back(deadline_pattern_.empty()
                                     ? deadline_ms_
                                     : deadline_pattern_[result.size() % deadline_pattern_.size()]);
            }
        }
        if (specs_short_result_ && !result.empty()) {
            result.pop_back();
        }
        return result;
    }

private:
    std::atomic<bool> draining_{false};
    int64_t deadline_ms_ = 0;
    std::vector<int64_t> deadline_pattern_;
    mutable std::atomic<int> deadline_calls_{0};
    bool supports_specs_ = false;
    bool specs_short_result_ = false;
    std::size_t last_specs_input_count_ = 0;
    mutable std::atomic<int> specs_deadline_calls_{0};
};

// 拦截 MigrationManager::SubmitReplicaBatch，捕获 worker 组装出的 MigrationRequest。
namespace replication_capture_stub {
std::vector<MigrationManager::MigrationRequest> g_requests;
MigrationManager::CopyConcurrencyLimit g_limit{"", SIZE_MAX};
std::vector<ErrorCode> g_results;
int g_calls = 0;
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
                                               const MigrationManager::CopyConcurrencyLimit &limit,
                                               ReplicaSlots *) {
    ++g_calls;
    g_limit = limit;
    if (g_handler)
        return g_handler(requests);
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

namespace concurrent_prepare_stub {
struct State {
    std::mutex mutex;
    std::condition_variable cv;
    int entered = 0;
    bool release = false;
    std::vector<int64_t> keys;
};
State *state = nullptr;
std::vector<ErrorCode> Submit(void *,
                              const std::string &,
                              std::vector<MigrationManager::MigrationRequest> requests,
                              const MigrationManager::CopyConcurrencyLimit &,
                              ReplicaSlots *) {
    std::unique_lock<std::mutex> lock(state->mutex);
    for (const auto &request : requests)
        state->keys.push_back(request.block_key);
    ++state->entered;
    state->cv.notify_all();
    state->cv.wait(lock, [] { return state->release; });
    return std::vector<ErrorCode>(requests.size(), EC_OK);
}
} // namespace concurrent_prepare_stub

std::string MakeBackendUri(int64_t block_key, uint16_t node_id, uint64_t size = 1024) {
    return "dummy://" + std::string(kStorage) + "/" + std::to_string(block_key) + "?size=" + std::to_string(size) +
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
        migration_manager_->DebugEnableCopySubmissionsForTest();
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

    // GetCacheLocationsByBackend 的形状：每个 key 一组候选 location。
    void ServeBatch(const KeyVector &keys, const LocationsPerKey &locations_per_key) {
        trigger_->OnCacheLocationBatchServed(kInstance, keys, locations_per_key, "trace_read");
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
        task.src_specs.emplace_back("TP0", MakeBackendUri(block_key, 3));
        task.src_create_time = 4321;
        task.generation = GetAdmission()->id;
        return task;
    }

    std::vector<ReplicationTrigger::ReplicationTask>
    TakeQueuedBatch(std::chrono::steady_clock::time_point now = std::chrono::steady_clock::time_point::max()) {
        std::vector<ReplicationTrigger::ReplicationTask> batch;
        std::lock_guard<std::mutex> lock(trigger_->queue_mutex_);
        trigger_->PromoteReadyRetriesLocked(now);
        while (!trigger_->queue_.empty()) {
            batch.push_back(std::move(trigger_->queue_.front()));
            trigger_->queue_.pop_front();
        }
        return batch;
    }

    std::shared_ptr<ReplicationTrigger::AdmissionGeneration> GetAdmission() const {
        return trigger_->GetSnapshot()->admission;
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

    trigger_->OnCacheLocationsServed(kInstance, {1}, {MakeLocation("loc_1", MakeBackendUri(1, 3))}, "trace");
    ASSERT_TRUE(trigger_->queue_.empty());
    ASSERT_EQ(0u, CounterValue("replication.marked_total"));
    ASSERT_EQ(0, draining_backend_->deadline_call_count());
}

// 同一个 block 被读 100 次只入队一次：热 key 放大必须被去重挡在队列之外。
TEST_F(ReplicationTriggerTest, TestMarkDeduplicatesRepeatedReads) {
    const int64_t deadline_ms = TimestampUtil::GetCurrentTimeMs() + 600000;
    ASSERT_TRUE(MakeTrigger(true, deadline_ms) != nullptr);
    ASSERT_EQ(1u, trigger_->GetSnapshot()->first_seen_ms.size());

    const auto location = MakeLocation("loc_7", MakeBackendUri(7, 3));
    for (int i = 0; i < 100; ++i) {
        Serve({7}, {location});
    }
    ASSERT_EQ(1u, trigger_->queue_.size());
    ASSERT_EQ(1u, GetAdmission()->marks.size());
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

    Serve({1}, {MakeLocation("loc_1", "dummy://" + std::string(kOtherStorage) + "/1?size=1024&node_id=3")});
    Serve({2}, {MakeLocation("loc_2", MakeBackendUri(2, 3), CLS_WRITING)});
    Serve({3}, {MakeLocation("", MakeBackendUri(3, 3))});
    Serve({4}, {MakeLocation("loc_4", "")});
    Serve({5}, {nullptr});

    ASSERT_TRUE(trigger_->queue_.empty());
    ASSERT_EQ(0u, CounterValue("replication.marked_total"));
    ASSERT_EQ(0, draining_backend_->deadline_call_count());
}

// 一次多 key 请求整批入队：去重、指标与逐候选实现口径一致，重复整批读不再新增。
TEST_F(ReplicationTriggerTest, TestBatchedMarkingAcceptsWholeRequestInOnePass) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);

    KeyVector keys;
    LocationsPerKey locations_per_key;
    for (int64_t block_key = 1; block_key <= 64; ++block_key) {
        keys.push_back(block_key);
        locations_per_key.push_back({MakeLocation("loc_" + std::to_string(block_key), MakeBackendUri(block_key, 3))});
    }

    ServeBatch(keys, locations_per_key);
    ASSERT_EQ(64u, trigger_->queue_.size());
    ASSERT_EQ(64u, GetAdmission()->marks.size());
    ASSERT_EQ(64u, GetAdmission()->pending.size());
    ASSERT_EQ(64u, CounterValue("replication.marked_total"));
    ASSERT_EQ(0u, CounterValue("replication.mark_dropped_total"));

    // 同一批再读一次：预筛全部判重，既不深拷贝也不入队，指标不变。
    ServeBatch(keys, locations_per_key);
    ASSERT_EQ(64u, trigger_->queue_.size());
    ASSERT_EQ(64u, GetAdmission()->marks.size());
    ASSERT_EQ(64u, CounterValue("replication.marked_total"));
    ASSERT_EQ(0u, CounterValue("replication.mark_dropped_total"));
}

// 容量在单次请求内逐项生效：先到的占额度，超出的按丢弃计，不越过上限。
TEST_F(ReplicationTriggerTest, TestBatchedMarkingHonorsCapacityWithinOneRequest) {
    ScopedEnv queue_capacity("kvcm.replication.queue_capacity", "3");
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    ASSERT_EQ(3, trigger_->queue_capacity_);

    KeyVector keys;
    LocationsPerKey locations_per_key;
    for (int64_t block_key = 1; block_key <= 5; ++block_key) {
        keys.push_back(block_key);
        locations_per_key.push_back({MakeLocation("loc_" + std::to_string(block_key), MakeBackendUri(block_key, 3))});
    }

    ServeBatch(keys, locations_per_key);
    ASSERT_EQ(3u, trigger_->queue_.size());
    ASSERT_EQ(3u, GetAdmission()->marks.size());
    ASSERT_EQ(3u, GetAdmission()->pending.size());
    ASSERT_EQ(3u, CounterValue("replication.marked_total"));
    ASSERT_EQ(2u, CounterValue("replication.mark_dropped_total"));
}

// 队列满即丢弃：绝不阻塞读线程，也绝不越过容量上限。
TEST_F(ReplicationTriggerTest, TestQueueCapacityDropsWithoutBlocking) {
    ScopedEnv queue_capacity("kvcm.replication.queue_capacity", "2");
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    ASSERT_EQ(2, trigger_->queue_capacity_);

    for (int64_t block_key = 1; block_key <= 5; ++block_key) {
        Serve({block_key}, {MakeLocation("loc_" + std::to_string(block_key), MakeBackendUri(block_key, 3))});
    }
    ASSERT_EQ(2u, trigger_->queue_.size());
    ASSERT_EQ(2u, GetAdmission()->marks.size());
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
        Serve({block_key}, {MakeLocation("loc_" + std::to_string(block_key), MakeBackendUri(block_key, 3))});
    }
    ASSERT_EQ(2u, trigger_->queue_.size());
    ASSERT_EQ(2u, GetAdmission()->marks.size());
    ASSERT_EQ(3u, CounterValue("replication.mark_dropped_total"));
}

// 后端报 -1（排空但无法给出截止时间）时用「首次观察时刻 + 兜底宽限」推算截止时间。
TEST_F(ReplicationTriggerTest, TestUnknownDeadlineFallsBackToGrace) {
    ScopedEnv fallback_grace("kvcm.replication.fallback_grace_ms", "480000");
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    const int64_t before_ms = TimestampUtil::GetCurrentTimeMs();
    ASSERT_TRUE(MakeTrigger(true, -1) != nullptr);
    const int64_t after_ms = TimestampUtil::GetCurrentTimeMs();

    Serve({11}, {MakeLocation("loc_11", MakeBackendUri(11, 3))});
    ASSERT_EQ(1u, trigger_->queue_.size());
    const int64_t first_seen_ms = trigger_->GetSnapshot()->first_seen_ms.at(kStorage);
    ASSERT_GE(first_seen_ms, before_ms);
    ASSERT_LE(first_seen_ms, after_ms);
    ASSERT_EQ(first_seen_ms + 480000, trigger_->queue_.front().deadline_ms);
}

// 一个 location 的多 spec 可能落在不同节点：只要任一 spec 排空就复制，
// 截止时间取非零值的最小值——复制要读全部被搬迁的 spec，最早排空的节点先退出，窗口由它约束；
// 取 max 会放行「最早源已来不及读完」的复制（0 表示该 spec 所在节点未排空）。
TEST_F(ReplicationTriggerTest, TestDeadlineIsMinOverDrainingSpecs) {
    ScopedEnv min_remaining("kvcm.replication.min_remaining_ms", "1000");
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    draining_backend_->SetDeadlinePattern({now_ms + 9000, now_ms + 5000, now_ms + 7000});

    const auto location = MakeMultiSpecLocation("loc_12",
                                                {MakeBackendUri(12, 1), MakeBackendUri(12, 2), MakeBackendUri(12, 3)});
    Serve({12}, {location});
    ASSERT_EQ(1u, trigger_->queue_.size());
    ASSERT_EQ(now_ms + 5000, trigger_->queue_.front().deadline_ms);
    // 三个 spec 全部排空：搬迁集合就是整个 location，逐个拷全。
    const auto &task = trigger_->queue_.front();
    ASSERT_EQ(3u, task.src_specs.size());
    for (size_t i = 0; i < task.src_specs.size(); ++i) {
        EXPECT_EQ("TP" + std::to_string(i), task.src_specs[i].name());
        EXPECT_EQ(MakeBackendUri(12, static_cast<int>(i) + 1), task.src_specs[i].uri());
    }

    // 混合：0 哨兵（未排空）须被跳过，取非零最小值而非最大值；
    // 且只有排空的 spec 进入搬迁集合，健康 spec 留在源 location。
    draining_backend_->SetDeadlinePattern({0, now_ms + 7000, now_ms + 9000});
    Serve({14}, {MakeMultiSpecLocation("loc_14", {MakeBackendUri(14, 1), MakeBackendUri(14, 2), MakeBackendUri(14, 3)})});
    ASSERT_EQ(2u, trigger_->queue_.size());
    const auto &mixed = trigger_->queue_.back();
    ASSERT_EQ(now_ms + 7000, mixed.deadline_ms);
    ASSERT_EQ(2u, mixed.src_specs.size());
    EXPECT_EQ("TP1", mixed.src_specs[0].name());
    EXPECT_EQ(MakeBackendUri(14, 2), mixed.src_specs[0].uri());
    EXPECT_EQ("TP2", mixed.src_specs[1].name());
    EXPECT_EQ(MakeBackendUri(14, 3), mixed.src_specs[1].uri());

    // 全部 spec 都未排空时不复制。
    draining_backend_->SetDeadlinePattern({0, 0, 0});
    Serve({13}, {MakeMultiSpecLocation("loc_13", {MakeBackendUri(13, 1), MakeBackendUri(13, 2)})});
    ASSERT_EQ(2u, trigger_->queue_.size());
}

// 一个排空节点 + 两个健康节点：任务只持有那一个排空 spec。这是收窄的核心用例——
// 按整个 location 复制会把搬迁量放大到源持有量的数倍。
TEST_F(ReplicationTriggerTest, TestOnlyDrainingSpecsAreCopied) {
    ScopedEnv min_remaining("kvcm.replication.min_remaining_ms", "1000");
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    draining_backend_->SetDeadlinePattern({0, now_ms + 60000, 0});

    Serve({15},
          {MakeMultiSpecLocation("loc_15", {MakeBackendUri(15, 1), MakeBackendUri(15, 2), MakeBackendUri(15, 3)})});
    ASSERT_EQ(1u, trigger_->queue_.size());
    const auto &task = trigger_->queue_.front();
    ASSERT_EQ(now_ms + 60000, task.deadline_ms);
    ASSERT_EQ(1u, task.src_specs.size());
    EXPECT_EQ("TP1", task.src_specs[0].name());
    EXPECT_EQ(MakeBackendUri(15, 2), task.src_specs[0].uri());
    // 源快照的其余字段仍取自整个 location，完成校验与元数据继承依赖它们。
    EXPECT_EQ("loc_15", task.src_location_id);
    EXPECT_EQ(4321, task.src_create_time);
}

// 交换之后源 location 的 id 与分片个数都不变，只有被搬分片的 URI 换成健康节点。
// 去重键若继续粘性保留，同一排空窗口内第二个 provider 的搬迁会被永久抑制；那批 spec
// 随节点退出后，prune 会连源上其余健康分片一起删掉。因此新地址换入源之后必须释放去重键。
TEST_F(ReplicationTriggerTest, TestAdoptedSourceReleasesDedupForSecondDrainWave) {
    ScopedEnv min_remaining("kvcm.replication.min_remaining_ms", "1000");
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    trigger_->RegisterReplicaMarkReleaseCallback();
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();

    // 第一波：三个 spec 中只有 TP1 所在节点排空。
    draining_backend_->SetDeadlinePattern({0, now_ms + 60000, 0});
    Serve({16},
          {MakeMultiSpecLocation("loc_16", {MakeBackendUri(16, 1), MakeBackendUri(16, 2), MakeBackendUri(16, 3)})});
    ASSERT_EQ(1u, trigger_->queue_.size());
    ASSERT_EQ(1u, trigger_->queue_.front().src_specs.size());
    replication_capture_stub::g_results = {EC_OK};
    EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
    ASSERT_EQ(1u, GetAdmission()->marks.size()); // 受理：粘性保留
    ASSERT_TRUE(GetAdmission()->pending.empty());

    // 复制完成：TP1 的新地址换入源，源仍是完整的三个分片，id 与 create_time 不变。
    // 第二波：TP2 所在节点开始排空（按展平下标，pattern 的第三位非零）。
    std::vector<LocationSpec> adopted_specs;
    adopted_specs.emplace_back("TP0", MakeBackendUri(16, 1));
    adopted_specs.emplace_back("TP1", MakeBackendUri(16, 9));
    adopted_specs.emplace_back("TP2", MakeBackendUri(16, 3));
    auto adopted = std::make_shared<CacheLocation>(
        "loc_16", CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, adopted_specs.size(), adopted_specs);
    adopted->set_create_time(4321);
    draining_backend_->SetDeadlinePattern({0, 0, now_ms + 60000});

    // 键未释放前仍被抑制——这正是要修的缺口。
    Serve({16}, {adopted});
    ASSERT_TRUE(trigger_->queue_.empty());
    ASSERT_EQ(1u, GetAdmission()->marks.size());

    // 完成路径释放去重键后，同一次读即产生针对 TP2 的新任务。
    MigrationManager::CopyTaskContext adopted_ctx;
    adopted_ctx.instance_id = kInstance;
    adopted_ctx.block_key = 16;
    adopted_ctx.src_location_id = "loc_16";
    adopted_ctx.replica_generation = GetAdmission()->id;
    migration_manager_->NotifyReplicaMarkRelease(adopted_ctx);
    ASSERT_TRUE(GetAdmission()->marks.empty());
    Serve({16}, {adopted});
    ASSERT_EQ(1u, trigger_->queue_.size());
    const auto &second = trigger_->queue_.front();
    ASSERT_EQ(1u, second.src_specs.size());
    EXPECT_EQ("TP2", second.src_specs[0].name());
    EXPECT_EQ(MakeBackendUri(16, 3), second.src_specs[0].uri());
}

// spec 零拷贝快路径：后端支持按 spec 查截止时间时，一次 URI 重组都不做，
// 且区间必须按展平后的 spec 下标切分——loc_a 占 [0,1)，loc_b 占 [1,4)。
// 若区间按候选各自从 0 起算，loc_b 会错取到 loc_a 的 700000。
TEST_F(ReplicationTriggerTest, TestSpecsFastPathAvoidsUriRecomposition) {
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    draining_backend_->SetSupportsSpecs(true);
    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    draining_backend_->SetDeadlinePattern({now_ms + 700000, 0, now_ms + 800000, now_ms + 900000});

    LocationsPerKey locations_per_key;
    locations_per_key.push_back({MakeLocation("loc_91_a", MakeBackendUri(91, 1)),
                                 MakeMultiSpecLocation("loc_91_b",
                                                       {MakeBackendUri(91, 2),
                                                        MakeBackendUri(91, 3),
                                                        MakeBackendUri(91, 4)})});
    ServeBatch({91}, locations_per_key);

    ASSERT_EQ(2u, trigger_->queue_.size());
    // 两个候选同属一个 storage：只发一次批量 spec 查询，且完全不碰 URI 路径。
    ASSERT_EQ(1, draining_backend_->specs_deadline_call_count());
    ASSERT_EQ(2u, draining_backend_->last_specs_input_count());
    ASSERT_EQ(0, draining_backend_->deadline_call_count());
    ASSERT_EQ("loc_91_a", trigger_->queue_[0].src_location_id);
    ASSERT_EQ(now_ms + 700000, trigger_->queue_[0].deadline_ms);
    ASSERT_EQ(1u, trigger_->queue_[0].src_specs.size());
    ASSERT_EQ("loc_91_b", trigger_->queue_[1].src_location_id);
    // 0 哨兵（未排空）跳过，取非零最小值；loc_91_b 的 spec 0 健康，只搬 spec 1、2。
    ASSERT_EQ(now_ms + 800000, trigger_->queue_[1].deadline_ms);
    ASSERT_EQ(2u, trigger_->queue_[1].src_specs.size());
    EXPECT_EQ("TP1", trigger_->queue_[1].src_specs[0].name());
    EXPECT_EQ("TP2", trigger_->queue_[1].src_specs[1].name());
}

// 快路径下 -1（排空但截止时间未知）同样用「首次观察时刻 + 兜底宽限」推算。
TEST_F(ReplicationTriggerTest, TestSpecsFastPathUnknownDeadlineFallsBackToGrace) {
    ScopedEnv fallback_grace("kvcm.replication.fallback_grace_ms", "480000");
    ASSERT_TRUE(MakeTrigger(true, -1) != nullptr);
    draining_backend_->SetSupportsSpecs(true);

    Serve({92}, {MakeLocation("loc_92", MakeBackendUri(92, 3))});
    ASSERT_EQ(1u, trigger_->queue_.size());
    const int64_t first_seen_ms = trigger_->GetSnapshot()->first_seen_ms.at(kStorage);
    ASSERT_EQ(first_seen_ms + 480000, trigger_->queue_.front().deadline_ms);
    ASSERT_EQ(1, draining_backend_->specs_deadline_call_count());
    ASSERT_EQ(0, draining_backend_->deadline_call_count());
}

// 快路径全 0（候选都落在健康节点）：不打标，也不因「没有排空」而退回 URI 路径。
TEST_F(ReplicationTriggerTest, TestSpecsFastPathHealthySpecsDoNotMark) {
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    draining_backend_->SetSupportsSpecs(true);

    Serve({93}, {MakeMultiSpecLocation("loc_93", {MakeBackendUri(93, 1), MakeBackendUri(93, 2)})});
    ASSERT_TRUE(trigger_->queue_.empty());
    ASSERT_TRUE(GetAdmission()->marks.empty());
    ASSERT_EQ(1, draining_backend_->specs_deadline_call_count());
    ASSERT_EQ(0, draining_backend_->deadline_call_count());
}

// spec 结果长度与展平的 spec 数不符：下标对不上，退回 URI 路径而不是按下标硬读。
TEST_F(ReplicationTriggerTest, TestSpecsShapeMismatchFallsBackToUriPath) {
    const int64_t deadline_ms = TimestampUtil::GetCurrentTimeMs() + 600000;
    ASSERT_TRUE(MakeTrigger(true, deadline_ms) != nullptr);
    draining_backend_->SetSupportsSpecs(true);
    draining_backend_->SetSpecsShortResult(true);

    Serve({94}, {MakeMultiSpecLocation("loc_94", {MakeBackendUri(94, 1), MakeBackendUri(94, 2)})});
    ASSERT_EQ(1u, trigger_->queue_.size());
    ASSERT_EQ(deadline_ms, trigger_->queue_.front().deadline_ms);
    ASSERT_EQ(2u, trigger_->queue_.front().src_specs.size());
    ASSERT_EQ(1, draining_backend_->specs_deadline_call_count());
    ASSERT_EQ(1, draining_backend_->deadline_call_count());
}

// 后端不支持 spec 查询时行为不变：仍走 URI 路径，且不发起 spec 查询。
TEST_F(ReplicationTriggerTest, TestSpecsUnsupportedKeepsUriPath) {
    const int64_t deadline_ms = TimestampUtil::GetCurrentTimeMs() + 600000;
    ASSERT_TRUE(MakeTrigger(true, deadline_ms) != nullptr);
    ASSERT_FALSE(draining_backend_->SupportsGetDrainingDeadlineMsSpecs());

    Serve({95}, {MakeLocation("loc_95", MakeBackendUri(95, 3))});
    ASSERT_EQ(1u, trigger_->queue_.size());
    ASSERT_EQ(deadline_ms, trigger_->queue_.front().deadline_ms);
    ASSERT_EQ(0, draining_backend_->specs_deadline_call_count());
    ASSERT_EQ(1, draining_backend_->deadline_call_count());
}

// DataStorageManager 透传：未注册 storage 返回 false / 空（调用方据此回退）；
// 已注册且支持时按 spec 展平返回，而不是按 location 返回一个值。
TEST_F(ReplicationTriggerTest, TestSpecsDeadlineManagerPassThrough) {
    const auto location = MakeMultiSpecLocation("loc_96", {MakeBackendUri(96, 1), MakeBackendUri(96, 2)});
    const std::vector<const LocationSpecStorage *> storages{location->spec_storage()};
    ASSERT_FALSE(data_storage_manager_->SupportsGetDrainingDeadlineMsSpecs("absent_storage"));
    ASSERT_TRUE(data_storage_manager_->GetDrainingDeadlineMsSpecs("absent_storage", storages).empty());
    ASSERT_FALSE(data_storage_manager_->SupportsGetDrainingDeadlineMsSpecs(kStorage));

    draining_backend_->SetSupportsSpecs(true);
    draining_backend_->SetDeadlineMs(1234);
    ASSERT_TRUE(data_storage_manager_->SupportsGetDrainingDeadlineMsSpecs(kStorage));
    const auto deadlines = data_storage_manager_->GetDrainingDeadlineMsSpecs(kStorage, storages);
    ASSERT_EQ(2u, deadlines.size());
    EXPECT_EQ(1234, deadlines[0]);
    EXPECT_EQ(1234, deadlines[1]);
}

// 剩余窗口不足 min_remaining：打标阶段就拦截，不入队、不建任务、不留去重键，
// 避免排空末段每次读都「深拷贝→入队→丢弃」自旋。
TEST_F(ReplicationTriggerTest, TestWindowPreCheckSkipsBeforeEnqueue) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 1000) != nullptr);
    Serve({12}, {MakeLocation("loc_12", MakeBackendUri(12, 3))});
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_TRUE(GetAdmission()->marks.empty());
}

// GetCacheLocationsByBackend 是独立的读入口：它的钩子同样要把落在排空节点上的
// SERVING 副本打标，并组装出源与目标同 storage 的复制请求。
TEST_F(ReplicationTriggerTest, TestBatchHookMarksDrainingLocation) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);

    LocationsPerKey locations_per_key;
    auto source = std::make_shared<CacheLocation>(*MakeLocation("loc_51", MakeBackendUri(51, 3)));
    source->set_allocation_session_id("writer-51");
    locations_per_key.push_back({source});
    ServeBatch({51}, locations_per_key);
    ASSERT_EQ(1u, trigger_->queue_.size());
    EXPECT_EQ("writer-51", trigger_->queue_.front().allocation_session_id);
    ASSERT_EQ(1u, GetAdmission()->marks.size());

    std::vector<ReplicationTrigger::ReplicationTask> batch;
    batch.push_back(std::move(trigger_->queue_.front()));
    trigger_->queue_.pop_front();
    trigger_->SubmitBatch(std::move(batch));

    ASSERT_EQ(1, replication_capture_stub::g_calls);
    ASSERT_EQ(1u, replication_capture_stub::g_requests.size());
    const auto &request = replication_capture_stub::g_requests.front();
    ASSERT_EQ(std::string(kInstance), request.instance_id);
    ASSERT_EQ(51, request.block_key);
    ASSERT_EQ("loc_51", request.src_location_id);
    EXPECT_EQ("writer-51", request.allocation_session_id);
    ASSERT_EQ(std::string(kStorage), request.src_storage_name);
    // 加副本而非迁移：源与目标是同一个已注册 storage。
    ASSERT_EQ(request.src_storage_name, request.dst_storage_name);
    ASSERT_TRUE(request.is_replica_request);
}

// 一个 key 可以有多个源 location，各持不相交 spec（"_merged" 场景）：按
// (instance_id, block_key, src_location_id) 去重，每个源 location 各入队一个任务，
// 不能只留第一个而丢掉其余行的 spec；重复读同一组源不再新增。
TEST_F(ReplicationTriggerTest, TestBatchHookDeduplicatesPerSourceLocation) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);

    CacheLocationVector candidates;
    candidates.push_back(MakeLocation("loc_61_a", MakeBackendUri(61, 1)));
    candidates.push_back(MakeLocation("loc_61_b", MakeBackendUri(61, 2)));
    candidates.push_back(nullptr);
    candidates.push_back(MakeLocation("loc_61_c", MakeBackendUri(61, 3)));
    LocationsPerKey locations_per_key;
    locations_per_key.push_back(std::move(candidates));
    ServeBatch({61}, locations_per_key);

    // 三个不同源 location 各入队一个任务（nullptr 跳过）。
    ASSERT_EQ(3u, trigger_->queue_.size());
    ASSERT_EQ(3u, GetAdmission()->marks.size());
    ASSERT_EQ(3u, CounterValue("replication.marked_total"));
    ASSERT_EQ(0u, CounterValue("replication.mark_dropped_total"));
    // 三个候选同属一个 storage，因此仍然只发一次批量 deadline 查询。
    ASSERT_EQ(1, draining_backend_->deadline_call_count());

    // 重复读同一组源：按源 location 去重，不再新增任务。
    ServeBatch({61}, locations_per_key);
    ASSERT_EQ(3u, trigger_->queue_.size());
    ASSERT_EQ(3u, GetAdmission()->marks.size());
    ASSERT_EQ(3u, CounterValue("replication.marked_total"));
}

// 候选全部落在健康节点上不打标；空指针与非 SERVING / 空 id / 空 spec 一律跳过，
// 且都不触发 deadline 查询。
TEST_F(ReplicationTriggerTest, TestBatchHookSkipsHealthyAndNullLocations) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);

    const std::string other_uri = "dummy://" + std::string(kOtherStorage) + "/71?size=1024&node_id=3";
    LocationsPerKey healthy;
    healthy.push_back({MakeLocation("loc_71", other_uri), nullptr});
    healthy.push_back({});
    ServeBatch({71, 72}, healthy);
    ASSERT_TRUE(trigger_->queue_.empty());
    ASSERT_EQ(0u, CounterValue("replication.marked_total"));
    ASSERT_EQ(0, draining_backend_->deadline_call_count());

    LocationsPerKey ineligible;
    ineligible.push_back({nullptr,
                          MakeLocation("", MakeBackendUri(73, 3)),
                          MakeLocation("loc_73_a", MakeBackendUri(73, 3), CLS_WRITING),
                          MakeLocation("loc_73_b", "")});
    ServeBatch({73}, ineligible);
    ASSERT_TRUE(trigger_->queue_.empty());
    ASSERT_TRUE(GetAdmission()->marks.empty());
    ASSERT_EQ(0, draining_backend_->deadline_call_count());

    // query_keys 比 locations_per_key 长时只处理对齐部分，不得越界。
    ServeBatch({75, 76}, ineligible);
    ASSERT_TRUE(trigger_->queue_.empty());
}

// 常态代价保证的行为代理：没有 storage 排空时，快照判定即返回，既不入队也不查询。
// （真正的「零堆分配」由公有入口把 served 的构造放在快照判定之后这一结构保证。）
TEST_F(ReplicationTriggerTest, TestBatchHookNoopWithoutDrainingStorage) {
    ASSERT_TRUE(MakeTrigger(false, 0) != nullptr);
    ASSERT_TRUE(trigger_->IsRunning());
    ASSERT_TRUE(trigger_->GetSnapshot()->first_seen_ms.empty());

    LocationsPerKey locations_per_key;
    locations_per_key.push_back({MakeLocation("loc_81", MakeBackendUri(81, 3))});
    ServeBatch({81}, locations_per_key);

    ASSERT_TRUE(trigger_->queue_.empty());
    ASSERT_TRUE(GetAdmission()->marks.empty());
    ASSERT_EQ(0u, CounterValue("replication.marked_total"));
    ASSERT_EQ(0, draining_backend_->deadline_call_count());
}

// 读热路径收集开关：未运行或无排空时为 false（查询链路据此零开销跳过收集），
// 运行中且确有排空时为 true；排空结束或 Stop 后回到 false。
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

// 排空快照变空即窗口结束：去重键与排队任务一起清掉。
TEST_F(ReplicationTriggerTest, TestEmptySnapshotClearsMarksAndQueue) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    for (int64_t block_key = 1; block_key <= 3; ++block_key) {
        Serve({block_key}, {MakeLocation("loc_" + std::to_string(block_key), MakeBackendUri(block_key, 3))});
    }
    ASSERT_EQ(3u, trigger_->queue_.size());
    ASSERT_EQ(3u, GetAdmission()->marks.size());

    draining_backend_->SetDraining(false);
    trigger_->RefreshDrainingSnapshot();
    ASSERT_TRUE(trigger_->GetSnapshot()->first_seen_ms.empty());
    ASSERT_TRUE(trigger_->queue_.empty());
    ASSERT_TRUE(GetAdmission()->marks.empty());

    // 窗口重开后同一个 block 可以重新被标记。
    draining_backend_->SetDraining(true);
    trigger_->RefreshDrainingSnapshot();
    ASSERT_EQ(1u, trigger_->GetSnapshot()->first_seen_ms.size());
    Serve({1}, {MakeLocation("loc_1", MakeBackendUri(1, 3))});
    ASSERT_EQ(1u, trigger_->queue_.size());
}

// 窗口不足的任务必须在任何分配之前被丢弃；去重键保留（粘性）——窗口只会更短，
// 清键会让排空末段每次读都重入队再丢弃。排空结束后统一轮换。
TEST_F(ReplicationTriggerTest, TestWindowCutoffDropsBeforeSubmission) {
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);

    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    // min_remaining_ms 默认 10000：deadline 差 1ms 即判窗口不足。
    std::vector<ReplicationTrigger::ReplicationTask> batch;
    batch.push_back(MakeTask(21, now_ms + trigger_->min_remaining_ms_ - 1));
    GetAdmission()->marks.insert(ReplicationTrigger::DedupKey{kInstance, 21, "loc_21"});
    trigger_->SubmitBatch(std::move(batch));

    ASSERT_EQ(0, replication_capture_stub::g_calls);
    ASSERT_EQ(1u, CounterValue("replication.window_expired_total"));
    ASSERT_EQ(1u, GetAdmission()->marks.size());
    ASSERT_EQ(1u, GetAdmission()->marks.count(ReplicationTrigger::DedupKey{kInstance, 21, "loc_21"}));
}

// 边界另一侧：窗口刚好够（+1ms）就必须提交，不得误丢。
TEST_F(ReplicationTriggerTest, TestWindowBoundarySubmits) {
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);

    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    std::vector<ReplicationTrigger::ReplicationTask> batch;
    batch.push_back(MakeTask(22, now_ms + trigger_->min_remaining_ms_ + 1));
    GetAdmission()->marks.insert(ReplicationTrigger::DedupKey{kInstance, 22, "loc_22"});
    trigger_->SubmitBatch(std::move(batch));

    ASSERT_EQ(1, replication_capture_stub::g_calls);
    ASSERT_EQ(0u, CounterValue("replication.window_expired_total"));
    // EC_OK 是成功态：去重键粘性保留，避免热块每次读都重新占用一次提交准入。
    ASSERT_EQ(1u, GetAdmission()->marks.size());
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

    ASSERT_EQ(1, replication_capture_stub::g_calls);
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

// 提交非成功态（终态失败 / 背压 / EC_EXIST）都清去重键让后续读可重试；EC_OK 受理才粘性保留。
// EC_EXIST 说明同块有活跃任务但本源未被受理，同样释放，避免本源 spec 随节点退出丢失。
TEST_F(ReplicationTriggerTest, TestDedupLifecycleFollowsSubmissionResult) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    Serve({41}, {MakeLocation("loc_41", MakeBackendUri(41, 3))});
    replication_capture_stub::g_results = {EC_ERROR};
    EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
    EXPECT_TRUE(GetAdmission()->marks.empty());
    EXPECT_TRUE(GetAdmission()->pending.empty());

    Serve({42}, {MakeLocation("loc_42", MakeBackendUri(42, 3))});
    replication_capture_stub::g_results = {EC_OUT_OF_LIMIT};
    EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
    EXPECT_TRUE(GetAdmission()->marks.empty());
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_TRUE(trigger_->delayed_retries_.empty());
    EXPECT_TRUE(GetAdmission()->pending.empty());

    Serve({42}, {MakeLocation("loc_42", MakeBackendUri(42, 3))});
    replication_capture_stub::g_results = {EC_OK};
    EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
    EXPECT_TRUE(GetAdmission()->pending.empty());
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_EQ(1u, GetAdmission()->marks.size());
    Serve({42}, {MakeLocation("loc_42", MakeBackendUri(42, 3))});
    EXPECT_TRUE(trigger_->queue_.empty()); // Repeated read of the same source stays deduplicated.
}

TEST_F(ReplicationTriggerTest, TestRetryExpiresWithoutAnotherRead) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Serve({7}, {MakeLocation("n0", MakeBackendUri(7, 3))});
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    replication_capture_stub::g_results = {EC_EXIST};
    EXPECT_TRUE(trigger_->SubmitBatch(TakeQueuedBatch()));
    ASSERT_EQ(1u, trigger_->delayed_retries_.size());
    trigger_->delayed_retries_.begin()->second.deadline_ms =
        TimestampUtil::GetCurrentTimeMs() + trigger_->min_remaining_ms_ - 1;
    EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
    EXPECT_EQ(1, replication_capture_stub::g_calls);
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_TRUE(GetAdmission()->pending.empty());
    EXPECT_EQ(1u, GetAdmission()->marks.size());
    EXPECT_EQ(1u, CounterValue("replication.window_expired_total"));
}

TEST_F(ReplicationTriggerTest, TestBusySourceRetriesWithoutAnotherRead) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    Serve({44, 44}, {MakeLocation("a", MakeBackendUri(44, 3)), MakeLocation("b", MakeBackendUri(45, 3))});
    replication_capture_stub::g_results = {EC_OK, EC_EXIST};
    EXPECT_TRUE(trigger_->SubmitBatch(TakeQueuedBatch()));
    ASSERT_EQ(1u, trigger_->delayed_retries_.size());
    const auto due = trigger_->delayed_retries_.begin()->first;
    EXPECT_EQ("b", trigger_->delayed_retries_.begin()->second.src_location_id);
    EXPECT_TRUE(TakeQueuedBatch(due - std::chrono::milliseconds(1)).empty());
    replication_capture_stub::g_results = {EC_OK};
    EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
    EXPECT_TRUE(GetAdmission()->pending.empty());
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_EQ(2u, GetAdmission()->marks.size());
}

TEST_F(ReplicationTriggerTest, DueRetriesJoinBackloggedQueueInBoundedBatches) {
    const ScopedEnv batch_size("kvcm.replication.batch_size", "2");
    const auto deadline_ms = TimestampUtil::GetCurrentTimeMs() + 600000;
    ASSERT_NE(nullptr, MakeTrigger(true, deadline_ms));
    const auto now = std::chrono::steady_clock::time_point{};
    for (int64_t key : {1, 2, 3}) {
        trigger_->queue_.push_back(MakeTask(key, deadline_ms));
    }
    for (int64_t key : {4, 5, 6}) {
        trigger_->delayed_retries_.emplace(now, MakeTask(key, deadline_ms));
    }
    trigger_->delayed_retries_.emplace(now + std::chrono::milliseconds(1), MakeTask(7, deadline_ms));

    trigger_->PromoteReadyRetriesLocked(now);
    ASSERT_EQ(5u, trigger_->queue_.size());
    EXPECT_EQ(1, trigger_->queue_.front().block_key);
    EXPECT_EQ(4, trigger_->queue_[3].block_key);
    EXPECT_EQ(5, trigger_->queue_.back().block_key);
    ASSERT_EQ(2u, trigger_->delayed_retries_.size());
    EXPECT_EQ(6, trigger_->delayed_retries_.begin()->second.block_key);

    trigger_->PromoteReadyRetriesLocked(now);
    ASSERT_EQ(6u, trigger_->queue_.size());
    EXPECT_EQ(6, trigger_->queue_.back().block_key);
    ASSERT_EQ(1u, trigger_->delayed_retries_.size());
    EXPECT_EQ(7, trigger_->delayed_retries_.begin()->second.block_key);
}

TEST_F(ReplicationTriggerTest, BusyRetriesAreCapped) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    replication_capture_stub::g_results = {EC_EXIST};
    Serve({7}, {MakeLocation("n0", MakeBackendUri(7, 3))});
    for (uint32_t retry = 1; retry <= 5; ++retry) {
        ASSERT_TRUE(trigger_->SubmitBatch(TakeQueuedBatch()));
        ASSERT_EQ(1u, trigger_->delayed_retries_.size());
        EXPECT_EQ(retry, trigger_->delayed_retries_.begin()->second.retry_count);
        EXPECT_EQ(1u, GetAdmission()->pending.size());
    }
    EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
    EXPECT_EQ(6, replication_capture_stub::g_calls);
    EXPECT_TRUE(trigger_->delayed_retries_.empty());
    EXPECT_TRUE(GetAdmission()->pending.empty());
}

// 受理后异步终态失败/取消须经回调释放去重键：SubmitReplicaBatch 返回 EC_OK 只代表受理，
// 拷贝随后失败时若不清去重键，排空窗口内的后续读会被永久抑制、块拿不到副本。
// 去重粒度到源 location：同一 block 的不同源各持不相交 spec，回调只清对应那一个。
TEST_F(ReplicationTriggerTest, TestAsyncReplicaFailureReleasesDedup) {
    ASSERT_TRUE(MakeTrigger(true, 0) != nullptr);
    trigger_->RegisterReplicaMarkReleaseCallback();
    GetAdmission()->marks.insert(ReplicationTrigger::DedupKey{kInstance, 61, "loc_61_a"});
    GetAdmission()->marks.insert(ReplicationTrigger::DedupKey{kInstance, 61, "loc_61_b"});
    ASSERT_EQ(2u, GetAdmission()->marks.size());

    // 受理后终态失败：只释放对应源 location 的去重键，另一个源保留。
    MigrationManager::CopyTaskContext failed;
    failed.instance_id = kInstance;
    failed.block_key = 61;
    failed.src_location_id = "loc_61_a";
    failed.replica_generation = GetAdmission()->id;
    migration_manager_->NotifyReplicaMarkRelease(failed);
    ASSERT_EQ(1u, GetAdmission()->marks.size());
    ASSERT_EQ(0u, GetAdmission()->marks.count(ReplicationTrigger::DedupKey{kInstance, 61, "loc_61_a"}));
    ASSERT_EQ(1u, GetAdmission()->marks.count(ReplicationTrigger::DedupKey{kInstance, 61, "loc_61_b"}));

    // Stop 注销回调并清空去重表：此后终态失败不再触碰去重表（weak_ptr 亦防回调已析构的 trigger）。
    trigger_->Stop();
    GetAdmission()->marks.insert(ReplicationTrigger::DedupKey{kInstance, 62, "loc_62"});
    failed.block_key = 62;
    failed.src_location_id = "loc_62";
    failed.replica_generation = GetAdmission()->id;
    migration_manager_->NotifyReplicaMarkRelease(failed);
    ASSERT_EQ(1u, GetAdmission()->marks.size());
    ASSERT_EQ(1u, GetAdmission()->marks.count(ReplicationTrigger::DedupKey{kInstance, 62, "loc_62"}));
}

// 回调 wiring 经 Start() 建立，并走真实终态收尾路径 FinishCopyTaskAsFailed 验证：
// 受理后失败释放去重键；受理前拒绝（record_completion=false）与「副本已存在」
// （promotion_sync_unconfirmed，notify_replica_failure=false）都不释放，保持粘性。
TEST_F(ReplicationTriggerTest, TestReplicaMarkReleaseCallbackThroughStartAndRealFailure) {
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    draining_backend_->SetDraining(true);
    draining_backend_->SetDeadlineMs(TimestampUtil::GetCurrentTimeMs() + 600000);
    trigger_ = std::make_shared<ReplicationTrigger>(migration_manager_, data_storage_manager_, metrics_registry_);
    trigger_->Start(); // Start 内部注册去重键释放回调
    ASSERT_TRUE(trigger_->IsRunning());

    MigrationManager::CopyTaskContext ctx;
    ctx.instance_id = kInstance;
    ctx.block_key = 71;
    ctx.src_location_id = "loc_71";
    ctx.is_replica_request = true;
    ctx.replica_generation = GetAdmission()->id;
    const ReplicationTrigger::DedupKey key{kInstance, 71, "loc_71"};

    // 真实受理后失败：经 Start 注册的回调释放去重键。
    GetAdmission()->marks.insert(key);
    migration_manager_->FinishCopyTaskAsFailed(ctx, "copy_failed", /*record_completion=*/true);
    ASSERT_EQ(0u, GetAdmission()->marks.count(key));

    // 受理前拒绝（record_completion=false）：不是终态，不通知，去重键保留。
    GetAdmission()->marks.insert(key);
    migration_manager_->FinishCopyTaskAsFailed(ctx, "rejected_before_acceptance", /*record_completion=*/false);
    ASSERT_EQ(1u, GetAdmission()->marks.count(key));

    // 副本已存在（promotion_sync_unconfirmed）：notify_replica_failure=false，保持粘性，
    // 否则会反复重复复制。本 ctx 无 moved_specs，走旧 CAS 提升路径，成功终态同样不通知；
    // 采纳新地址的成功终态由 TestAdoptedSourceReleasesDedupForSecondDrainWave 覆盖。
    migration_manager_->FinishCopyTaskAsFailed(
        ctx, "promotion_sync_unconfirmed", /*record_completion=*/true, /*notify_replica_failure=*/false);
    ASSERT_EQ(1u, GetAdmission()->marks.count(key));

    trigger_->Stop();
}

// Start/Stop 幂等，且 Stop 会 join 掉 worker 与快照线程。
TEST_F(ReplicationTriggerTest, TestRetryReservationCannotBeStolenByNewReads) {
    ScopedEnv capacity("kvcm.replication.queue_capacity", "1");
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Serve({7}, {MakeLocation("n0", MakeBackendUri(7, 3))});
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    replication_capture_stub::g_handler = [this](const auto &requests) {
        EXPECT_TRUE(trigger_->queue_.empty()); // The original task is in flight.
        Serve({8}, {MakeLocation("other", MakeBackendUri(8, 3))});
        EXPECT_TRUE(trigger_->queue_.empty()); // Capacity includes the in-flight reservation.
        return std::vector<ErrorCode>(requests.size(), EC_EXIST);
    };
    EXPECT_TRUE(trigger_->SubmitBatch(TakeQueuedBatch()));
    ASSERT_EQ(1u, trigger_->delayed_retries_.size());
    EXPECT_EQ(7, trigger_->delayed_retries_.begin()->second.block_key);
    EXPECT_EQ(1u, CounterValue("replication.mark_dropped_total"));
}

TEST_F(ReplicationTriggerTest, TestClearedBatchCannotRetryOrEraseNewGeneration) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    for (const auto result : {EC_EXIST, EC_ERROR, EC_OK}) {
        trigger_->ResetDrainingState();
        trigger_->RefreshDrainingSnapshot();
        Serve({7}, {MakeLocation("n0", MakeBackendUri(7, 3))});
        replication_capture_stub::g_handler = [this, result](const auto &requests) {
            trigger_->ResetDrainingState();
            trigger_->RefreshDrainingSnapshot();
            Serve({7}, {MakeLocation("n0", MakeBackendUri(7, 3))});
            return std::vector<ErrorCode>(requests.size(), result);
        };
        EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
        EXPECT_EQ(1u, trigger_->queue_.size());
        EXPECT_EQ(1u, GetAdmission()->pending.size());
        EXPECT_EQ(1u, GetAdmission()->marks.size());
        EXPECT_EQ(0, trigger_->queue_.front().retry_count);
    }
}

TEST_F(ReplicationTriggerTest, TestResetIsolatesOutstandingReservations) {
    ScopedEnv queue_capacity("kvcm.replication.queue_capacity", "2");
    ScopedEnv mark_capacity("kvcm.replication.mark_dedup_capacity", "2");
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    const auto old_snapshot = trigger_->GetSnapshot();
    const auto &old = old_snapshot->admission;
    ASSERT_EQ(2u, old->pending.Reserve(2, 2));
    ASSERT_EQ(2u, old->marks.Reserve(2, 2));

    draining_backend_->SetDraining(false);
    trigger_->RefreshDrainingSnapshot();
    draining_backend_->SetDraining(true);
    trigger_->RefreshDrainingSnapshot();
    const auto current = GetAdmission();
    ASSERT_NE(old->id, current->id);
    EXPECT_TRUE(current->pending.empty());
    EXPECT_TRUE(current->marks.empty());
    EXPECT_EQ(2u, old->pending.size());
    EXPECT_EQ(2u, old->marks.size());

    const auto loc = MakeLocation("loc_7", MakeBackendUri(7, 3));
    trigger_->MarkServedLocations(kInstance, *old_snapshot, {{7, loc.get()}}, "retired_read");
    EXPECT_TRUE(trigger_->queue_.empty());

    Serve({7}, {loc});
    old->pending.Release(2);
    old->marks.Release(2);
    EXPECT_TRUE(old->pending.empty());
    EXPECT_TRUE(old->marks.empty());
    EXPECT_EQ(1u, current->pending.size());
    EXPECT_EQ(1u, current->marks.size());

    Serve({8, 9}, {MakeLocation("loc_8", MakeBackendUri(8, 3)), MakeLocation("loc_9", MakeBackendUri(9, 3))});
    EXPECT_EQ(2u, trigger_->queue_.size());
    EXPECT_EQ(2u, current->pending.size());
    EXPECT_EQ(2u, current->marks.size());
    EXPECT_EQ(1u, CounterValue("replication.mark_dropped_total"));
}

TEST_F(ReplicationTriggerTest, TestLateFailureCannotEraseNewGenerationMark) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    trigger_->RegisterReplicaMarkReleaseCallback();
    trigger_->ResetDrainingState();
    trigger_->RefreshDrainingSnapshot();

    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), replication_capture_stub::SubmitReplicaBatch_stub);
    const auto loc = MakeLocation("loc_7", MakeBackendUri(7, 3));
    Serve({7}, {loc});
    EXPECT_FALSE(trigger_->SubmitBatch(TakeQueuedBatch()));
    ASSERT_EQ(1u, replication_capture_stub::g_requests.size());
    const auto &request = replication_capture_stub::g_requests.front();
    ASSERT_EQ(GetAdmission()->id, request.replica_generation);

    MigrationManager::CopyTaskContext failed;
    failed.instance_id = request.instance_id;
    failed.block_key = request.block_key;
    failed.src_location_id = request.src_location_id;
    failed.replica_generation = request.replica_generation;
    failed.is_replica_request = true;

    trigger_->ResetDrainingState();
    trigger_->RefreshDrainingSnapshot();
    Serve({7}, {loc});
    const auto current = GetAdmission();
    ASSERT_NE(failed.replica_generation, current->id);
    migration_manager_->NotifyReplicaMarkRelease(failed);
    EXPECT_EQ(1u, current->marks.size());
    EXPECT_EQ(1u, current->pending.size());

    failed.replica_generation = current->id;
    migration_manager_->NotifyReplicaMarkRelease(failed);
    EXPECT_TRUE(current->marks.empty());
    EXPECT_EQ(1u, current->pending.size());
}

TEST_F(ReplicationTriggerTest, TestFailureCallbackDuringAdmissionDoesNotLoseRetryReservation) {
    ASSERT_TRUE(MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000) != nullptr);
    Serve({7}, {MakeLocation("n0", MakeBackendUri(7, 3))});
    auto batch = TakeQueuedBatch();
    trigger_->EraseDedup(kInstance, 7, "n0", batch.front().generation);
    Serve({7}, {MakeLocation("n0", MakeBackendUri(7, 3))});
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_EQ(1u, GetAdmission()->pending.size());
    trigger_->FinishTask(*GetAdmission(), batch.front(), true);
    Serve({7}, {MakeLocation("n0", MakeBackendUri(7, 3))});
    EXPECT_EQ(1u, trigger_->queue_.size());
    EXPECT_EQ(1u, GetAdmission()->pending.size());
}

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
    trigger_->OnCacheLocationsServed(kInstance, {1}, {MakeLocation("loc_1", MakeBackendUri(1, 3))}, "trace");
    ServeBatch({1}, {{MakeLocation("loc_1", MakeBackendUri(1, 3))}});
    ASSERT_TRUE(trigger_->queue_.empty());
}

// 越界配置落回默认值，而不是被夹到边界上。
TEST_F(ReplicationTriggerTest, TestOutOfRangeConfigFallsBackToDefault) {
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    ScopedEnv concurrency("kvcm.replication.max_concurrency", "257");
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

TEST_F(ReplicationTriggerTest, ParallelPreparationMakesProgressAndStopJoinsEverySubmission) {
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    ScopedEnv workers("kvcm.replication.prepare_workers", "2");
    ScopedEnv batch("kvcm.replication.batch_size", "1");
    MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000);
    Serve({1, 2}, {MakeLocation("one", MakeBackendUri(1, 3)), MakeLocation("two", MakeBackendUri(2, 3))});
    trigger_->running_.store(false, std::memory_order_release);
    concurrent_prepare_stub::State state;
    concurrent_prepare_stub::state = &state;
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), concurrent_prepare_stub::Submit);
    trigger_->Start();
    {
        std::unique_lock<std::mutex> lock(state.mutex);
        EXPECT_TRUE(state.cv.wait_for(lock, std::chrono::seconds(2), [&] { return state.entered == 2; }));
    }
    std::promise<void> stopped;
    auto completion = stopped.get_future();
    std::thread stopper([&] {
        trigger_->Stop();
        stopped.set_value();
    });
    EXPECT_EQ(completion.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.release = true;
    }
    state.cv.notify_all();
    EXPECT_EQ(completion.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    stopper.join();
    concurrent_prepare_stub::state = nullptr;
    std::sort(state.keys.begin(), state.keys.end());
    EXPECT_EQ(state.keys, (std::vector<int64_t>{1, 2}));
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_FALSE(trigger_->IsRunning());
}

TEST_F(ReplicationTriggerTest, EightPreparationWorkersMakeProgressAndStopJoinsEverySubmission) {
    ScopedEnv enabled("kvcm.replication.enabled", "true");
    ScopedEnv workers("kvcm.replication.prepare_workers", "8");
    ScopedEnv batch("kvcm.replication.batch_size", "1");
    MakeTrigger(true, TimestampUtil::GetCurrentTimeMs() + 600000);
    KeyVector keys;
    CacheLocationVector locations;
    for (int64_t key = 1; key <= 8; ++key) {
        keys.push_back(key);
        locations.push_back(MakeLocation(std::to_string(key), MakeBackendUri(key, 3)));
    }
    Serve(keys, locations);
    trigger_->running_.store(false, std::memory_order_release);
    concurrent_prepare_stub::State state;
    concurrent_prepare_stub::state = &state;
    Stub stub;
    stub.set(ADDR(MigrationManager, SubmitReplicaBatch), concurrent_prepare_stub::Submit);
    trigger_->Start();
    {
        std::unique_lock<std::mutex> lock(state.mutex);
        EXPECT_TRUE(state.cv.wait_for(lock, std::chrono::seconds(2), [&] { return state.entered == 8; }));
    }
    std::promise<void> stopped;
    auto completion = stopped.get_future();
    std::thread stopper([&] {
        trigger_->Stop();
        stopped.set_value();
    });
    EXPECT_EQ(completion.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.release = true;
    }
    state.cv.notify_all();
    EXPECT_EQ(completion.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    stopper.join();
    concurrent_prepare_stub::state = nullptr;
    std::sort(state.keys.begin(), state.keys.end());
    EXPECT_EQ(state.keys, (std::vector<int64_t>{1, 2, 3, 4, 5, 6, 7, 8}));
    EXPECT_TRUE(trigger_->queue_.empty());
    EXPECT_FALSE(trigger_->IsRunning());
}
