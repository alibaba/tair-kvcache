#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/master/common/request_context.h"
#include "src/master/common/string_util.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/common/unittest.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/data_storage/dummy_backend.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/manager/replica_top_up_worker.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/metrics/metrics_registry.h"
#include "stub.h"

using namespace kv_cache_manager;

namespace {

constexpr char kInstance[] = "top_up_instance";
constexpr char kStorage[] = "pace_pool";
constexpr uint64_t kDrainingNodeId = 7;
constexpr uint64_t kDrainingDeadlineMs = 1893456000000ULL;

std::uint16_t UriNodeId(const DataStorageUri &uri) {
    std::uint16_t node_id = 0;
    uri.GetParamAs<std::uint16_t>("node_id", node_id);
    return node_id;
}

bool ContainsUri(const std::vector<DataStorageUri> &uris, const DataStorageUri &target) {
    const auto target_str = target.ToUriString();
    for (const auto &uri : uris) {
        if (uri.ToUriString() == target_str) {
            return true;
        }
    }
    return false;
}

// PACE 语义的最小替身。真实 backend 的落点由 Meta 的分配门禁决定，这里用
// healthy_nodes 复现同一约束，从而可以断言「dst 的 node_id 恒不在 draining 集合内」
// 这一结构性结论，而不是在 KVCM 侧引入运行时校验。
class FakePaceBackend : public DummyBackend {
public:
    using DummyBackend::DummyBackend;

    std::vector<std::pair<ErrorCode, DataStorageUri>> Create(const std::vector<std::string> &keys,
                                                             size_t size_per_key,
                                                             const std::string & /*trace_id*/,
                                                             std::function<void()> cb) override {
        std::vector<std::pair<ErrorCode, DataStorageUri>> results;
        results.reserve(keys.size());
        for (const auto &key : keys) {
            const int call_index = ++create_calls;
            created_keys.push_back(key);
            // fail_create_after_calls 用来复现 CreateBatch 的「前若干项成功、之后失败」，
            // fail_create_on_calls 用来复现「失败点之后仍有成功分配」。
            if (fail_create || fail_create_on_calls.count(call_index) > 0 ||
                (fail_create_after_calls >= 0 && call_index > fail_create_after_calls)) {
                results.emplace_back(EC_ERROR, DataStorageUri{});
                continue;
            }
            const auto node_id = healthy_nodes[next_node++ % healthy_nodes.size()];
            DataStorageUri uri("pace:///" + std::to_string(next_offset++) + "?node_id=" + std::to_string(node_id) +
                               "&size=" + std::to_string(size_per_key) + "&media_type=0&range_id=0");
            // DataStorageManager::Create 会在返回前把 hostname 改写成 storage unique name，
            // 这里先改成同样的值，记录下来的 URI 才与后续 Delete 收到的一致。
            uri.SetHostName(kStorage);
            allocated.push_back(uri);
            results.emplace_back(EC_OK, uri);
        }
        if (cb) {
            cb();
        }
        return results;
    }

    // 基类默认实现在首个失败处 break，之后的请求返回空结果，复现不出「失败点之后仍有成功
    // 分配」这一形状。真实 backend 把分配派发到线程池，各请求互不阻塞，因此这里逐项执行、
    // 保留全部返回，与接口契约「Keep returned allocations, including malformed responses,
    // for caller rollback」一致。
    DataStorageBatchCreateResult CreateBatch(const std::vector<DataStorageCreateRequest> &requests,
                                             const std::string &trace_id,
                                             std::function<void()> cb) override {
        DataStorageBatchCreateResult results(requests.size());
        for (size_t i = 0; i < requests.size(); ++i) {
            if (requests[i].keys.empty()) {
                continue;
            }
            results[i] = Create(requests[i].keys, requests[i].size_per_key, trace_id, nullptr);
        }
        if (cb) {
            cb();
        }
        return results;
    }

    std::vector<ErrorCode> Copy(const std::vector<DataStorageUri> &src_uris,
                                const std::vector<DataStorageUri> &dst_uris,
                                const std::string & /*trace_id*/) override {
        ++copy_calls;
        copy_src = src_uris;
        copy_dst = dst_uris;
        // on_copy 在 BatchAddLocation 之后、提升 CAS 之前触发，用于注入并发元数据更新
        // 或断言在途登记此刻处于活跃状态。
        if (on_copy) {
            on_copy();
        }
        if (copy_results_override) {
            return copy_results;
        }
        return std::vector<ErrorCode>(src_uris.size(), EC_OK);
    }

    std::vector<ErrorCode> Delete(const std::vector<DataStorageUri> &storage_uris,
                                  const std::string & /*trace_id*/,
                                  std::function<void()> cb) override {
        ++delete_calls;
        deleted.insert(deleted.end(), storage_uris.begin(), storage_uris.end());
        if (cb) {
            cb();
        }
        if (delete_results_override) {
            return delete_results;
        }
        return std::vector<ErrorCode>(storage_uris.size(), EC_OK);
    }

    std::vector<bool> IsOnDrainingNode(const std::vector<DataStorageUri> &storage_uris) override {
        std::vector<bool> result(storage_uris.size(), false);
        for (size_t i = 0; i < storage_uris.size(); ++i) {
            result[i] = draining_deadline_ms.count(UriNodeId(storage_uris[i])) > 0;
        }
        return result;
    }

    uint64_t GetDrainingDeadline(const DataStorageUri &uri) override {
        const auto it = draining_deadline_ms.find(UriNodeId(uri));
        return it == draining_deadline_ms.end() ? 0 : it->second;
    }

    std::vector<std::uint16_t> healthy_nodes{1, 2, 3};
    std::unordered_map<std::uint16_t, uint64_t> draining_deadline_ms{{kDrainingNodeId, kDrainingDeadlineMs}};
    bool fail_create = false;
    int fail_create_after_calls = -1;
    std::unordered_set<int> fail_create_on_calls;
    bool copy_results_override = false;
    std::vector<ErrorCode> copy_results;
    std::function<void()> on_copy;
    bool delete_results_override = false;
    std::vector<ErrorCode> delete_results;

    std::atomic<int> create_calls{0};
    std::atomic<int> copy_calls{0};
    std::atomic<int> delete_calls{0};
    std::vector<std::string> created_keys;
    std::vector<DataStorageUri> allocated;
    std::vector<DataStorageUri> deleted;
    std::vector<DataStorageUri> copy_src;
    std::vector<DataStorageUri> copy_dst;
    uint64_t next_offset = 100;
    size_t next_node = 0;
};

// ---- BatchAddLocation 部分失败的存根 ----
// 按 block_key 脚本化每一项的 (ec, location_id)，用来驱动
// MetaSearcher::ReconcileAddLocationRollback 的三类分支。
namespace add_location_stub {
std::unordered_map<int64_t, MetaSearcher::AddLocationResult> scripted;
int call_count = 0;

void Reset() {
    scripted.clear();
    call_count = 0;
}

ErrorCode Stub(void * /*obj*/,
               RequestContext * /*request_context*/,
               const KeyVector &keys,
               const CacheLocationVector & /*locations*/,
               std::vector<MetaSearcher::AddLocationResult> &out_results) {
    ++call_count;
    out_results.assign(keys.size(), MetaSearcher::AddLocationResult{});
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto it = scripted.find(keys[i]);
        if (it != scripted.end()) {
            out_results[i] = it->second;
        }
    }
    return EC_ERROR;
}
} // namespace add_location_stub

// ---- 首次 CAS 失败的存根 ----
// 第一次调用（WRITING -> SERVING）失败，之后的调用（回收时的 WRITING -> DELETING）
// 照常放行，用来验证「CAS 失败不重试，直接转 DELETING 回收」。
namespace cas_stub {
std::atomic<int> call_count{0};

void Reset() { call_count.store(0, std::memory_order_release); }

ErrorCode Stub(void * /*obj*/,
               RequestContext * /*request_context*/,
               const KeyVector &keys,
               const std::vector<std::vector<MetaSearcher::LocationCASTask>> &batch_tasks,
               std::vector<std::vector<ErrorCode>> &out_batch_results,
               bool /*fill_missing_cache*/) {
    out_batch_results.assign(keys.size(), {});
    if (call_count.fetch_add(1, std::memory_order_acq_rel) == 0) {
        for (size_t i = 0; i < keys.size(); ++i) {
            out_batch_results[i].assign(batch_tasks[i].size(), EC_MISMATCH);
        }
        return EC_MISMATCH;
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        out_batch_results[i].assign(batch_tasks[i].size(), EC_OK);
    }
    return EC_OK;
}
} // namespace cas_stub

bool SyncAlwaysFailsStub(void * /*obj*/, const KeyVector & /*keys*/) noexcept { return false; }

// ---- 幂等元数据删除存根 ----
// 真实 BatchDeleteLocations 对不存在的目标逐项返回 EC_NOENT，而 reconcile 把 EC_NOENT
// 视为「已确认无引用」并放行 URI。要覆盖「状态无法确认则保留 URI」这条契约，需要让
// 删除本身成功、而随后的 Sync 失败。
namespace delete_locations_stub {
std::atomic<int> call_count{0};

void Reset() { call_count.store(0, std::memory_order_release); }

ErrorCode Stub(void * /*obj*/,
               RequestContext * /*request_context*/,
               const KeyVector &keys,
               const LocationIdsPerKey &location_ids_per_key,
               std::vector<std::vector<ErrorCode>> &out_per_location_ec,
               const std::vector<std::vector<std::string>> & /*expected_location_values*/,
               bool /*adjust_storage_usage*/,
               bool /*adjust_reclaimed_key_count*/,
               bool /*maintenance_no_touch*/) {
    call_count.fetch_add(1, std::memory_order_relaxed);
    out_per_location_ec.assign(keys.size(), {});
    for (size_t i = 0; i < keys.size(); ++i) {
        out_per_location_ec[i].assign(location_ids_per_key[i].size(), EC_OK);
    }
    return EC_OK;
}
} // namespace delete_locations_stub

} // namespace

class ReplicaTopUpWorkerTest : public TESTBASE {
public:
    void SetUp() override {
        metrics_registry_ = std::make_shared<MetricsRegistry>();
        meta_manager_ = std::make_shared<MetaIndexerManager>();
        data_storage_manager_ = std::make_shared<DataStorageManager>(metrics_registry_);
        backend_ = std::make_shared<FakePaceBackend>(metrics_registry_);
        auto spec = std::make_shared<DummyStorageSpec>();
        spec->set_root_path("memory://");
        spec->set_key_count_per_file(1);
        StorageConfig config;
        config.set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        config.set_global_unique_name(kStorage);
        config.set_storage_spec(spec);
        ASSERT_EQ(EC_OK, backend_->Open(config, "top_up_test"));
        data_storage_manager_->storage_map_[kStorage] = backend_;
        ASSERT_TRUE(CreateMetaIndexer(kInstance));
    }

    void TearDown() override {
        if (worker_) {
            worker_->Stop();
        }
        data_storage_manager_->storage_map_.clear();
    }

    bool CreateMetaIndexer(const std::string &instance_id) {
        auto backend_config = std::make_shared<MetaStorageBackendConfig>();
        const std::string local_path = GetPrivateTestRuntimeDataPath() + "top_up_meta_backend";
        std::error_code ec;
        if (std::filesystem::exists(local_path, ec)) {
            std::remove(local_path.c_str());
        }
        backend_config->SetStorageUri("file://" + local_path);
        auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
        meta_indexer_config->meta_storage_backend_config_ = backend_config;
        meta_indexer_config->mutex_shard_num_ = 32;
        meta_indexer_config->max_key_count_ = 10000;
        return meta_manager_->CreateMetaIndexer(instance_id, meta_indexer_config, {}, nullptr) == ErrorCode::EC_OK;
    }

    ReplicaTopUpWorker::Config MakeConfig() const {
        ReplicaTopUpWorker::Config config;
        config.enabled = true;
        config.max_concurrency = 1;
        config.batch_size = 4;
        config.min_remaining_ms = 1000;
        config.fallback_grace_ms = 600000;
        config.mark_dedup_capacity = 8;
        config.queue_capacity = 4;
        return config;
    }

    std::shared_ptr<ReplicaTopUpWorker> MakeWorker() { return MakeWorkerWithConfig(MakeConfig()); }

    std::shared_ptr<ReplicaTopUpWorker> MakeWorkerWithConfig(const ReplicaTopUpWorker::Config &config) {
        worker_ = std::make_shared<ReplicaTopUpWorker>(config, meta_manager_, data_storage_manager_);
        worker_->SetTerminalCallback([this](const std::string &dedup_key, bool /*succeeded*/) {
            std::lock_guard<std::mutex> lock(terminal_mutex_);
            terminal_keys_.push_back(dedup_key);
        });
        return worker_;
    }

    // 源 location 一律落在 draining 节点上：这正是读路径会标记它的原因。
    ReplicaTopUpWorker::TopUpTask MakeTask(int64_t block_key,
                                           const std::vector<std::string> &spec_names,
                                           uint64_t size = 4096,
                                           uint64_t deadline_ms = kDrainingDeadlineMs) const {
        ReplicaTopUpWorker::TopUpTask task;
        task.instance_id = kInstance;
        task.block_key = block_key;
        task.src_location_id = "src_loc_" + std::to_string(block_key);
        task.storage_name = kStorage;
        task.dedup_key = std::string(kInstance) + "/" + std::to_string(block_key) + "/" + task.src_location_id;
        task.draining_deadline_ms = deadline_ms;
        task.enqueue_time_ms = static_cast<int64_t>(TimestampUtil::GetCurrentTimeMs());
        for (size_t i = 0; i < spec_names.size(); ++i) {
            ReplicaTopUpWorker::TopUpTask::Spec spec;
            spec.name = spec_names[i];
            spec.src_uri = DataStorageUri("pace:///" + std::to_string(1000 + i) +
                                          "?node_id=" + std::to_string(kDrainingNodeId) + "&size=" +
                                          std::to_string(size) + "&media_type=0&range_id=0");
            spec.src_uri.SetHostName(kStorage);
            spec.size = size;
            spec.checksum = "cksum_" + spec_names[i];
            task.specs.push_back(std::move(spec));
        }
        return task;
    }

    CacheLocationMap GetLocations(int64_t block_key) {
        auto indexer = meta_manager_->GetMetaIndexer(kInstance);
        if (!indexer) {
            return {};
        }
        MetaSearcher searcher(indexer);
        RequestContext request_context("verify");
        std::vector<CacheLocationMap> maps;
        BlockMask empty_mask;
        if (searcher.BatchGetLocation(&request_context, {block_key}, empty_mask, maps) != EC_OK || maps.empty()) {
            return {};
        }
        return maps.front();
    }

    // 生产上补齐任务的源一定在元数据里（读路径正是命中它才入队），而提升前会复核源仍是
    // CLS_SERVING 且 create_time 未变。BatchAddLocation 只会生成随机 id、写入 CLS_WRITING
    // 并把 create_time 设成当前时刻，因此先建再 CAS 到 SERVING，最后回读真实的 id 与
    // create_time 填回任务：用例走的判定口径与生产完全一致。
    void PublishServingSource(ReplicaTopUpWorker::TopUpTask &task) {
        auto indexer = meta_manager_->GetMetaIndexer(kInstance);
        ASSERT_NE(nullptr, indexer);
        MetaSearcher searcher(indexer);
        RequestContext request_context("publish_source");
        auto src_location = std::make_shared<CacheLocation>();
        src_location->set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        src_location->set_status(CLS_WRITING);
        std::vector<LocationSpec> specs;
        specs.reserve(task.specs.size());
        for (const auto &spec : task.specs) {
            specs.emplace_back(spec.name, spec.src_uri.ToUriString());
        }
        src_location->set_spec_size(specs.size());
        src_location->set_location_specs(std::move(specs));
        std::vector<MetaSearcher::AddLocationResult> add_results;
        searcher.BatchAddLocation(&request_context, {task.block_key}, {src_location}, add_results);
        ASSERT_EQ(1u, add_results.size());
        ASSERT_EQ(EC_OK, add_results.front().ec);
        ASSERT_FALSE(add_results.front().location_id.empty());
        const std::string src_id = add_results.front().location_id;
        std::vector<std::vector<ErrorCode>> cas_results;
        searcher.BatchCASLocationStatus(
            &request_context,
            {task.block_key},
            {{MetaSearcher::LocationCASTask{src_id, CLS_WRITING, CLS_SERVING}}},
            cas_results);
        ASSERT_EQ(1u, cas_results.size());
        ASSERT_EQ(1u, cas_results.front().size());
        ASSERT_EQ(EC_OK, cas_results.front().front());
        const auto published = GetLocations(task.block_key);
        const auto iter = published.find(src_id);
        ASSERT_NE(published.end(), iter);
        ASSERT_NE(nullptr, iter->second);
        ASSERT_EQ(CLS_SERVING, iter->second->status());
        task.src_location_id = src_id;
        task.src_create_time = iter->second->create_time();
        task.dedup_key = std::string(kInstance) + "/" + std::to_string(task.block_key) + "/" + src_id;
    }

    // 源与目标共存于同一 block，断言目标时须把源排除掉。
    CacheLocationMap DestinationsOf(int64_t block_key, const ReplicaTopUpWorker::TopUpTask &task) {
        auto locations = GetLocations(block_key);
        locations.erase(task.src_location_id);
        return locations;
    }

    // 复现删除流水线的第一步：RemoveCache / TrimCache 只选中它当时看到的 location 并置为
    // CLS_DELETING，物理删除是另一步。补齐可能在这两步之间跑到提升。
    void MarkSourceDeleting(const ReplicaTopUpWorker::TopUpTask &task) {
        auto indexer = meta_manager_->GetMetaIndexer(kInstance);
        ASSERT_NE(nullptr, indexer);
        MetaSearcher searcher(indexer);
        RequestContext request_context("prepare_delete");
        std::vector<std::vector<ErrorCode>> cas_results;
        searcher.BatchCASLocationStatus(
            &request_context,
            {task.block_key},
            {{MetaSearcher::LocationCASTask{task.src_location_id, CLS_SERVING, CLS_DELETING}}},
            cas_results);
        ASSERT_EQ(1u, cas_results.size());
        ASSERT_EQ(1u, cas_results.front().size());
        ASSERT_EQ(EC_OK, cas_results.front().front());
    }

    std::vector<std::string> TerminalKeys() {
        std::lock_guard<std::mutex> lock(terminal_mutex_);
        return terminal_keys_;
    }

    template <typename Pred>
    bool WaitFor(Pred pred, int timeout_ms = 10000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if (pred()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return pred();
    }

    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<MetaIndexerManager> meta_manager_;
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    std::shared_ptr<FakePaceBackend> backend_;
    std::shared_ptr<ReplicaTopUpWorker> worker_;
    std::mutex terminal_mutex_;
    std::vector<std::string> terminal_keys_;
};

// 成功路径：分配 dst -> 建 CLS_WRITING -> Copy -> CAS 至 CLS_SERVING。
// checksum 逐 spec 继承（数据逐字节相同，而 CacheLocation 上没有 checksum）。
TEST_F(ReplicaTopUpWorkerTest, SuccessPathInheritsPerSpecChecksums) {
    auto worker = MakeWorker();
    auto task = MakeTask(11, {"TP0", "PP1"});
    PublishServingSource(task);
    worker->ProcessBatch({task});

    ASSERT_EQ(2, backend_->create_calls.load());
    ASSERT_EQ(1, backend_->copy_calls.load());
    EXPECT_EQ(0, backend_->delete_calls.load());

    const auto locations = DestinationsOf(11, task);
    ASSERT_EQ(1u, locations.size());
    const auto &[location_id, location] = *locations.begin();
    ASSERT_NE(nullptr, location);
    EXPECT_NE(task.src_location_id, location_id);
    EXPECT_EQ(CLS_SERVING, location->status());
    ASSERT_EQ(2u, location->location_specs().size());
    for (size_t i = 0; i < task.specs.size(); ++i) {
        const auto &src_spec = task.specs[i];
        const auto &dst_spec = location->location_specs()[i];
        EXPECT_EQ(src_spec.name, dst_spec.name());
        EXPECT_EQ(src_spec.checksum, std::string(dst_spec.checksum()));
        EXPECT_TRUE(dst_spec.has_checksum());
        // 目标 URI 是 backend 新分配的，不是源 URI。
        EXPECT_NE(src_spec.src_uri.ToUriString(), dst_spec.uri());
        EXPECT_EQ(kStorage, DataStorageUri(dst_spec.uri()).GetHostName());
    }
    EXPECT_EQ(1u, TerminalKeys().size());
    EXPECT_EQ(task.dedup_key, TerminalKeys().front());
    EXPECT_EQ(1u, worker->CompletedTotal());
    EXPECT_EQ(2u * 4096u, worker->CopiedBytesTotal());
}

// dst 落点由 Meta 的分配门禁保证：这里验证结构性结论，即 backend 分配出的
// node_id 恒不在 draining 集合内，KVCM 侧无需二次校验。
TEST_F(ReplicaTopUpWorkerTest, DestinationNeverLandsOnDrainingNode) {
    auto worker = MakeWorker();
    auto task_21 = MakeTask(21, {"TP0"});
    auto task_22 = MakeTask(22, {"TP0"});
    auto task_23 = MakeTask(23, {"TP0", "PP1"});
    PublishServingSource(task_21);
    PublishServingSource(task_22);
    PublishServingSource(task_23);
    worker->ProcessBatch({task_21, task_22, task_23});

    ASSERT_FALSE(backend_->allocated.empty());
    for (const auto &uri : backend_->allocated) {
        const auto node_id = UriNodeId(uri);
        EXPECT_EQ(0u, backend_->draining_deadline_ms.count(node_id)) << uri.ToUriString();
        EXPECT_FALSE(backend_->IsOnDrainingNode({uri}).front()) << uri.ToUriString();
    }
    // 源 URI 全部来自 draining 节点，否则这个断言没有意义。
    for (const auto &uri : backend_->copy_src) {
        EXPECT_EQ(kDrainingNodeId, UriNodeId(uri));
    }
    // Copy 的 src/dst 一一对齐。
    EXPECT_EQ(backend_->copy_src.size(), backend_->copy_dst.size());
    EXPECT_EQ(4u, backend_->copy_src.size());
}

// Copy 失败：CAS 至 CLS_DELETING，随后 Delete 释放 dst GA，并删除元数据。
TEST_F(ReplicaTopUpWorkerTest, CopyFailureReleasesDestination) {
    auto worker = MakeWorker();
    backend_->copy_results_override = true;
    backend_->copy_results = {EC_IO_ERROR};
    const auto task = MakeTask(31, {"TP0"});
    worker->ProcessBatch({task});

    EXPECT_EQ(1, backend_->delete_calls.load());
    ASSERT_EQ(1u, backend_->deleted.size());
    ASSERT_EQ(1u, backend_->allocated.size());
    EXPECT_EQ(backend_->allocated.front().ToUriString(), backend_->deleted.front().ToUriString());
    // 目标 location 既没有留在 SERVING，也没有留下 DELETING 残骸。
    EXPECT_TRUE(GetLocations(31).empty());
    EXPECT_EQ(0u, worker->CompletedTotal());
    EXPECT_EQ((std::vector<std::string>{task.dedup_key}), TerminalKeys());
}

// 两个 spec 中只有一个 Copy 失败，整个 location 都不能提交：spec 集合必须完整。
TEST_F(ReplicaTopUpWorkerTest, PartialCopyFailureRollsBackWholeLocation) {
    auto worker = MakeWorker();
    backend_->copy_results_override = true;
    backend_->copy_results = {EC_OK, EC_IO_ERROR};
    const auto task = MakeTask(32, {"TP0", "PP1"});
    worker->ProcessBatch({task});

    EXPECT_TRUE(GetLocations(32).empty());
    EXPECT_EQ(2u, backend_->deleted.size());
    EXPECT_EQ(0u, worker->CompletedTotal());
}

// CAS 由 WRITING 推进至 SERVING 失败时不重试，直接转 DELETING 回收。
TEST_F(ReplicaTopUpWorkerTest, CasFailureDoesNotRetry) {
    auto worker = MakeWorker();
    auto task = MakeTask(41, {"TP0"});
    // 源必须在装 CAS 存根之前发布：存根会让第一次 CAS 失败，而发布源本身就要用一次 CAS。
    PublishServingSource(task);
    cas_stub::Reset();
    Stub stub;
    stub.set(ADDR(MetaSearcher, BatchCASLocationStatus), cas_stub::Stub);
    worker->ProcessBatch({task});

    // 第一次 CAS（SERVING）失败，第二次 CAS（DELETING）成功并释放 URI。
    EXPECT_EQ(2, cas_stub::call_count.load());
    EXPECT_EQ(1, backend_->delete_calls.load());
    EXPECT_TRUE(DestinationsOf(41, task).empty());
    EXPECT_EQ(0u, worker->CompletedTotal());
    EXPECT_EQ((std::vector<std::string>{task.dedup_key}), TerminalKeys());
}

// Create 失败：此时还没有任何元数据，任务直接丢弃并回报终结。
TEST_F(ReplicaTopUpWorkerTest, CreateFailureDropsTaskWithoutMetadata) {
    auto worker = MakeWorker();
    backend_->fail_create = true;
    const auto task = MakeTask(51, {"TP0"});
    worker->ProcessBatch({task});

    EXPECT_EQ(0, backend_->copy_calls.load());
    EXPECT_EQ(0, backend_->delete_calls.load());
    EXPECT_TRUE(GetLocations(51).empty());
    EXPECT_EQ((std::vector<std::string>{task.dedup_key}), TerminalKeys());
    EXPECT_EQ(0u, worker->CompletedTotal());
}

// 多 spec 走 CreateBatch：其中一项失败时，已分配的 URI 必须被释放。
TEST_F(ReplicaTopUpWorkerTest, MultiSpecCreateFailureReleasesPartialAllocations) {
    auto worker = MakeWorker();
    // 第一个 spec 分配成功、第二个失败，复现 CreateBatch 的部分成功。
    backend_->fail_create_after_calls = 1;
    const auto task = MakeTask(52, {"TP0", "PP1"});
    worker->ProcessBatch({task});

    ASSERT_EQ(1u, backend_->allocated.size());
    ASSERT_EQ(1u, backend_->deleted.size());
    EXPECT_EQ(backend_->allocated.front().ToUriString(), backend_->deleted.front().ToUriString());
    EXPECT_TRUE(GetLocations(52).empty());
    EXPECT_EQ(0, backend_->copy_calls.load());
    EXPECT_EQ((std::vector<std::string>{task.dedup_key}), TerminalKeys());
}

// CreateBatch 部分失败时必须扫完整个响应再回滚：失败点之后的成功分配同样没有元数据引用，
// 按元数据扫描的 GC 永远发现不了它们，漏掉即永久泄漏，而且每次重试都再泄漏一份。
TEST_F(ReplicaTopUpWorkerTest, PartialCreateBatchFailureReleasesLaterSuccesses) {
    auto worker = MakeWorker();
    // 三个 spec：第 1、3 项分配成功，第 2 项失败。
    backend_->fail_create_on_calls = {2};
    const auto task = MakeTask(53, {"TP0", "PP1", "PP2"});
    worker->ProcessBatch({task});

    ASSERT_EQ(2u, backend_->allocated.size()) << "precondition: the allocations after the failure must succeed";
    EXPECT_EQ(2u, backend_->deleted.size()) << "both successes must be released, not only the one before the failure";
    for (const auto &uri : backend_->allocated) {
        EXPECT_TRUE(ContainsUri(backend_->deleted, uri)) << uri.ToUriString();
    }
    EXPECT_TRUE(GetLocations(53).empty());
    EXPECT_EQ(0, backend_->copy_calls.load());
    EXPECT_EQ((std::vector<std::string>{task.dedup_key}), TerminalKeys());
}

// BatchAddLocation 失败：回滚计划必须被遵守 —— direct_delete 项的 URI 被释放，
// 元数据状态无法确认的项按接口契约保留 URI（宁漏勿错），交给孤儿清理收敛。
TEST_F(ReplicaTopUpWorkerTest, AddLocationFailureHonorsRollbackPlan) {
    auto worker = MakeWorker();
    add_location_stub::Reset();
    // 61: 没有生成 location_id -> direct_delete，URI 可以释放。
    add_location_stub::scripted[61] = MetaSearcher::AddLocationResult{EC_ERROR, ""};
    // 62: 生成了 location_id 但写入结果未知 -> uncertain。元数据删除幂等成功，
    //     但 Sync 失败，因此状态无法确认，URI 必须保留。
    add_location_stub::scripted[62] = MetaSearcher::AddLocationResult{EC_ERROR, "uncertain_loc"};

    Stub stub;
    stub.set(ADDR(MetaSearcher, BatchAddLocation), add_location_stub::Stub);
    stub.set(ADDR(MetaSearcher, BatchDeleteLocations), delete_locations_stub::Stub);
    stub.set(ADDR(MetaIndexer, Sync), SyncAlwaysFailsStub);
    delete_locations_stub::Reset();

    const auto released = MakeTask(61, {"TP0"});
    const auto retained = MakeTask(62, {"TP0"});
    worker->ProcessBatch({released, retained});

    EXPECT_EQ(1, add_location_stub::call_count);
    // reconcile 只对 uncertain 项调用一次幂等元数据删除。
    EXPECT_EQ(1, delete_locations_stub::call_count.load());
    EXPECT_EQ(0, backend_->copy_calls.load());
    ASSERT_EQ(2u, backend_->allocated.size());
    // 只有 direct_delete 项的 URI 被释放。
    ASSERT_EQ(1u, backend_->deleted.size());
    EXPECT_TRUE(ContainsUri(backend_->deleted, backend_->allocated[0]));
    EXPECT_FALSE(ContainsUri(backend_->deleted, backend_->allocated[1]));
    // 两个任务都回报了终结，去重标记不会泄漏。
    const auto keys = TerminalKeys();
    ASSERT_EQ(2u, keys.size());
    EXPECT_TRUE(std::find(keys.begin(), keys.end(), released.dedup_key) != keys.end());
    EXPECT_TRUE(std::find(keys.begin(), keys.end(), retained.dedup_key) != keys.end());
}

// BatchAddLocation 返回的形状不符时，任何一项的元数据状态都无法确认，
// 全部 URI 保留。
TEST_F(ReplicaTopUpWorkerTest, AddLocationShapeMismatchRetainsEveryUri) {
    auto worker = MakeWorker();
    Stub stub;
    stub.set(ADDR(MetaSearcher, BatchAddLocation),
             +[](void * /*obj*/,
                 RequestContext * /*request_context*/,
                 const KeyVector & /*keys*/,
                 const CacheLocationVector & /*locations*/,
                 std::vector<MetaSearcher::AddLocationResult> &out_results) -> ErrorCode {
                 out_results.clear();
                 return EC_ERROR;
             });
    const auto task = MakeTask(71, {"TP0"});
    worker->ProcessBatch({task});

    EXPECT_EQ(1u, backend_->allocated.size());
    EXPECT_EQ(0, backend_->delete_calls.load());
    EXPECT_EQ(0, backend_->copy_calls.load());
    EXPECT_EQ((std::vector<std::string>{task.dedup_key}), TerminalKeys());
}

// 窗口检查置于最前：剩余窗口不足时不分配任何 dst GA。
TEST_F(ReplicaTopUpWorkerTest, WindowExpiryDropsBeforeAllocating) {
    auto worker = MakeWorker();
    const uint64_t now_ms = static_cast<uint64_t>(TimestampUtil::GetCurrentTimeMs());
    // 剩余 10ms < min_remaining_ms(1000ms)
    const auto expired = MakeTask(81, {"TP0"}, 4096, now_ms + 10);
    // deadline 为 0 时退回 fallback_grace_ms，窗口仍然可用。
    auto fallback = MakeTask(82, {"TP0"}, 4096, 0);
    PublishServingSource(fallback);
    worker->ProcessBatch({expired, fallback});

    EXPECT_EQ(1u, worker->WindowExpiredTotal());
    // 只有 fallback 任务分配了 dst。
    EXPECT_EQ(1, backend_->create_calls.load());
    EXPECT_TRUE(GetLocations(81).empty());
    const auto fallback_locations = DestinationsOf(82, fallback);
    ASSERT_EQ(1u, fallback_locations.size());
    EXPECT_EQ(CLS_SERVING, fallback_locations.begin()->second->status());
    const auto keys = TerminalKeys();
    ASSERT_EQ(2u, keys.size());
}

// 队列满则丢弃并计数；调用方据此撤销去重标记。
TEST_F(ReplicaTopUpWorkerTest, QueueFullDropsAndCounts) {
    auto config = MakeConfig();
    config.queue_capacity = 2;
    auto worker = MakeWorkerWithConfig(config);
    // 不启动线程，只打开接单闸门，队列不会被消费。
    worker->accepting_submissions_.store(true, std::memory_order_release);

    EXPECT_TRUE(worker->Submit(MakeTask(91, {"TP0"})));
    EXPECT_TRUE(worker->Submit(MakeTask(92, {"TP0"})));
    EXPECT_EQ(2u, worker->QueueDepth());
    EXPECT_FALSE(worker->Submit(MakeTask(93, {"TP0"})));
    EXPECT_EQ(1u, worker->DroppedTotal());

    // 去重集合满时的丢弃走同一个计数入口。
    worker->RecordMarkDropped();
    EXPECT_EQ(2u, worker->DroppedTotal());
    worker->accepting_submissions_.store(false, std::memory_order_release);
}

// 窗口整体关闭后停止接单：已观察到的最早截止时间约束后续提交，
// 而过期的观察值会被清零，不会永久挡住入队。
TEST_F(ReplicaTopUpWorkerTest, SubmitStopsWhenGlobalWindowClosed) {
    auto worker = MakeWorker();
    const uint64_t now_ms = static_cast<uint64_t>(TimestampUtil::GetCurrentTimeMs());
    const uint64_t wide_deadline = now_ms + 3600000;
    worker->accepting_submissions_.store(true, std::memory_order_release);

    EXPECT_TRUE(worker->Submit(MakeTask(101, {"TP0"}, 4096, wide_deadline)));
    EXPECT_EQ(wide_deadline, worker->earliest_deadline_ms_);

    // 全局最早截止时间已经不足以跑完四步，即使任务自身窗口宽裕也停止接单。
    worker->earliest_deadline_ms_ = now_ms + 500;
    EXPECT_FALSE(worker->Submit(MakeTask(102, {"TP0"}, 4096, wide_deadline)));
    EXPECT_EQ(1u, worker->WindowExpiredTotal());

    // 已过期的观察值被清零，后续提交重新放行。
    worker->earliest_deadline_ms_ = now_ms > 10 ? now_ms - 10 : 0;
    EXPECT_TRUE(worker->Submit(MakeTask(103, {"TP0"}, 4096, wide_deadline)));
    worker->accepting_submissions_.store(false, std::memory_order_release);
}

// 参数不合法的任务不入队。
TEST_F(ReplicaTopUpWorkerTest, SubmitRejectsMalformedTasks) {
    auto worker = MakeWorker();
    worker->accepting_submissions_.store(true, std::memory_order_release);

    auto no_instance = MakeTask(111, {"TP0"});
    no_instance.instance_id.clear();
    EXPECT_FALSE(worker->Submit(no_instance));

    auto no_specs = MakeTask(112, {"TP0"});
    no_specs.specs.clear();
    EXPECT_FALSE(worker->Submit(no_specs));

    auto no_storage = MakeTask(113, {"TP0"});
    no_storage.storage_name.clear();
    EXPECT_FALSE(worker->Submit(no_storage));

    EXPECT_EQ(0u, worker->QueueDepth());
    worker->accepting_submissions_.store(false, std::memory_order_release);
}

// 生命周期：Start 幂等，Stop 幂等，Stop 后不再接单；enabled=false 时不启动线程。
TEST_F(ReplicaTopUpWorkerTest, LifecycleIsIdempotentAndGatedByConfig) {
    auto disabled_config = MakeConfig();
    disabled_config.enabled = false;
    auto disabled = std::make_shared<ReplicaTopUpWorker>(disabled_config, meta_manager_, data_storage_manager_);
    disabled->Start();
    EXPECT_FALSE(disabled->Submit(MakeTask(121, {"TP0"})));
    disabled->Stop();
    disabled->Stop();

    auto worker = MakeWorker();
    worker->Start();
    worker->Start(); // 幂等
    auto task = MakeTask(122, {"TP0"});
    PublishServingSource(task);
    EXPECT_TRUE(worker->Submit(task));
    // 端到端：worker 线程消费队列并把副本推到 SERVING。
    ASSERT_TRUE(WaitFor([this, &task]() {
        const auto locations = DestinationsOf(122, task);
        return !locations.empty() && locations.begin()->second->status() == CLS_SERVING;
    }));
    worker->Stop();
    EXPECT_EQ(0u, worker->QueueDepth());
    EXPECT_FALSE(worker->Submit(MakeTask(123, {"TP0"})));
    worker->Stop(); // 幂等
    worker_.reset();
}

// 终结回报携带成败，这是「同一 block 反复被读到只补齐一次」去重语义的另一半：回调按
// succeeded 决定标记去留——成功保留（已产出健康副本，重复标记只会再分配一份，即写放大），
// 失败释放（允许后续读重试）。此处复刻 CacheManager 的生产接线并核对回报的结局。
TEST_F(ReplicaTopUpWorkerTest, TerminalCallbackReportsOutcomeAndReleasesOnlyOnFailure) {
    auto worker = MakeWorker();
    std::unordered_set<std::string> marked;
    worker->SetTerminalCallback([&marked](const std::string &dedup_key, bool succeeded) {
        // 与 CacheManager::Init 的接线一致：仅失败时释放。
        if (!succeeded) {
            marked.erase(dedup_key);
        }
    });

    // 成功路径：回报 succeeded=true，标记被保留，重复读不会再入队。
    marked.insert("k_ok");
    auto ok = MakeTask(131, {"TP0"});
    PublishServingSource(ok);
    ok.dedup_key = "k_ok";
    worker->ProcessBatch({ok});
    EXPECT_EQ(1u, marked.count("k_ok"));

    // 失败路径：回报 succeeded=false，标记被释放，之后才可能再次入队。
    marked.insert("k_bad");
    backend_->copy_results_override = true;
    backend_->copy_results = {EC_IO_ERROR};
    auto failed = MakeTask(132, {"TP0"});
    failed.dedup_key = "k_bad";
    worker->ProcessBatch({failed});
    EXPECT_EQ(0u, marked.count("k_bad"));
    // 成功项不受失败项影响，仍保留。
    EXPECT_EQ(1u, marked.count("k_ok"));
}

// 同一批内 block_key 重复的项被拆到不同轮次：BatchAddLocation 以 block_key 为键，
// 重复键会让结果无法对齐。
TEST_F(ReplicaTopUpWorkerTest, DuplicateBlockKeysAreSplitIntoRounds) {
    auto worker = MakeWorker();
    add_location_stub::Reset();
    Stub stub;
    stub.set(ADDR(MetaSearcher, BatchAddLocation), add_location_stub::Stub);
    worker->ProcessBatch({MakeTask(141, {"TP0"}), MakeTask(141, {"PP1"}), MakeTask(142, {"TP0"})});
    // 三个任务、两个不同的 block_key -> 至少两轮。
    EXPECT_GE(add_location_stub::call_count, 2);
    EXPECT_EQ(3u, TerminalKeys().size());
}

// 在途目标登记按 (instance, block) 作用域：preparing（id 为空）保护该 block 下所有 CLS_WRITING，
// 回填 id 后精确匹配，注销后不再保护。这是 reclaimer / GC consult 依赖的契约。
TEST_F(ReplicaTopUpWorkerTest, HasActiveTopUpDestinationScopesByInstanceBlockAndId) {
    auto worker = MakeWorker();
    // preparing：id 尚未回填，保护该 block 下任意 location id。
    worker->RegisterPreparingDestination(kInstance, 201);
    EXPECT_TRUE(worker->HasActiveTopUpDestination(kInstance, 201, "any_id"));
    // 回填后精确匹配：只有登记的 id 受保护。
    worker->BindDestinationLocation(kInstance, 201, "loc_bound");
    EXPECT_TRUE(worker->HasActiveTopUpDestination(kInstance, 201, "loc_bound"));
    EXPECT_FALSE(worker->HasActiveTopUpDestination(kInstance, 201, "loc_other"));
    // 作用域隔离：不同 block / 不同 instance / 空 id 都不受保护。
    EXPECT_FALSE(worker->HasActiveTopUpDestination(kInstance, 202, "loc_bound"));
    EXPECT_FALSE(worker->HasActiveTopUpDestination("other_instance", 201, "loc_bound"));
    EXPECT_FALSE(worker->HasActiveTopUpDestination(kInstance, 201, ""));
    // 注销后不再保护，表项一并回收。
    worker->UnregisterDestination(kInstance, ReplicaTopUpWorker::ReservedDestination{201, true, "loc_bound"});
    EXPECT_FALSE(worker->HasActiveTopUpDestination(kInstance, 201, "loc_bound"));
    EXPECT_TRUE(worker->active_destinations_.empty());
}

// 同一 (instance, block) 上的两份在途预留互不干扰：读路径去重键含源 location id，加权选路
// 可能为同一 block 选出不同的源，max_concurrency > 1 时两个补齐任务并发执行、各建自己的目标。
// 若登记表每 block 只存一个 id，后绑定者会覆盖先绑定者，而任一方的注销又会整块删除表项，
// 另一个仍在拷贝的目标随即被 reclaimer / GC 判为孤儿并物理删除。
TEST_F(ReplicaTopUpWorkerTest, ConcurrentDestinationsForOneBlockAreBothProtected) {
    auto worker = MakeWorker();
    worker->RegisterPreparingDestination(kInstance, 301);
    worker->RegisterPreparingDestination(kInstance, 301);
    // 两份都还没回填 id：该 block 下任意 CLS_WRITING 都受保护。
    EXPECT_TRUE(worker->HasActiveTopUpDestination(kInstance, 301, "dst_a"));
    EXPECT_TRUE(worker->HasActiveTopUpDestination(kInstance, 301, "dst_b"));

    worker->BindDestinationLocation(kInstance, 301, "dst_a");
    worker->BindDestinationLocation(kInstance, 301, "dst_b");
    // 两个目标同时受保护：绑定是追加，不是覆盖。
    EXPECT_TRUE(worker->HasActiveTopUpDestination(kInstance, 301, "dst_a"));
    EXPECT_TRUE(worker->HasActiveTopUpDestination(kInstance, 301, "dst_b"));
    EXPECT_FALSE(worker->HasActiveTopUpDestination(kInstance, 301, "dst_other"));

    // 释放其中一份，另一份继续受保护。
    worker->UnregisterDestination(kInstance, ReplicaTopUpWorker::ReservedDestination{301, true, "dst_a"});
    EXPECT_FALSE(worker->HasActiveTopUpDestination(kInstance, 301, "dst_a"));
    EXPECT_TRUE(worker->HasActiveTopUpDestination(kInstance, 301, "dst_b"))
        << "releasing one reservation must not unprotect the other in-flight destination";
    EXPECT_FALSE(worker->active_destinations_.empty());

    // 两份都释放后表项归零回收，登记表不随 block 数量增长。
    worker->UnregisterDestination(kInstance, ReplicaTopUpWorker::ReservedDestination{301, true, "dst_b"});
    EXPECT_FALSE(worker->HasActiveTopUpDestination(kInstance, 301, "dst_b"));
    EXPECT_TRUE(worker->active_destinations_.empty());
}

// 一份预留始终没回填 id（BatchAddLocation 对该项失败）时，注销要退回的是 preparing 计数，
// 不能顺手删掉同 block 上已经绑定的那份。
TEST_F(ReplicaTopUpWorkerTest, UnboundReservationReleaseDoesNotTouchBoundSibling) {
    auto worker = MakeWorker();
    worker->RegisterPreparingDestination(kInstance, 311);
    worker->RegisterPreparingDestination(kInstance, 311);
    worker->BindDestinationLocation(kInstance, 311, "dst_bound");

    // 未绑定的一份按 preparing 释放。
    worker->UnregisterDestination(kInstance, ReplicaTopUpWorker::ReservedDestination{311, false, ""});
    EXPECT_TRUE(worker->HasActiveTopUpDestination(kInstance, 311, "dst_bound"));
    // 仍未绑定的份数已归零，保护范围收敛回精确 id。
    EXPECT_FALSE(worker->HasActiveTopUpDestination(kInstance, 311, "any_id"));

    worker->UnregisterDestination(kInstance, ReplicaTopUpWorker::ReservedDestination{311, true, "dst_bound"});
    EXPECT_TRUE(worker->active_destinations_.empty());
}

// copy 进行期间目标已登记并绑定到精确 location id（reclaimer / GC 此刻 consult 会命中），
// ProcessGroup 结束后登记表清空，登记项不泄漏。
TEST_F(ReplicaTopUpWorkerTest, ReservationActiveDuringCopyAndReleasedAfter) {
    auto worker = MakeWorker();
    bool saw_active_reservation = false;
    backend_->on_copy = [&] {
        const auto ins_it = worker->active_destinations_.find(kInstance);
        if (ins_it == worker->active_destinations_.end()) {
            return;
        }
        const auto block_it = ins_it->second.find(241);
        if (block_it == ins_it->second.end() || block_it->second.bound.empty()) {
            return;
        }
        if (worker->HasActiveTopUpDestination(kInstance, 241, *block_it->second.bound.begin())) {
            saw_active_reservation = true;
        }
    };
    auto task = MakeTask(241, {"TP0"});
    PublishServingSource(task);
    worker->ProcessBatch({task});
    EXPECT_TRUE(saw_active_reservation) << "destination must be registered while the copy is in flight";
    EXPECT_TRUE(worker->active_destinations_.empty()) << "registry must be cleared after the group completes";
}

// copy 失败路径（CAS->DELETING->释放）同样在组结束后注销登记，不因提前 return 泄漏登记项。
TEST_F(ReplicaTopUpWorkerTest, ReservationReleasedAfterCopyFailure) {
    auto worker = MakeWorker();
    backend_->copy_results_override = true;
    backend_->copy_results = {EC_IO_ERROR};
    worker->ProcessBatch({MakeTask(242, {"TP0"})});
    EXPECT_TRUE(worker->active_destinations_.empty());
    EXPECT_TRUE(GetLocations(242).empty());
}

// CAS 提升失败路径（转 DELETING 回收）也在组结束后注销登记。
TEST_F(ReplicaTopUpWorkerTest, ReservationReleasedAfterCasFailure) {
    auto worker = MakeWorker();
    auto task = MakeTask(243, {"TP0"});
    // 源必须在装 CAS 存根之前发布：存根会让第一次 CAS 失败，而发布源本身就要用一次 CAS。
    PublishServingSource(task);
    cas_stub::Reset();
    Stub stub;
    stub.set(ADDR(MetaSearcher, BatchCASLocationStatus), cas_stub::Stub);
    worker->ProcessBatch({task});
    EXPECT_TRUE(worker->active_destinations_.empty());
}

// 后端 Delete 失败时保留 CLS_DELETING 元数据，不移除：让按元数据扫描的 GC 能重新发现并重试。
// 若此时删掉元数据，GA 将永久失去引用、任何清理路径都无法再发现它（永久泄漏）。
TEST_F(ReplicaTopUpWorkerTest, BackendDeleteFailureRetainsDeletingMetadata) {
    auto worker = MakeWorker();
    backend_->copy_results_override = true;
    backend_->copy_results = {EC_IO_ERROR};   // 触发 ReleaseDestination
    backend_->delete_results_override = true;
    backend_->delete_results = {EC_IO_ERROR}; // 后端删除失败
    worker->ProcessBatch({MakeTask(251, {"TP0"})});

    // CAS 已推进到 DELETING，但后端删除失败，元数据必须保留以便 GC 重试。
    const auto locations = GetLocations(251);
    ASSERT_EQ(1u, locations.size()) << "metadata must be retained when backend delete fails";
    EXPECT_EQ(CLS_DELETING, locations.begin()->second->status());
}

// 后端 Delete 返回 EC_NOENT（目标已不存在）同样视为已释放：移除 CLS_DELETING 元数据。
TEST_F(ReplicaTopUpWorkerTest, BackendDeleteNoentRemovesDeletingMetadata) {
    auto worker = MakeWorker();
    backend_->copy_results_override = true;
    backend_->copy_results = {EC_IO_ERROR};
    backend_->delete_results_override = true;
    backend_->delete_results = {EC_NOENT};
    worker->ProcessBatch({MakeTask(252, {"TP0"})});
    EXPECT_TRUE(GetLocations(252).empty());
}

// 提升 CAS 只比较状态：copy 期间一次合法的纯元数据更新（UpdateCacheKeyMeta 会写入 CLS_WRITING
// 目标）改变了目标的序列化值，提升仍应成功推进到 CLS_SERVING。若重新引入 expected_location_value，
// 预拷贝快照会失配、提升与回滚 CAS 双双失败，目标被困在 CLS_WRITING —— 本用例即会失败。
TEST_F(ReplicaTopUpWorkerTest, PromotionSucceedsAfterConcurrentMetadataOnlyUpdate) {
    auto worker = MakeWorker();
    bool metadata_mutated = false;
    backend_->on_copy = [&] {
        auto indexer = meta_manager_->GetMetaIndexer(kInstance);
        if (!indexer) {
            return;
        }
        RequestContext rc("metadata_only_update");
        const auto result = indexer->UpdateCacheKeyMeta(&rc, {261}, "mutated_cache_key_meta");
        metadata_mutated = result.ec == EC_OK;
    };
    auto task = MakeTask(261, {"TP0"});
    PublishServingSource(task);
    worker->ProcessBatch({task});

    EXPECT_TRUE(metadata_mutated) << "precondition: the metadata-only update must land during the copy";
    const auto locations = DestinationsOf(261, task);
    ASSERT_EQ(1u, locations.size());
    EXPECT_EQ(CLS_SERVING, locations.begin()->second->status())
        << "status-only CAS must promote despite the concurrent metadata-only update";
}

// 提升前必须复核源：读路径命中 draining 副本之后、目标发布之前，RemoveCache / TrimCache
// 可能已经准入删除。删除只选中它当时看到的 location 并置为 CLS_DELETING，物理删除另起一步，
// 因此字节照样能拷成功；不复核就会发布一份删除请求从未选中的 SERVING 副本，把用户已经删掉的
// 缓存条目复活。与 MigrationManager 的 source_lost 同一口径。
TEST_F(ReplicaTopUpWorkerTest, SourceNoLongerServingDiscardsDestination) {
    auto worker = MakeWorker();
    auto task = MakeTask(271, {"TP0"});
    PublishServingSource(task);
    MarkSourceDeleting(task);

    worker->ProcessBatch({task});

    // 字节确实搬成功了：这正是「不复核就会复活已删条目」的前提。
    EXPECT_EQ(1, backend_->copy_calls.load());
    EXPECT_EQ(0u, worker->CompletedTotal());
    // 目标按 copy 失败的同一口径丢弃：URI 释放，不留 CLS_WRITING / CLS_DELETING 残骸。
    ASSERT_EQ(1u, backend_->allocated.size());
    ASSERT_EQ(1u, backend_->deleted.size());
    EXPECT_TRUE(ContainsUri(backend_->deleted, backend_->allocated.front()));
    EXPECT_TRUE(DestinationsOf(271, task).empty()) << "the destination must not be promoted";
    // 源仍停在 CLS_DELETING：补齐既不提升目标，也不去动删除流水线选中的源。
    const auto locations = GetLocations(271);
    ASSERT_EQ(1u, locations.size());
    EXPECT_EQ(CLS_DELETING, locations.begin()->second->status());
    // 失败必须回报，去重标记才能释放。
    EXPECT_EQ((std::vector<std::string>{task.dedup_key}), TerminalKeys());
}

// 源 id 被复用时 create_time 必然不同：只比 id + 状态会把新 location 误判为原始源并提升目标。
TEST_F(ReplicaTopUpWorkerTest, SourceCreateTimeMismatchDiscardsDestination) {
    auto worker = MakeWorker();
    auto task = MakeTask(272, {"TP0"});
    PublishServingSource(task);
    ASSERT_NE(0, task.src_create_time);
    // id 与状态都对得上，只有 create_time 不同 —— 即「原源已删、同一 id 被新 location 复用」。
    task.src_create_time += 1;

    worker->ProcessBatch({task});

    EXPECT_EQ(1, backend_->copy_calls.load());
    EXPECT_EQ(0u, worker->CompletedTotal());
    EXPECT_TRUE(DestinationsOf(272, task).empty()) << "a reused source id must not promote the destination";
    ASSERT_EQ(1u, backend_->allocated.size());
    EXPECT_EQ(1u, backend_->deleted.size());
    EXPECT_EQ((std::vector<std::string>{task.dedup_key}), TerminalKeys());
}

// 源仍是 CLS_SERVING 且 create_time 未变时照常提升：复核不能把正常补齐也挡掉。
// 读路径命中多副本时交给 worker 的是聚合视图，id 形如 "<源 id>_merged"，元数据里没有这个
// 实体，复核必须先还原出真实源 id，否则补齐永远不会提升。
TEST_F(ReplicaTopUpWorkerTest, ServingSourceWithMergedIdStillPromotes) {
    auto worker = MakeWorker();
    auto task = MakeTask(273, {"TP0"});
    PublishServingSource(task);
    const std::string real_src_id = task.src_location_id;
    task.src_location_id = real_src_id + "_merged";

    worker->ProcessBatch({task});

    EXPECT_EQ(1u, worker->CompletedTotal());
    EXPECT_EQ(0, backend_->delete_calls.load());
    auto locations = GetLocations(273);
    locations.erase(real_src_id);
    ASSERT_EQ(1u, locations.size());
    EXPECT_EQ(CLS_SERVING, locations.begin()->second->status());
}
