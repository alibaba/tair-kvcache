#include <chrono>
#include <condition_variable>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#include "src/master/common/unittest.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/manager/reclaimer_task_supervisor.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/metrics/metrics_registry.h"
#include "stub.h"

using namespace kv_cache_manager;

namespace {

using spe_submit_blk = std::future<PlanExecuteResult> (SchedulePlanExecutor::*)(const CacheMetaDelRequest &,
                                                                                ErrorCode *);
using spe_submit_loc = std::future<PlanExecuteResult> (SchedulePlanExecutor::*)(const CacheLocationDelRequest &);

PlanExecuteResult blk_del_result;
std::mutex blk_del_reqs_mut;
std::condition_variable blk_del_reqs_cv; // condition being not empty of submitted_blk_del_reqs
std::vector<CacheMetaDelRequest> submitted_blk_del_reqs;

std::future<PlanExecuteResult>
SchedulePlanExecutor_Submit_blk_stub(void *obj, const CacheMetaDelRequest &req, ErrorCode *admission_ec) {
    if (admission_ec) {
        *admission_ec = blk_del_result.status;
    }
    const auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    {
        std::lock_guard<std::mutex> lock{blk_del_reqs_mut};
        submitted_blk_del_reqs.emplace_back(req);
        blk_del_reqs_cv.notify_one();
    }
    promise->set_value(blk_del_result);
    return promise->get_future();
}

PlanExecuteResult loc_del_result;
std::mutex loc_del_reqs_mut;
std::condition_variable loc_del_reqs_cv; // condition being not empty of submitted_loc_del_reqs
std::vector<CacheLocationDelRequest> submitted_loc_del_reqs;

std::future<PlanExecuteResult> SchedulePlanExecutor_Submit_loc_stub(void *obj, const CacheLocationDelRequest &req) {
    const auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    {
        std::lock_guard<std::mutex> lock{loc_del_reqs_mut};
        submitted_loc_del_reqs.emplace_back(req);
        loc_del_reqs_cv.notify_one();
    }
    promise->set_value(loc_del_result);
    return promise->get_future();
}

using spe_submit_async_loc = AsyncDeleteSubmitResult (SchedulePlanExecutor::*)(const CacheLocationDelRequest &,
                                                                               ScheduleTaskClass);

std::mutex async_loc_mut;
std::condition_variable async_loc_cv;
std::vector<CacheLocationDelRequest> submitted_async_loc_reqs;
std::vector<std::pair<std::shared_ptr<std::promise<PlanExecuteResult>>, std::shared_ptr<std::atomic<bool>>>>
    async_loc_pending;
bool async_loc_accepted = true;
bool async_loc_hold = false;

AsyncDeleteSubmitResult SchedulePlanExecutor_SubmitAsync_loc_stub(void * /*obj*/,
                                                                  const CacheLocationDelRequest &req,
                                                                  ScheduleTaskClass /*task_class*/) {
    auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    auto ready = std::make_shared<std::atomic<bool>>(false);
    auto future = promise->get_future();
    {
        std::lock_guard<std::mutex> lock{async_loc_mut};
        submitted_async_loc_reqs.emplace_back(req);
        async_loc_pending.emplace_back(promise, ready);
        async_loc_cv.notify_one();
    }
    if (!async_loc_accepted) {
        return AsyncDeleteSubmitResult{};
    }
    if (!async_loc_hold) {
        promise->set_value(PlanExecuteResult{ErrorCode::EC_OK, ""});
        ready->store(true, std::memory_order_release);
    }
    return AsyncDeleteSubmitResult{true, std::move(future), ready};
}

size_t AsyncSubmitCount() {
    std::lock_guard<std::mutex> lock{async_loc_mut};
    return submitted_async_loc_reqs.size();
}

void WaitForAsyncSubmits(size_t expected) {
    std::unique_lock<std::mutex> lock{async_loc_mut};
    async_loc_cv.wait_for(lock, std::chrono::seconds(8), [&] { return submitted_async_loc_reqs.size() >= expected; });
}

void ReleaseAsyncPromises() {
    std::lock_guard<std::mutex> lock{async_loc_mut};
    for (auto &entry : async_loc_pending) {
        entry.first->set_value(PlanExecuteResult{ErrorCode::EC_OK, ""});
        entry.second->store(true, std::memory_order_release);
    }
    async_loc_pending.clear();
}

CacheLocationDelRequest MakePruneRequest(int64_t block_key, const std::vector<std::string> &location_ids) {
    CacheLocationDelRequest req;
    req.instance_id = "prune_instance";
    req.block_keys = {block_key};
    req.location_ids = {location_ids};
    req.authoritative_read = true;
    return req;
}

} // namespace

class ReclaimerTaskSupervisorTest : public TESTBASE {
public:
    void SetUp() override {
        stub_.set(static_cast<spe_submit_blk>(ADDR(SchedulePlanExecutor, Submit)),
                  SchedulePlanExecutor_Submit_blk_stub);
        stub_.set(static_cast<spe_submit_loc>(ADDR(SchedulePlanExecutor, Submit)),
                  SchedulePlanExecutor_Submit_loc_stub);
        stub_.set(static_cast<spe_submit_async_loc>(ADDR(SchedulePlanExecutor, SubmitAsync)),
                  SchedulePlanExecutor_SubmitAsync_loc_stub);

        blk_del_result = {ErrorCode::EC_OK, ""};
        loc_del_result = {ErrorCode::EC_OK, ""};
        async_loc_accepted = true;
        async_loc_hold = false;
        {
            std::lock_guard<std::mutex> lock{async_loc_mut};
            submitted_async_loc_reqs.clear();
            async_loc_pending.clear();
        }

        auto mr = std::make_shared<MetricsRegistry>();
        auto mim = std::make_shared<MetaIndexerManager>();
        auto dsm = std::make_shared<DataStorageManager>(mr);
        auto spe = std::make_shared<SchedulePlanExecutor>(0, mim, dsm, mr);
        task_supervisor_ = std::make_unique<ReclaimerTaskSupervisor>(spe);
        task_supervisor_->Start();
    }

    void TearDown() override {
        submitted_blk_del_reqs.clear();
        submitted_loc_del_reqs.clear();
    }

    Stub stub_;
    std::unique_ptr<ReclaimerTaskSupervisor> task_supervisor_;
};

TEST_F(ReclaimerTaskSupervisorTest, DrainContinuesAfterBrokenPromise) {
    task_supervisor_->Stop();
    auto broken = std::make_shared<ReclaimerTaskSupervisor::ReclaimerTaskSupervisorCell>();
    broken->result = std::promise<PlanExecuteResult>().get_future();
    task_supervisor_->cell_queue_.Push(broken);
    task_supervisor_->Submit("next", CacheLocationDelRequest{});
    EXPECT_NO_THROW(task_supervisor_->Drain());
    EXPECT_TRUE(task_supervisor_->cell_queue_.Empty());
}

TEST_F(ReclaimerTaskSupervisorTest, DrainRetainsDeferredTargetsUntilTheResultArrives) {
    task_supervisor_->Stop();
    async_loc_hold = true;
    task_supervisor_->SubmitDeferred("first", MakePruneRequest(1, {"loc_a"}));
    auto drain = std::async(std::launch::async, [this] { task_supervisor_->Drain(); });
    EXPECT_EQ(std::future_status::timeout, drain.wait_for(std::chrono::milliseconds(30)));
    task_supervisor_->SubmitDeferred("duplicate", MakePruneRequest(1, {"loc_a"}));
    EXPECT_EQ(1u, AsyncSubmitCount());
    ReleaseAsyncPromises();
    drain.get();
    EXPECT_TRUE(task_supervisor_->pending_targets_.empty());
    async_loc_hold = false;
    task_supervisor_->SubmitDeferred("next", MakePruneRequest(1, {"loc_a"}));
    EXPECT_EQ(2u, AsyncSubmitCount());
    task_supervisor_->Drain();
    EXPECT_TRUE(task_supervisor_->pending_targets_.empty());
}

TEST_F(ReclaimerTaskSupervisorTest, TestCacheMetaDelRequest) {
    CacheMetaDelRequest req;
    task_supervisor_->Submit("foo", std::move(req));
    {
        std::unique_lock<std::mutex> lock{blk_del_reqs_mut};
        blk_del_reqs_cv.wait_for(lock, std::chrono::milliseconds(8000));
        ASSERT_FALSE(submitted_blk_del_reqs.empty());
    }
}

TEST_F(ReclaimerTaskSupervisorTest, TestMetaDeleteReturnsAdmissionFailure) {
    blk_del_result = {EC_EXIST, "active copy"};
    CacheMetaDelRequest req;
    EXPECT_EQ(EC_EXIST, task_supervisor_->Submit("foo", std::move(req)));
}

TEST_F(ReclaimerTaskSupervisorTest, TestCacheLocDelRequest) {
    CacheLocationDelRequest req;
    task_supervisor_->Submit("foo", std::move(req));
    {
        std::unique_lock<std::mutex> lock{loc_del_reqs_mut};
        loc_del_reqs_cv.wait_for(lock, std::chrono::milliseconds(8000));
        ASSERT_FALSE(submitted_loc_del_reqs.empty());
    }
}

// 同一 (instance, block, location) 已在途时去重：重复准入只会做白工。
// 完成后 pending 清空，同一目标可再次准入。
TEST_F(ReclaimerTaskSupervisorTest, TestSubmitDeferredDedupsPendingTargets) {
    async_loc_hold = true;
    task_supervisor_->SubmitDeferred("prune", MakePruneRequest(1, {"loc_a"}));
    WaitForAsyncSubmits(1);
    ASSERT_EQ(1u, AsyncSubmitCount());

    task_supervisor_->SubmitDeferred("prune", MakePruneRequest(1, {"loc_a"}));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(1u, AsyncSubmitCount());

    // 部分重叠：只有新目标被准入，且并行数组保持对齐。
    task_supervisor_->SubmitDeferred("prune", MakePruneRequest(1, {"loc_a", "loc_b"}));
    WaitForAsyncSubmits(2);
    ASSERT_EQ(2u, AsyncSubmitCount());
    {
        std::lock_guard<std::mutex> lock{async_loc_mut};
        const auto &second = submitted_async_loc_reqs[1];
        ASSERT_EQ(1u, second.block_keys.size());
        EXPECT_TRUE(second.deferred_prune_generation.has_value());
        ASSERT_EQ(1u, second.location_ids.size());
        EXPECT_EQ((std::vector<std::string>{"loc_b"}), second.location_ids[0]);
    }

    ReleaseAsyncPromises();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    size_t before = AsyncSubmitCount();
    while (std::chrono::steady_clock::now() < deadline) {
        task_supervisor_->SubmitDeferred("prune", MakePruneRequest(1, {"loc_a"}));
        if (AsyncSubmitCount() > before) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    EXPECT_GT(AsyncSubmitCount(), before);
    ReleaseAsyncPromises();
}

// 超过在途上限即整批丢弃，并回滚已插入的 pending：随后的小批请求仍能准入。
TEST_F(ReclaimerTaskSupervisorTest, TestSubmitDeferredShedsOverLocationCap) {
    async_loc_hold = true;
    std::vector<std::string> many;
    many.reserve(65537);
    for (size_t i = 0; i < 65537; ++i) {
        many.push_back("loc_" + std::to_string(i));
    }
    task_supervisor_->SubmitDeferred("prune", MakePruneRequest(2, many));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(0u, AsyncSubmitCount());

    task_supervisor_->SubmitDeferred("prune", MakePruneRequest(2, {"loc_0"}));
    WaitForAsyncSubmits(1);
    EXPECT_EQ(1u, AsyncSubmitCount());
    ReleaseAsyncPromises();
}

// 后台准入被拒（executor 已停止）时回滚 pending，否则该目标会被永久去重挡住。
TEST_F(ReclaimerTaskSupervisorTest, TestSubmitDeferredRejectedRollsBackPending) {
    async_loc_accepted = false;
    task_supervisor_->SubmitDeferred("prune", MakePruneRequest(3, {"loc_c"}));
    WaitForAsyncSubmits(1);
    ASSERT_EQ(1u, AsyncSubmitCount());

    task_supervisor_->SubmitDeferred("prune", MakePruneRequest(3, {"loc_c"}));
    WaitForAsyncSubmits(2);
    EXPECT_EQ(2u, AsyncSubmitCount());
}

// 立即完成的延迟准入经 ready 标志结算，pending 随之清空。
TEST_F(ReclaimerTaskSupervisorTest, TestSubmitDeferredCompletesViaReadyFlag) {
    task_supervisor_->SubmitDeferred("prune", MakePruneRequest(4, {"loc_d"}));
    WaitForAsyncSubmits(1);
    ASSERT_EQ(1u, AsyncSubmitCount());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (std::chrono::steady_clock::now() < deadline) {
        task_supervisor_->SubmitDeferred("prune", MakePruneRequest(4, {"loc_d"}));
        if (AsyncSubmitCount() >= 2u) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    EXPECT_GE(AsyncSubmitCount(), 2u);
}
