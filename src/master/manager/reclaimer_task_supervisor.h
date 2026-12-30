#pragma once

#include <atomic>
#include <autil/LockFreeQueue.h>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "src/master/manager/schedule_plan_executor.h"

namespace kv_cache_manager {

class ReclaimerTaskSupervisor {
public:
    explicit ReclaimerTaskSupervisor(std::shared_ptr<SchedulePlanExecutor> schedule_plan_executor);
    ~ReclaimerTaskSupervisor();
    void Start();
    ErrorCode Submit(const std::string &trace_id, CacheMetaDelRequest &&request);
    void
    SubmitRemoveCache(const std::string &trace_id, CacheMetaDelRequest request, std::function<void(ErrorCode)> done);
    void Submit(const std::string &trace_id, CacheLocationDelRequest &&request);
    // 准入含权威预读与 Sync，放到后台 worker 执行，调用线程只付入队代价。
    // 有界：在途目标 location 数超过上限即整批丢弃。丢弃是安全的——缺失条件会被
    // 后续读写重新发现，GC 每轮也会重扫。同一 (instance, block, location) 已在途时去重。
    void SubmitDeferred(const std::string &trace_id, CacheLocationDelRequest &&request);

private:
    struct ReclaimerTaskSupervisorCell {
        std::string trace_id;
        std::string instance_id;
        std::future<PlanExecuteResult> result;
        // 延迟准入携带 ready 标志，避免 std::future::wait_for(0) 的 futex 定时器开销。
        std::shared_ptr<std::atomic<bool>> ready;
        std::vector<std::tuple<std::string, int64_t, std::string>> admitted_targets;
    };

    void Stop();
    void WorkLoop();
    void ErasePending(const std::vector<std::tuple<std::string, int64_t, std::string>> &targets);

    // A completion can race supervisor shutdown. It needs only the queue, not
    // the supervisor or a strong reference back to the scheduler.
    using CellQueue = autil::LockFreeQueue<std::shared_ptr<ReclaimerTaskSupervisorCell>>;
    std::shared_ptr<CellQueue> cell_queue_ = std::make_shared<CellQueue>();
    std::shared_ptr<SchedulePlanExecutor> schedule_plan_executor_;
    std::thread supervisor_;
    std::atomic_bool stop_ = false;
    std::mutex pending_mutex_;
    std::set<std::tuple<std::string, int64_t, std::string>> pending_targets_;
};

} // namespace kv_cache_manager
