#include "src/master/manager/reclaimer_task_supervisor.h"

#include <assert.h>
#include <chrono>

#include "src/master/common/logger.h"

namespace kv_cache_manager {

namespace {
constexpr auto kDefaultSupervisorSleepTime = std::chrono::milliseconds(100);
constexpr auto kDefaultFutureWaitTime = std::chrono::microseconds(200);
} // namespace

ReclaimerTaskSupervisor::ReclaimerTaskSupervisor(std::shared_ptr<SchedulePlanExecutor> schedule_plan_executor)
    : schedule_plan_executor_(schedule_plan_executor) {
    assert(schedule_plan_executor_);
}

ReclaimerTaskSupervisor::~ReclaimerTaskSupervisor() { Stop(); }

void ReclaimerTaskSupervisor::Start() {
    supervisor_ = std::thread([this]() { this->WorkLoop(); });
}

void ReclaimerTaskSupervisor::Stop() {
    stop_.store(true, std::memory_order_relaxed);
    if (supervisor_.joinable()) {
        supervisor_.join();
    }
}

void ReclaimerTaskSupervisor::Submit(const std::string &trace_id, CacheMetaDelRequest &&request) {
    auto cell = std::make_shared<ReclaimerTaskSupervisorCell>();
    cell->trace_id = trace_id;
    cell->instance_id = request.instance_id;
    cell->result = schedule_plan_executor_->Submit(request);
    if (cell->result.valid()) {
        cell_queue_.Push(cell);
    } else {
        KVCM_LOG_ERROR("Submit CacheMetaDelRequest instance_id[%s] trace_id[%s] failed",
                       request.instance_id.c_str(),
                       trace_id.c_str());
    }
}

void ReclaimerTaskSupervisor::Submit(const std::string &trace_id, CacheLocationDelRequest &&request) {
    auto cell = std::make_shared<ReclaimerTaskSupervisorCell>();
    cell->trace_id = trace_id;
    cell->instance_id = request.instance_id;
    cell->result = schedule_plan_executor_->Submit(request);
    if (cell->result.valid()) {
        cell_queue_.Push(cell);
    } else {
        KVCM_LOG_ERROR("Submit CacheLocationDelRequest instance_id[%s] trace_id[%s] failed",
                       request.instance_id.c_str(),
                       trace_id.c_str());
    }
}

bool ReclaimerTaskSupervisor::ConsumeNext(bool wait) {
    std::shared_ptr<ReclaimerTaskSupervisorCell> cell;
    if (cell_queue_.Empty() || !cell_queue_.Pop(&cell)) {
        return false;
    }
    if (!wait && cell->result.wait_for(kDefaultFutureWaitTime) != std::future_status::ready) {
        cell_queue_.Push(cell);
        return true;
    }
    try {
        auto del_result = cell->result.get();
        KVCM_LOG_INFO("delete task finish : instance_id[%s] trace_id [%s] ec[%d] message[%s]",
                      cell->instance_id.c_str(),
                      cell->trace_id.c_str(),
                      del_result.status,
                      del_result.error_message.c_str());
    } catch (const std::future_error &e) {
        // A broken promise must not prevent the remaining deletes from draining.
        KVCM_LOG_ERROR("delete task completion failed instance_id[%s] trace_id[%s]: %s",
                       cell->instance_id.c_str(),
                       cell->trace_id.c_str(),
                       e.what());
    }
    return true;
}

void ReclaimerTaskSupervisor::Drain() {
    std::lock_guard lock(consumer_mutex_);
    while (ConsumeNext(true)) {
    }
}

void ReclaimerTaskSupervisor::WorkLoop() {
    while (!stop_.load(std::memory_order_relaxed)) {
        {
            std::lock_guard lock(consumer_mutex_);
            if (ConsumeNext(false)) {
                continue;
            }
        }
        std::this_thread::sleep_for(kDefaultSupervisorSleepTime);
    }
}

} // namespace kv_cache_manager
