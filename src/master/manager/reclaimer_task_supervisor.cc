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

ErrorCode ReclaimerTaskSupervisor::Submit(const std::string &trace_id, CacheMetaDelRequest &&request) {
    auto cell = std::make_shared<ReclaimerTaskSupervisorCell>();
    cell->trace_id = trace_id;
    cell->instance_id = request.instance_id;
    ErrorCode admission_ec = EC_OK;
    cell->result = schedule_plan_executor_->Submit(request, &admission_ec);
    if (!cell->result.valid()) {
        KVCM_LOG_ERROR("Submit CacheMetaDelRequest instance_id[%s] trace_id[%s] failed",
                       request.instance_id.c_str(),
                       trace_id.c_str());
        return EC_ERROR;
    }
    cell_queue_->Push(cell);
    return admission_ec;
}

void ReclaimerTaskSupervisor::SubmitRemoveCache(const std::string &trace_id,
                                                CacheMetaDelRequest request,
                                                std::function<void(ErrorCode)> done) {
    auto cell = std::make_shared<ReclaimerTaskSupervisorCell>();
    cell->trace_id = trace_id;
    cell->instance_id = request.instance_id;
    schedule_plan_executor_->SubmitRemoveCache(
        std::move(request),
        [queue = cell_queue_, cell, done = std::move(done)](ErrorCode ec, std::future<PlanExecuteResult> result) {
            if (result.valid()) {
                cell->result = std::move(result);
                try {
                    queue->Push(cell);
                } catch (...) {
                    KVCM_LOG_ERROR("Cannot track RemoveCache result, instance[%s]", cell->instance_id.c_str());
                    ec = EC_ERROR;
                }
            }
            done(ec);
        });
}

void ReclaimerTaskSupervisor::Submit(const std::string &trace_id, CacheLocationDelRequest &&request) {
    auto cell = std::make_shared<ReclaimerTaskSupervisorCell>();
    cell->trace_id = trace_id;
    cell->instance_id = request.instance_id;
    cell->result = schedule_plan_executor_->Submit(request);
    if (cell->result.valid()) {
        cell_queue_->Push(cell);
    } else {
        KVCM_LOG_ERROR("Submit CacheLocationDelRequest instance_id[%s] trace_id[%s] failed",
                       request.instance_id.c_str(),
                       trace_id.c_str());
    }
}

void ReclaimerTaskSupervisor::ErasePending(const std::vector<std::tuple<std::string, int64_t, std::string>> &targets) {
    if (targets.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(pending_mutex_);
    for (const auto &target : targets) {
        pending_targets_.erase(target);
    }
}

void ReclaimerTaskSupervisor::SubmitDeferred(const std::string &trace_id, CacheLocationDelRequest &&request) {
    const auto generation = schedule_plan_executor_->Deletes().Generation();
    if (!schedule_plan_executor_->Deletes().Accepting(generation)) {
        return;
    }
    request.deferred_prune_generation = generation;
    // 上限按 worker 数 × 每批 location 数估算（64 × 1000）；每条期望值 JSON 约 1KiB，
    // 因此在途期望值驻留不超过约 64MiB。超限整批丢弃，由后续读写与 GC 重扫重新发现。
    constexpr size_t kMaxPendingPruneLocations = 65536;
    const bool has_expected = !request.expected_location_values.empty();
    if (request.block_keys.size() != request.location_ids.size() ||
        (has_expected && request.expected_location_values.size() != request.block_keys.size())) {
        KVCM_LOG_ERROR("deferred delete request shape mismatch, instance_id[%s] trace_id[%s]",
                       request.instance_id.c_str(),
                       trace_id.c_str());
        return;
    }
    for (size_t i = 0; has_expected && i < request.block_keys.size(); ++i) {
        if (request.expected_location_values[i].size() != request.location_ids[i].size()) {
            KVCM_LOG_ERROR("deferred delete expectation shape mismatch, instance_id[%s] trace_id[%s]",
                           request.instance_id.c_str(),
                           trace_id.c_str());
            return;
        }
    }

    std::vector<std::tuple<std::string, int64_t, std::string>> claimed;
    {
        std::lock_guard<std::mutex> lock(pending_mutex_);
        std::vector<int64_t> kept_keys;
        std::vector<std::vector<std::string>> kept_ids;
        std::vector<std::vector<std::string>> kept_values;
        for (size_t i = 0; i < request.block_keys.size(); ++i) {
            std::vector<std::string> ids;
            std::vector<std::string> values;
            for (size_t j = 0; j < request.location_ids[i].size(); ++j) {
                auto target = std::make_tuple(request.instance_id, request.block_keys[i], request.location_ids[i][j]);
                if (!pending_targets_.insert(target).second) {
                    continue; // 同一目标已在途，重复准入只会做白工
                }
                claimed.push_back(std::move(target));
                ids.push_back(request.location_ids[i][j]);
                if (has_expected) {
                    values.push_back(request.expected_location_values[i][j]);
                }
            }
            if (ids.empty()) {
                continue;
            }
            kept_keys.push_back(request.block_keys[i]);
            kept_ids.push_back(std::move(ids));
            if (has_expected) {
                kept_values.push_back(std::move(values));
            }
        }
        if (claimed.empty()) {
            return;
        }
        if (pending_targets_.size() > kMaxPendingPruneLocations) {
            for (const auto &target : claimed) {
                pending_targets_.erase(target);
            }
            KVCM_INTERVAL_LOG_WARN(10,
                                   "deferred delete admission shed, instance_id[%s] trace_id[%s] pending[%zu]",
                                   request.instance_id.c_str(),
                                   trace_id.c_str(),
                                   pending_targets_.size());
            return;
        }
        request.block_keys = std::move(kept_keys);
        request.location_ids = std::move(kept_ids);
        if (has_expected) {
            request.expected_location_values = std::move(kept_values);
        }
    }

    // kSystem 与同步 Submit 的类别一致；kReclaim 优先级更高，会压住 prune 准入。
    auto submitted = schedule_plan_executor_->SubmitAsync(request, ScheduleTaskClass::kSystem);
    if (!submitted.accepted || !submitted.future.valid()) {
        ErasePending(claimed);
        KVCM_LOG_ERROR("SubmitDeferred CacheLocationDelRequest instance_id[%s] trace_id[%s] failed",
                       request.instance_id.c_str(),
                       trace_id.c_str());
        return;
    }
    auto cell = std::make_shared<ReclaimerTaskSupervisorCell>();
    cell->trace_id = trace_id;
    cell->instance_id = request.instance_id;
    cell->result = std::move(submitted.future);
    cell->ready = std::move(submitted.ready);
    cell->admitted_targets = std::move(claimed);
    cell_queue_->Push(cell);
}

void ReclaimerTaskSupervisor::WorkLoop() {
    while (!stop_.load(std::memory_order_relaxed)) {
        std::vector<std::shared_ptr<ReclaimerTaskSupervisorCell>> sweep;
        std::shared_ptr<ReclaimerTaskSupervisorCell> cell;
        while (cell_queue_->Pop(&cell)) {
            sweep.push_back(std::move(cell));
        }
        if (sweep.empty()) {
            std::this_thread::sleep_for(kDefaultSupervisorSleepTime);
            continue;
        }
        bool progressed = false;
        for (const auto &entry : sweep) {
            // 延迟准入用 ready 标志轮询，避免 future 的 futex 定时器开销；
            // 同步 Submit 的 cell 没有 ready，保留原来的短等待。
            const auto status = entry->ready != nullptr ? PollAsyncDeleteStatus(entry->result, entry->ready)
                                                        : entry->result.wait_for(kDefaultFutureWaitTime);
            if (status == std::future_status::ready) {
                auto del_result = entry->result.get();
                KVCM_LOG_INFO("delete task finish : instance_id[%s] trace_id [%s] ec[%d] message[%s]",
                              entry->instance_id.c_str(),
                              entry->trace_id.c_str(),
                              del_result.status,
                              del_result.error_message.c_str());
                ErasePending(entry->admitted_targets);
                progressed = true;
            } else {
                cell_queue_->Push(entry);
            }
        }
        if (!progressed) {
            std::this_thread::sleep_for(kDefaultSupervisorSleepTime);
        }
    }
}

} // namespace kv_cache_manager
