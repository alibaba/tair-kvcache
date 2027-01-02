#include "src/master/manager/cache_reclaimer.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/cache_reclaim_strategy.h"
#include "src/master/config/effective_quota.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_group_quota.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/kv_meta_instance.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/migration_strategy.h"
#include "src/master/config/quota_config.h"
#include "src/master/config/registry_manager.h"
#include "src/master/config/trigger_strategy.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/event/event_manager.h"
#include "src/master/event/spec_events/cache_reclaim_event.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/manager/meta_searcher_manager.h"
#include "src/master/manager/migration_manager.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/manager/write_location_manager.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

#define LOG_WITH_TRACE(LEVEL, format, args...)                                                                         \
    do {                                                                                                               \
        KVCM_LOG_##LEVEL("trace_id [%s] | " format, request_context->trace_id().c_str(), ##args);                      \
    } while (0)

#define LOG_WITH_GR(LEVEL, format, args...)                                                                            \
    do {                                                                                                               \
        KVCM_LOG_##LEVEL("trace_id [%s] | instance_group [%s] | " format,                                              \
                         request_context->trace_id().c_str(),                                                          \
                         ins_gr.c_str(),                                                                               \
                         ##args);                                                                                      \
    } while (0)

#define LOG_WITH_ID(LEVEL, format, args...)                                                                            \
    do {                                                                                                               \
        KVCM_LOG_##LEVEL("trace_id [%s] | instance_id [%s] | instance_group [%s] | " format,                           \
                         request_context->trace_id().c_str(),                                                          \
                         ins_id.c_str(),                                                                               \
                         ins_gr.c_str(),                                                                               \
                         ##args);                                                                                      \
    } while (0)

#define INTERVAL_LOG_WITH_ID(LEVEL, interval, format, args...)                                                         \
    do {                                                                                                               \
        KVCM_INTERVAL_LOG_##LEVEL(interval,                                                                            \
                                  "trace_id [%s] | instance_id [%s] | instance_group [%s] | " format,                  \
                                  request_context->trace_id().c_str(),                                                 \
                                  ins_id.c_str(),                                                                      \
                                  ins_gr.c_str(),                                                                      \
                                  ##args);                                                                             \
    } while (0)

#define DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(name) DEFINE_METRICS_NAME_(CacheReclaimer, cache_reclaimer, name)

#define REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(name)                                                             \
    REGISTER_METRICS_COUNTER_(metrics_registry_, cache_reclaimer, name)

#define REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(name)                                                               \
    REGISTER_METRICS_GAUGE_(metrics_registry_, cache_reclaimer, name)

DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_cron_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_job_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(block_submit_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(location_submit_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(block_del_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(location_del_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(credit_timeout_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(pending_limit_reject_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(free_busy_retry_attempt_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(free_busy_reject_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(free_busy_budget_skip_location_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(duplicate_pending_location_filtered_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(maintenance_touch_key_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_no_progress_backoff_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(delete_submit_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(delete_complete_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(delete_fail_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(migration_copy_submitted_total);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(migration_mark_submitted_total);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_plan_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_planned_batch_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_planned_sample_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_zero_weight_skip_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_plan_truncated_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_plan_truncated_instance_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_item_capped_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_sampling_size_normalized_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_rotation_resume_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_rotation_advance_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_plan_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_partial_plan_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_plan_failure_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_eligible_instance_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_started_instance_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_collected_instance_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_skipped_instance_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_failed_instance_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_sampled_key_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_unique_sampled_key_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_eligibility_read_key_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_eligibility_read_batch_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_candidate_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_selected_block_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_submitted_block_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_invalid_time_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_delete_request_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_request_limit_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_watermark_stop_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_scope_change_stop_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_backpressure_stop_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_deadline_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_collect_duration_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_sort_duration_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(group_lru_submit_duration_us);

DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_cron_duration_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_quota_duration_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_job_duration_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_res_duration_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_lru_sample_duration_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_lru_batch_duration_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_lru_filter_duration_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_lru_submit_duration_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(pending_delete_handler_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(pending_location_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(pending_delete_bytes);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(credited_delete_bytes);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(predicted_deleted_key_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(oldest_pending_request_age_ms);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(free_busy_reserved_bytes);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_effective_instance_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_planned_instance_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_sampled_instance_count);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(fair_submitted_instance_count);

DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_batch_lru_age_min_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_batch_lru_age_max_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_batch_lru_age_avg_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_batch_create_age_min_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_batch_create_age_max_us);
DEFINE_METRICS_NAME_FOR_CACHE_RECLAIMER(reclaim_batch_create_age_avg_us);

void CacheReclaimer::AgeStats::Clear() {
    min_us = 0;
    max_us = 0;
    avg_us = 0;
}

const std::string CacheReclaimer::kTraceIDPrefix{"cache_reclaimer_internal_trace_"};

inline std::string CacheReclaimer::GenTraceID() {
    // generate a random 64-bit unsigned integer
    thread_local std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<std::uint64_t> dis;

    const std::uint64_t rand_val = dis(rng);

    // convert to hexadecimal string representation
    std::stringstream ss;
    ss << kTraceIDPrefix << std::right << std::setfill('0') << std::setw(16) << std::hex << std::noshowbase << rand_val;

    return ss.str();
}

// instance group key & storage usage data
struct CacheReclaimer::GroupUsageData {
    std::size_t grp_used_key_cnt_;
    std::size_t grp_max_key_cnt_;
    std::size_t grp_used_byte_sz_;

    GroupUsageData();
    ~GroupUsageData() = default;

    [[nodiscard]] std::size_t GetGroupUsageByType(const DataStorageType &type) const noexcept;
    void AddGroupUsageByType(const DataStorageType &type, std::size_t value) noexcept;

private:
    using array_t_ = std::array<std::size_t, static_cast<std::size_t>(DataStorageType::COUNT)>;
    using size_t_ = array_t_::size_type;

    // group storage usage data array aggregated by storage type
    // slot 0: DATA_STORAGE_TYPE_UNKNOWN **UNUSED**
    // slot 1: DATA_STORAGE_TYPE_HF3FS usage data
    // slot 2: DATA_STORAGE_TYPE_MOONCAKE usage data
    // slot 3: DATA_STORAGE_TYPE_TAIR_MEMPOOL usage data
    // slot 4: DATA_STORAGE_TYPE_NFS usage data
    // slot 5: DATA_STORAGE_TYPE_VCNS_HF3FS **UNUSED** (merged into HF3FS)
    // slot 6: DATA_STORAGE_TYPE_DUMMY usage data (testing only)
    // slot 7: DATA_STORAGE_TYPE_EVENT_REPORT_L1P5 usage data
    // slot 8: DATA_STORAGE_TYPE_EVENT_REPORT_L2 usage data
    // slot 9: DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD usage data
    array_t_ grp_storage_usage_by_type_;
};

CacheReclaimer::GroupUsageData::GroupUsageData()
    : grp_used_key_cnt_(0), grp_max_key_cnt_(0), grp_used_byte_sz_(0), grp_storage_usage_by_type_{} {
    grp_storage_usage_by_type_.fill(0);
}

std::size_t CacheReclaimer::GroupUsageData::GetGroupUsageByType(const DataStorageType &type) const noexcept {
    const size_t_ idx = ToIndex(ToBaseType(type));
    if (idx >= grp_storage_usage_by_type_.size()) {
        KVCM_LOG_WARN("data storage type to index out of range, array size: [%zu], type as index: [%zu]",
                      grp_storage_usage_by_type_.size(),
                      idx);
        return 0;
    }
    return grp_storage_usage_by_type_.at(idx);
}

void CacheReclaimer::GroupUsageData::AddGroupUsageByType(const DataStorageType &type,
                                                         const std::size_t value) noexcept {
    const size_t_ idx = ToIndex(ToBaseType(type));
    if (idx >= grp_storage_usage_by_type_.size()) {
        KVCM_LOG_WARN("data storage type to index out of range, array size: [%zu], type as index: [%zu]",
                      grp_storage_usage_by_type_.size(),
                      idx);
        return;
    }
    grp_storage_usage_by_type_.at(idx) += value;
}

std::uint64_t CacheReclaimer::SaturatingSub(const std::uint64_t lhs, const std::uint64_t rhs) noexcept {
    return lhs > rhs ? lhs - rhs : 0;
}

std::uint64_t CacheReclaimer::SaturatingAdd(const std::uint64_t lhs, const std::uint64_t rhs) noexcept {
    const auto max = std::numeric_limits<std::uint64_t>::max();
    return rhs > max - lhs ? max : lhs + rhs;
}

CacheReclaimer::BytesByStorageType
CacheReclaimer::GetCreditedDeleteBytes(const std::string &instance_group) const noexcept {
    const auto it = credited_delete_bytes_by_group_.find(instance_group);
    return it == credited_delete_bytes_by_group_.end() ? BytesByStorageType{} : it->second;
}

std::uint64_t CacheReclaimer::GetPredictedDeletedKeys(const std::string &instance_group) const noexcept {
    const auto it = predicted_deleted_keys_by_group_.find(instance_group);
    return it == predicted_deleted_keys_by_group_.end() ? 0 : it->second;
}

void CacheReclaimer::AddDeleteHandlerState(std::forward_list<DeleteHandler> &staged) noexcept {
    const auto &handler = staged.front();
    size_t duplicates = 0;
    pending_locations_.InsertBatch(handler.ins_id_, handler.pending_locations_, [&](const auto &) { ++duplicates; });
    if (duplicates) {
        KVCM_LOG_ERROR("duplicate pending locations admitted, instance [%s], group [%s], batch [%zu], duplicates [%zu]",
                       handler.ins_id_.c_str(),
                       handler.ins_gr_.c_str(),
                       handler.pending_locations_.size(),
                       duplicates);
    }

    // Publish only after all pending shards are visible. An already-ready
    // Future can now be harvested without racing an unfinished insertion.
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (handler.index_budget_) {
        ++index_rounds_.at(handler.index_budget_).pending;
    }
    delete_handlers_.splice_after(delete_handlers_.before_begin(), staged);
    for (std::size_t idx = 0; idx < handler.bytes_by_type_.size(); ++idx) {
        const auto type = static_cast<DataStorageType>(idx);
        if (type != DataStorageType::DATA_STORAGE_TYPE_UNKNOWN &&
            type != DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS && handler.bytes_by_type_[idx] != 0) {
            auto &credited_bytes = credited_delete_bytes_by_group_[handler.ins_gr_];
            credited_bytes[idx] = SaturatingAdd(credited_bytes[idx], handler.bytes_by_type_[idx]);
        }
        if (handler.location_counts_by_type_[idx] == 0 && handler.bytes_by_type_[idx] == 0) {
            continue;
        }
        auto &pending_quota = pending_quota_by_group_type_[{handler.ins_gr_, type}];
        pending_quota.location_count =
            SaturatingAdd(pending_quota.location_count, handler.location_counts_by_type_[idx]);
        pending_quota.bytes = SaturatingAdd(pending_quota.bytes, handler.bytes_by_type_[idx]);
    }
    if (handler.predicted_deleted_keys_ != 0) {
        auto &predicted_keys = predicted_deleted_keys_by_group_[handler.ins_gr_];
        predicted_keys = SaturatingAdd(predicted_keys, handler.predicted_deleted_keys_);
    }
    pending_delete_handler_count_ = SaturatingAdd(pending_delete_handler_count_, 1);
    for (const auto bytes : handler.bytes_by_type_) {
        pending_delete_bytes_ = SaturatingAdd(pending_delete_bytes_, bytes);
    }
}

void CacheReclaimer::DisableCredit(DeleteHandler &handler) noexcept {
    if (!handler.credit_enabled_) {
        return;
    }

    auto credited_it = credited_delete_bytes_by_group_.find(handler.ins_gr_);
    if (credited_it != credited_delete_bytes_by_group_.end()) {
        bool all_zero = true;
        for (std::size_t idx = 0; idx < credited_it->second.size(); ++idx) {
            credited_it->second[idx] = SaturatingSub(credited_it->second[idx], handler.bytes_by_type_[idx]);
            all_zero = all_zero && credited_it->second[idx] == 0;
        }
        if (all_zero) {
            credited_delete_bytes_by_group_.erase(credited_it);
        }
    }

    auto predicted_it = predicted_deleted_keys_by_group_.find(handler.ins_gr_);
    if (predicted_it != predicted_deleted_keys_by_group_.end()) {
        predicted_it->second = SaturatingSub(predicted_it->second, handler.predicted_deleted_keys_);
        if (predicted_it->second == 0) {
            predicted_deleted_keys_by_group_.erase(predicted_it);
        }
    }

    handler.credit_enabled_ = false;
}

void CacheReclaimer::ReleaseDeleteHandlerState(DeleteHandler &handler) noexcept {
    DisableCredit(handler);
    for (std::size_t idx = 0; idx < handler.location_counts_by_type_.size(); ++idx) {
        if (handler.location_counts_by_type_[idx] == 0 && handler.bytes_by_type_[idx] == 0) {
            continue;
        }
        const auto key = GroupStorageTypeKey{handler.ins_gr_, static_cast<DataStorageType>(idx)};
        auto pending_it = pending_quota_by_group_type_.find(key);
        if (pending_it == pending_quota_by_group_type_.end()) {
            continue;
        }
        pending_it->second.location_count =
            SaturatingSub(pending_it->second.location_count, handler.location_counts_by_type_[idx]);
        pending_it->second.bytes = SaturatingSub(pending_it->second.bytes, handler.bytes_by_type_[idx]);
        if (pending_it->second.location_count == 0 && pending_it->second.bytes == 0) {
            pending_quota_by_group_type_.erase(pending_it);
        }
    }
    pending_delete_handler_count_ = SaturatingSub(pending_delete_handler_count_, 1);
    for (const auto bytes : handler.bytes_by_type_) {
        pending_delete_bytes_ = SaturatingSub(pending_delete_bytes_, bytes);
    }
}

void CacheReclaimer::RecordPendingLimitReject(const std::string &instance_group,
                                              const std::string &storage_type_scope) noexcept {
    METRICS_(cache_reclaimer, pending_limit_reject_count) += 1;
    if (metrics_registry_ == nullptr) {
        return;
    }
    try {
        metrics_registry_->GetCounter(
            METRICS_NAME_(cache_reclaimer, pending_limit_reject_count),
            MetricsTags{{"instance_group", instance_group}, {"storage_type", storage_type_scope}}) += 1;
    } catch (const std::exception &e) {
        KVCM_LOG_WARN("record tagged pending-limit metric failed: %s", e.what());
    } catch (...) {
        KVCM_LOG_WARN("record tagged pending-limit metric failed with unknown exception");
    }
}

void CacheReclaimer::UpdateAsyncDeleteMetrics() noexcept {
    // Serialize tagged reports, but keep registry operations outside state_mutex_.
    std::lock_guard<std::mutex> report_lock(metrics_mutex_);
    struct Usage {
        GroupStorageTypeKey key;
        uint64_t credit;
        PendingQuota quota;
    };
    std::vector<Usage> usage;
    std::vector<std::pair<std::string, uint64_t>> predicted;
    uint64_t handlers, pending_bytes, oldest_age_ms = 0, credited_bytes = 0, predicted_keys = 0;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        handlers = pending_delete_handler_count_;
        pending_bytes = pending_delete_bytes_;
        const auto now = std::chrono::steady_clock::now();
        for (const auto &handler : delete_handlers_) {
            const auto age = std::chrono::duration_cast<std::chrono::milliseconds>(now - handler.submitted_at_).count();
            if (age > 0)
                oldest_age_ms = std::max(oldest_age_ms, static_cast<uint64_t>(age));
        }
        usage.reserve(pending_quota_by_group_type_.size());
        for (const auto &[key, quota] : pending_quota_by_group_type_) {
            const auto credit = credited_delete_bytes_by_group_.find(key.instance_group);
            const auto bytes =
                credit == credited_delete_bytes_by_group_.end() ? 0 : credit->second[ToIndex(key.storage_type)];
            credited_bytes = SaturatingAdd(credited_bytes, bytes);
            usage.push_back({key, bytes, quota});
        }
        predicted.assign(predicted_deleted_keys_by_group_.begin(), predicted_deleted_keys_by_group_.end());
    }
    for (const auto &entry : predicted) {
        predicted_keys = SaturatingAdd(predicted_keys, entry.second);
    }
    METRICS_(cache_reclaimer, pending_delete_handler_count) = static_cast<double>(handlers);
    METRICS_(cache_reclaimer, pending_location_count) = static_cast<double>(pending_locations_.size());
    METRICS_(cache_reclaimer, pending_delete_bytes) = static_cast<double>(pending_bytes);
    METRICS_(cache_reclaimer, credited_delete_bytes) = static_cast<double>(credited_bytes);
    METRICS_(cache_reclaimer, predicted_deleted_key_count) = static_cast<double>(predicted_keys);
    METRICS_(cache_reclaimer, oldest_pending_request_age_ms) = static_cast<double>(oldest_age_ms);
    if (free_busy_resources_) {
        METRICS_(cache_reclaimer, free_busy_reject_count) += free_busy_resources_->busy_replies.exchange(0);
        METRICS_(cache_reclaimer, free_busy_retry_attempt_count) += free_busy_resources_->retry_attempts.exchange(0);
        METRICS_(cache_reclaimer, free_busy_reserved_bytes) =
            static_cast<double>(free_busy_resources_->reserved.load());
    }

    if (metrics_registry_ == nullptr) {
        return;
    }

    const auto report_type = [&](const GroupStorageTypeKey &key, uint64_t group_type_credit, PendingQuota quota) {
        const MetricsTags tags{{"instance_group", key.instance_group}, {"storage_type", ToString(key.storage_type)}};
        metrics_registry_->GetGauge(METRICS_NAME_(cache_reclaimer, credited_delete_bytes), tags) =
            static_cast<double>(group_type_credit);
        metrics_registry_->GetGauge(METRICS_NAME_(cache_reclaimer, pending_location_count), tags) =
            static_cast<double>(quota.location_count);
        metrics_registry_->GetGauge(METRICS_NAME_(cache_reclaimer, pending_delete_bytes), tags) =
            static_cast<double>(quota.bytes);
    };
    std::set<GroupStorageTypeKey> current_group_type_keys;
    for (const auto &entry : usage) {
        report_type(entry.key, entry.credit, entry.quota);
        current_group_type_keys.insert(entry.key);
    }
    for (const auto &key : reported_group_type_metric_keys_) {
        if (!current_group_type_keys.count(key))
            report_type(key, 0, {});
    }
    reported_group_type_metric_keys_ = std::move(current_group_type_keys);
    const auto report_group = [&](const std::string &name, uint64_t keys) {
        metrics_registry_->GetGauge(METRICS_NAME_(cache_reclaimer, predicted_deleted_key_count),
                                    MetricsTags{{"instance_group", name}}) = static_cast<double>(keys);
    };
    std::set<std::string> current_group_keys;
    for (const auto &[name, keys] : predicted) {
        report_group(name, keys);
        current_group_keys.insert(name);
    }
    for (const auto &name : reported_group_metric_keys_) {
        if (!current_group_keys.count(name))
            report_group(name, 0);
    }
    reported_group_metric_keys_ = std::move(current_group_keys);
}

CacheReclaimer::WaterLevelExceed::WaterLevelExceed()
    : group_bytes_water_level_exceed_(false), group_keys_water_level_exceed_(false), water_level_exceed_by_type_{} {
    water_level_exceed_by_type_.fill(false);
}

std::size_t CacheReclaimer::WaterLevelExceed::SamplingWeight(const InstanceInfo &instance,
                                                            const MetaIndexer &indexer) const noexcept {
    const auto keys = indexer.GetKeyCount();
    if (!index_water_level_exceed) {
        return keys;
    }
    // During backfill, an empty LRU can have a large persisted count and a populated
    // one can still report zero. Only resident indexes can relieve memory pressure.
    return RegistryManager::HasIndexUsage(instance) ? std::max<std::size_t>(1, keys) : 0;
}

bool CacheReclaimer::WaterLevelExceed::GetGeneralWaterLevelExceed() const noexcept {
    return group_bytes_water_level_exceed_ || group_keys_water_level_exceed_ || index_water_level_exceed;
}

bool CacheReclaimer::WaterLevelExceed::GetGroupBytesWaterLevelExceed() const noexcept {
    return group_bytes_water_level_exceed_;
}

bool CacheReclaimer::WaterLevelExceed::GetGroupKeysWaterLevelExceed() const noexcept {
    return group_keys_water_level_exceed_;
}

bool CacheReclaimer::WaterLevelExceed::GetWaterLevelExceedByType(const DataStorageType &type) const noexcept {
    const size_t_ idx = ToIndex(ToBaseType(type));
    if (idx >= water_level_exceed_by_type_.size()) {
        KVCM_LOG_WARN("data storage type to index out of range, array size: [%zu], type as index: [%zu]",
                      water_level_exceed_by_type_.size(),
                      idx);
        return false;
    }
    return water_level_exceed_by_type_.at(idx);
}

void CacheReclaimer::WaterLevelExceed::SetGroupBytesWaterLevelExceed(const bool value) noexcept {
    group_bytes_water_level_exceed_ = value;
}

void CacheReclaimer::WaterLevelExceed::SetGroupKeysWaterLevelExceed(const bool value) noexcept {
    group_keys_water_level_exceed_ = value;
}

void CacheReclaimer::WaterLevelExceed::SetWaterLevelExceedByType(const DataStorageType &type,
                                                                 const bool value) noexcept {
    const size_t_ idx = ToIndex(ToBaseType(type));
    if (idx >= water_level_exceed_by_type_.size()) {
        KVCM_LOG_WARN("data storage type to index out of range, array size: [%zu], type as index: [%zu]",
                      water_level_exceed_by_type_.size(),
                      idx);
        return;
    }
    water_level_exceed_by_type_.at(idx) = value;
}

bool CacheReclaimer::WaterLevelExceed::CheckGroupWaterLevelExceed() const noexcept {
    return GetGeneralWaterLevelExceed() || CheckStorageTypeWaterLevelExceed();
}

bool CacheReclaimer::WaterLevelExceed::CheckStorageTypeWaterLevelExceed() const noexcept {
    for (size_t_ i = 0; i != water_level_exceed_by_type_.size(); ++i) {
        if (i == static_cast<size_t_>(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN) ||
            i == static_cast<size_t_>(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS)) {
            continue;
        }
        if (water_level_exceed_by_type_.at(i)) {
            return true;
        }
    }
    return false;
}

CacheReclaimer::CacheReclaimer(const std::size_t sampling_size_total,
                               const std::size_t sampling_size_per_task,
                               const std::size_t batching_size,
                               const std::uint32_t sleep_interval_ms,
                               std::uint32_t worker_size,
                               std::shared_ptr<RegistryManager> registry_manager,
                               std::shared_ptr<MetaIndexerManager> meta_indexer_manager,
                               std::shared_ptr<MetaSearcherManager> meta_searcher_manager,
                               std::shared_ptr<SchedulePlanExecutor> sched_plan_executor,
                               std::shared_ptr<MetricsRegistry> metrics_registry,
                               std::shared_ptr<EventManager> event_manager,
                               std::shared_ptr<WriteLocationManager> write_location_manager,
                               CacheReclaimerAsyncDeleteConfig async_delete_config,
                               std::shared_ptr<MigrationManager> migration_manager,
                               CacheReclaimerGroupLruConfig group_lru_config)
    : registry_manager_(std::move(registry_manager))
    , meta_indexer_manager_(std::move(meta_indexer_manager))
    , meta_searcher_manager_(std::move(meta_searcher_manager))
    , sched_plan_executor_(std::move(sched_plan_executor))
    , metrics_registry_(std::move(metrics_registry))
    , event_manager_(std::move(event_manager))
    , write_location_manager_(std::move(write_location_manager))
    , migration_manager_(std::move(migration_manager))
    , group_lru_config_(group_lru_config)
    , job_state_flag_(false)
    , pause_flag_(false)
    , sampling_size_(sampling_size_total)
    , sampling_size_per_task_(sampling_size_per_task)
    , batching_size_(batching_size)
    , sleep_interval_ms_(sleep_interval_ms)
    , future_timeout_ms_(kFutureTimeoutMs)
    , async_delete_config_(std::move(async_delete_config))
    , free_busy_resources_(sched_plan_executor_ ? sched_plan_executor_->Deletes().resources : nullptr)
    , worker_stop_(false) {
    if (worker_size == 0) {
        worker_size = 1;
    }
    for (std::uint32_t i = 0; i != worker_size; ++i) {
        workers_.emplace_back([this] { WorkerRoutine(); });
    }
    KVCM_LOG_INFO("cache reclaimer initialized with [%u] worker(s)", worker_size);
}

CacheReclaimer::~CacheReclaimer() {
    this->Stop();

    // Serialize shutdown with the predicate check in WorkerRoutine so
    // notification cannot race with a worker entering wait().
    {
        std::lock_guard<std::mutex> lock(task_queue_mutex_);
        worker_stop_ = true;
    }
    cv_task_queue_.notify_all();

    for (auto &worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

ErrorCode CacheReclaimer::Start() noexcept {
    if (group_lru_config_.cron_thread_count == 0 || group_lru_config_.cron_thread_count > 32 ||
        group_lru_config_.max_sampling_size == 0 || group_lru_config_.max_delete_requests_per_round == 0 ||
        group_lru_config_.min_sampling_ratio == 0 ||
        (group_lru_config_.recover_sampling_ratio_pct != 0 && group_lru_config_.recover_sampling_ratio_pct < 100)) {
        KVCM_LOG_ERROR("Group LRU resource limits and sampling ratios are invalid");
        return ErrorCode::EC_BADARGS;
    }
    if (registry_manager_ == nullptr) {
        KVCM_LOG_ERROR("registry manager is nullptr");
        return ErrorCode::EC_ERROR;
    }

    if (meta_indexer_manager_ == nullptr) {
        KVCM_LOG_ERROR("meta indexer manager is nullptr");
        return ErrorCode::EC_ERROR;
    }

    if (meta_searcher_manager_ == nullptr) {
        KVCM_LOG_ERROR("meta searcher manager is nullptr");
        return ErrorCode::EC_ERROR;
    }

    if (sched_plan_executor_ == nullptr) {
        KVCM_LOG_ERROR("schedule plan executor is nullptr");
        return ErrorCode::EC_ERROR;
    }

    if (metrics_registry_ == nullptr) {
        KVCM_LOG_ERROR("metrics registry is nullptr");
        return ErrorCode::EC_ERROR;
    }

    // allow event_manager_ to be nullptr

    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(reclaim_cron_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(reclaim_job_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(block_submit_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(location_submit_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(block_del_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(location_del_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(credit_timeout_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(pending_limit_reject_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(free_busy_retry_attempt_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(free_busy_reject_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(free_busy_budget_skip_location_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(duplicate_pending_location_filtered_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(maintenance_touch_key_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(reclaim_no_progress_backoff_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(delete_submit_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(delete_complete_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(delete_fail_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(migration_copy_submitted_total);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(migration_mark_submitted_total);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_plan_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_planned_batch_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_planned_sample_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_zero_weight_skip_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_plan_truncated_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_plan_truncated_instance_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_item_capped_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_sampling_size_normalized_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_rotation_resume_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_rotation_advance_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_plan_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_partial_plan_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_plan_failure_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_eligible_instance_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_started_instance_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_collected_instance_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_skipped_instance_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_failed_instance_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_sampled_key_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_unique_sampled_key_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_eligibility_read_key_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_eligibility_read_batch_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_candidate_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_selected_block_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_submitted_block_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_invalid_time_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_delete_request_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_request_limit_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_watermark_stop_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_scope_change_stop_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_backpressure_stop_count);
    REGISTER_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_deadline_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(group_lru_collect_duration_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(group_lru_sort_duration_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(group_lru_submit_duration_us);

    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_cron_duration_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_quota_duration_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_job_duration_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_res_duration_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_lru_sample_duration_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_lru_batch_duration_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_lru_filter_duration_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_lru_submit_duration_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(pending_delete_handler_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(pending_location_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(pending_delete_bytes);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(credited_delete_bytes);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(predicted_deleted_key_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(oldest_pending_request_age_ms);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(free_busy_reserved_bytes);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(fair_effective_instance_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(fair_planned_instance_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(fair_sampled_instance_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(fair_submitted_instance_count);

    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_batch_lru_age_min_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_batch_lru_age_max_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_batch_lru_age_avg_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_batch_create_age_min_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_batch_create_age_max_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_batch_create_age_avg_us);

    {
        std::lock_guard<std::mutex> lock(schedule_mutex_);
        if (job_state_flag_) {
            KVCM_LOG_ERROR("cannot start new reclaiming job; there is already a running one");
            return ErrorCode::EC_EXIST;
        }
        job_state_flag_ = true;
        next_refresh_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(sleep_interval_ms_.load());
    }

    for (size_t i = 0; i < group_lru_config_.cron_thread_count; ++i) {
        reclaim_threads_.emplace_back([this] { ReclaimCron(); });
    }
    KVCM_LOG_INFO("cache reclaimer start OK");
    return ErrorCode::EC_OK;
}

void CacheReclaimer::Stop() noexcept {
    {
        std::lock_guard<std::mutex> lock(schedule_mutex_);
        job_state_flag_ = false;
        ++reclaim_generation_;
    }
    cv_job_state_.notify_all();
    cv_idle_.notify_all();
    for (auto &driver : reclaim_threads_) {
        driver.join();
    }
    reclaim_threads_.clear();
    WaitForIdle();
    ready_groups_.clear();
    slots_.clear();
    fair_rotation_by_group_.clear();
    group_lru_rotation_by_group_.clear();
}

bool CacheReclaimer::IsRunning() noexcept { return job_state_flag_.load(); }

void CacheReclaimer::Pause() noexcept {
    {
        std::lock_guard<std::mutex> lock(schedule_mutex_);
        pause_flag_ = true;
        ready_groups_.clear();
        ++reclaim_generation_;
    }
    cv_job_state_.notify_all();
    cv_idle_.notify_all();
}

void CacheReclaimer::WaitForIdle() noexcept {
    std::unique_lock<std::mutex> lock(schedule_mutex_);
    cv_idle_.wait(lock, [this] {
        return !refreshing_ && !active_driver_rounds_ && !in_flight_sampling_tasks_ && !active_filter_tasks_;
    });
}

void CacheReclaimer::Resume() noexcept {
    {
        std::lock_guard<std::mutex> lock(schedule_mutex_);
        if (!pause_flag_) {
            return;
        }
        // As on Start, wait one idle interval before the first snapshot.
        // Waking every driver immediately can force a recovery-budget round
        // while the newly promoted leader is still filling its Local cache.
        next_refresh_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(sleep_interval_ms_.load());
        pause_flag_ = false;
    }
    cv_job_state_.notify_all();
}

bool CacheReclaimer::IsPaused() const noexcept { return pause_flag_.load() || primary_epoch_guard_.Capture() == 0; }

std::size_t CacheReclaimer::GetSamplingSize(const RequestContext *request_context) const noexcept {
    const std::size_t sampling_size = sampling_size_.load();
    LOG_WITH_TRACE(DEBUG, "sampling size is [%zu]", sampling_size);
    return sampling_size;
}

ErrorCode CacheReclaimer::SetSamplingSize(const RequestContext *request_context,
                                          const std::size_t sampling_size) noexcept {
    if (sampling_size >= kSizeLimit) {
        LOG_WITH_TRACE(
            ERROR, "set sampling size failed: sampling_size [%zu] >= kSizeLimit [%zu]", sampling_size, kSizeLimit);
        return ErrorCode::EC_OUT_OF_RANGE;
    }
    sampling_size_.store(sampling_size);
    LOG_WITH_TRACE(DEBUG, "set sampling size [%zu]", sampling_size);
    return ErrorCode::EC_OK;
}

std::size_t CacheReclaimer::GetBatchingSize(const RequestContext *request_context) const noexcept {
    const std::size_t batching_size = batching_size_.load();
    LOG_WITH_TRACE(DEBUG, "batching size is [%zu]", batching_size);
    return batching_size;
}

ErrorCode CacheReclaimer::SetBatchingSize(const RequestContext *request_context,
                                          const std::size_t batching_size) noexcept {
    if (batching_size >= kSizeLimit) {
        LOG_WITH_TRACE(
            ERROR, "set batching size failed: batching_size [%zu] >= kSizeLimit [%zu]", batching_size, kSizeLimit);
        return ErrorCode::EC_OUT_OF_RANGE;
    }
    batching_size_.store(batching_size);
    LOG_WITH_TRACE(DEBUG, "set batching size [%zu]", batching_size);
    return ErrorCode::EC_OK;
}

std::uint32_t CacheReclaimer::GetSleepIntervalMs(const RequestContext *request_context) const noexcept {
    const std::uint32_t sleep_interval_ms = sleep_interval_ms_.load();
    LOG_WITH_TRACE(DEBUG, "sleep interval is [%u] ms", sleep_interval_ms);
    return sleep_interval_ms;
}

void CacheReclaimer::SetSleepIntervalMs(const RequestContext *request_context,
                                        const std::uint32_t sleep_interval_ms) noexcept {
    sleep_interval_ms_.store(sleep_interval_ms);
    LOG_WITH_TRACE(DEBUG, "set sleep interval to [%u] ms", sleep_interval_ms);
}

InstanceGroupQuota CacheReclaimer::GetReclaimQuota(const InstanceGroup &group) const {
    return ResolveEffectiveQuota(group, registry_manager_->data_storage_manager().get()).ForReclaim();
}

std::shared_ptr<CacheReclaimer::WaterLevelExceed>
CacheReclaimer::GetWaterLevelExceed(const RequestContext *request_context,
                                    const std::string &ins_gr,
                                    const InstanceGroupQuota &instance_group_quota,
                                    const std::shared_ptr<CacheReclaimStrategy> &reclaim_strategy,
                                    const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos,
                                    const std::shared_ptr<GroupCacheBudget> &index_budget) noexcept {
    if (!RoundActive()) {
        // fast exiting in the middle of one job round
        return nullptr;
    }

    // TODO (rui): per storage backend reclaiming is not supported due
    //             to lacking of capacity and usage info

    // NOTE: reclaim_strategy->storage_unique_name() is ignored
    //       reclaim_strategy->trigger_strategy().used_size() is ignored

    // NOTE: the trigger detecting strategy is based on:
    //       1. the entire instance group usage and capacity quota
    //       2. storage type usage and capacity quota for this group

    const auto water_level_exceed = std::make_shared<WaterLevelExceed>();

    // Keep the selected scope fixed across rechecks during planning and admission.
    if (index_budget) {
        water_level_exceed->index_budget = index_budget;
        water_level_exceed->index_water_level_exceed = index_budget->ShouldReclaim();
        return water_level_exceed;
    }

    // 1. calculate the key count and used byte size of this group
    const auto data = GetGroupUsageData(request_context, instance_infos);
    if (data == nullptr) {
        LOG_WITH_GR(ERROR, "group usage data is nullptr");
        return nullptr;
    }

    BytesByStorageType credited_bytes;
    uint64_t predicted_keys;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        credited_bytes = GetCreditedDeleteBytes(ins_gr);
        predicted_keys = GetPredictedDeletedKeys(ins_gr);
    }
    std::uint64_t total_credited_bytes = 0;
    for (const auto bytes : credited_bytes) {
        total_credited_bytes = SaturatingAdd(total_credited_bytes, bytes);
    }
    const std::uint64_t effective_group_bytes =
        SaturatingSub(static_cast<std::uint64_t>(data->grp_used_byte_sz_), total_credited_bytes);
    const std::uint64_t effective_group_keys =
        SaturatingSub(static_cast<std::uint64_t>(data->grp_used_key_cnt_), predicted_keys);

    // 2. generate the result water level exceeding array
    const double threshold_used_percentage = reclaim_strategy->trigger_strategy().used_percentage();

    // 2.1. results for each storage type
    for (const auto &storage_quota : instance_group_quota.quota_config()) {
        const auto &type = storage_quota.storage_spec();
        if (type == DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS) {
            // skip vcns_hf3fs, because it is treated as hf3fs
            continue;
        }
        if (IsEventReportStorageType(type)) {
            // EventReport metadata is not reclaimed by CacheReclaimer.
            continue;
        }

        const std::size_t type_idx = ToIndex(ToBaseType(type));
        const std::uint64_t type_credit = type_idx < credited_bytes.size() ? credited_bytes[type_idx] : 0;
        const std::uint64_t effective_type_bytes =
            SaturatingSub(static_cast<std::uint64_t>(data->GetGroupUsageByType(type)), type_credit);

        if (effective_type_bytes == 0) {
            continue;
        }

        if (storage_quota.capacity() <= 0) {
            LOG_WITH_GR(DEBUG,
                        "instance group storage type [%d] capacity quota used percentage [inf] "
                        "has reached or exceeded the threshold percentage [%f]",
                        static_cast<std::uint8_t>(type),
                        threshold_used_percentage);
            water_level_exceed->SetWaterLevelExceedByType(type, true);
            continue;
        }
        if (const double storage_type_wl =
                static_cast<double>(effective_type_bytes) / static_cast<double>(storage_quota.capacity());
            storage_type_wl + kEpsilon > threshold_used_percentage) {
            LOG_WITH_GR(DEBUG,
                        "instance group storage type [%d] capacity quota used percentage [%f] "
                        "has reached or exceeded the threshold percentage [%f]",
                        static_cast<std::uint8_t>(type),
                        storage_type_wl,
                        threshold_used_percentage);
            water_level_exceed->SetWaterLevelExceedByType(type, true);
        }
    }

    // 2.2. result for the entire instance group. Byte and key-count
    // credits are independent: credit reducing one dimension to zero
    // must not suppress the other dimension's water-level check.

    // 2.2.1. trigger_strategy:used_percent for instance group quota capacity
    if (effective_group_bytes > 0 && instance_group_quota.capacity() != -1) {
        if (instance_group_quota.capacity() <= 0) {
            // proceed as group quota capacity is 0
            LOG_WITH_GR(DEBUG,
                        "instance group capacity quota used percentage [inf] "
                        "has reached or exceeded the threshold percentage [%f]",
                        threshold_used_percentage);
            water_level_exceed->SetGroupBytesWaterLevelExceed(true);
        } else if (const double group_used_percentage = static_cast<double>(effective_group_bytes) /
                                                        static_cast<double>(instance_group_quota.capacity());
                   group_used_percentage + kEpsilon > threshold_used_percentage) {
            LOG_WITH_GR(DEBUG,
                        "instance group capacity quota used percentage [%f] "
                        "has reached or exceeded the threshold percentage [%f]",
                        group_used_percentage,
                        threshold_used_percentage);
            water_level_exceed->SetGroupBytesWaterLevelExceed(true);
        }
    }

    // 2.2.2. trigger_strategy:used_percent for group key count
    if (effective_group_keys > 0) {
        if (data->grp_max_key_cnt_ == 0) {
            LOG_WITH_GR(DEBUG,
                        "instance group total key count used percentage [inf] "
                        "has reached or exceeded the threshold percentage [%f]",
                        threshold_used_percentage);
            water_level_exceed->SetGroupKeysWaterLevelExceed(true);
        } else if (const double group_used_percentage =
                       static_cast<double>(effective_group_keys) / static_cast<double>(data->grp_max_key_cnt_);
                   group_used_percentage + kEpsilon > threshold_used_percentage) {
            LOG_WITH_GR(DEBUG,
                        "instance group total key count used percentage [%f] "
                        "has reached or exceeded the threshold percentage [%f]",
                        group_used_percentage,
                        threshold_used_percentage);
            water_level_exceed->SetGroupKeysWaterLevelExceed(true);
        }
    }

    return water_level_exceed;
}

bool CacheReclaimer::IsTriggerReclaiming(const std::shared_ptr<WaterLevelExceed> &water_level_exceed) {
    if (water_level_exceed == nullptr || !water_level_exceed->CheckGroupWaterLevelExceed()) {
        return false;
    }
    return true;
}

CacheReclaimer::ReclaimAttempt CacheReclaimer::ReclaimByLRU(const std::shared_ptr<RequestContext> &request_context,
                                                            const InstanceInfoConstPtr &instance_info,
                                                            const WaterLevelExceed &water_level_exceed,
                                                            const std::int32_t delay_before_delete_ms) noexcept {
    return ReclaimByLRUImpl(request_context, instance_info, water_level_exceed, delay_before_delete_ms, false, 0, 0);
}

CacheReclaimer::ReclaimAttempt
CacheReclaimer::ReclaimByLRUWithBudget(const std::shared_ptr<RequestContext> &request_context,
                                       const InstanceInfoConstPtr &instance_info,
                                       const WaterLevelExceed &water_level_exceed,
                                       const std::int32_t delay_before_delete_ms,
                                       const std::size_t sampling_size,
                                       const std::size_t batching_size) noexcept {
    return ReclaimByLRUImpl(
        request_context, instance_info, water_level_exceed, delay_before_delete_ms, true, sampling_size, batching_size);
}

CacheReclaimer::ReclaimAttempt CacheReclaimer::ReclaimByLRUImpl(const std::shared_ptr<RequestContext> &request_context,
                                                                const InstanceInfoConstPtr &instance_info,
                                                                const WaterLevelExceed &water_level_exceed,
                                                                const std::int32_t delay_before_delete_ms,
                                                                const bool use_fair_budget,
                                                                const std::size_t sampling_size,
                                                                const std::size_t batching_size) noexcept {
    if (!RoundActive()) {
        // fast exiting in the middle of one job round
        return ReclaimAttempt::Deferred;
    }

    if (instance_info == nullptr) {
        LOG_WITH_TRACE(WARN, "instance is nullptr");
        return ReclaimAttempt::Deferred;
    }

    const std::string &ins_id = instance_info->instance_id();
    const std::string &ins_gr = instance_info->instance_group_name();

    ReclaimCandidateVector candidates;

    // 1. get the sampled block keys and the LRU timestamp info from
    // the meta indexer
    const std::int64_t begin_tp_sample = TimestampUtil::GetSteadyTimeUs();
    const bool sampled = DoKeySamplingWithSize(request_context,
                                               instance_info,
                                               sampling_size,
                                               use_fair_budget,
                                               candidates,
                                               water_level_exceed.index_water_level_exceed);
    if (!sampled) {
        LOG_WITH_ID(DEBUG, "key sampling failed");
        return ReclaimAttempt::Deferred;
    }
    METRICS_(cache_reclaimer, reclaim_lru_sample_duration_us) =
        static_cast<double>(TimestampUtil::GetSteadyTimeUs() - begin_tp_sample);
    LOG_WITH_ID(DEBUG, "[%zu] reclaim candidate(s) sampled", candidates.size());

    // init the deleting request with content to be filled later
    // here the cache location form of deleting request is used to
    // permit the cache location status aware deleting control
    CacheLocationDelRequest request;
    request.instance_id = ins_id;
    request.delay = std::chrono::milliseconds(delay_before_delete_ms);

    // 2. constitute the batch based on the LRU timestamp info
    const std::int64_t begin_tp_batch = TimestampUtil::GetSteadyTimeUs();
    AgeStats lru_age_stats;
    const bool batch_made =
        use_fair_budget
            ? MakeBatchByLRUWithSize(
                  request_context.get(), instance_info, candidates, batching_size, request.block_keys, lru_age_stats)
            : MakeBatchByLRU(request_context.get(), instance_info, candidates, request.block_keys, lru_age_stats);
    if (!batch_made) {
        LOG_WITH_ID(DEBUG, "make batch failed");
        return ReclaimAttempt::Deferred;
    }
    METRICS_(cache_reclaimer, reclaim_lru_batch_duration_us) =
        static_cast<double>(TimestampUtil::GetSteadyTimeUs() - begin_tp_batch);
    LOG_WITH_ID(DEBUG, "batch is made with size [%zu]", request.block_keys.size());
    if (request.block_keys.empty()) {
        return water_level_exceed.index_water_level_exceed && candidates.empty() ? ReclaimAttempt::EmptyIndexSample
                                                                                 : ReclaimAttempt::Deferred;
    }
    METRICS_(cache_reclaimer, reclaim_batch_lru_age_min_us) = static_cast<double>(lru_age_stats.min_us);
    METRICS_(cache_reclaimer, reclaim_batch_lru_age_max_us) = static_cast<double>(lru_age_stats.max_us);
    METRICS_(cache_reclaimer, reclaim_batch_lru_age_avg_us) = static_cast<double>(lru_age_stats.avg_us);

    if (!water_level_exceed.index_water_level_exceed) {
        return SubmitLruBatch(request_context, instance_info, water_level_exceed, request);
    }

    const auto limit = std::min(kIndexRequestKeys, batching_size_.load());
    if (!limit) {
        return ReclaimAttempt::Deferred;
    }
    const auto keys = std::move(request.block_keys);
    const auto &budget = instance_info->cache_budget();
    auto result = ReclaimAttempt::EmptyIndexSample;
    for (std::size_t i = 0; i < keys.size(); i += limit) {
        if (!RoundActive() || !budget || !budget->Group().ShouldReclaim()) {
            return result == ReclaimAttempt::Submitted ? result : ReclaimAttempt::Deferred;
        }
        request.block_keys.assign(keys.begin() + i, keys.begin() + std::min(keys.size(), i + limit));
        const auto attempt = SubmitLruBatch(request_context, instance_info, water_level_exceed, request);
        if (attempt == ReclaimAttempt::Deferred) {
            return result == ReclaimAttempt::Submitted ? result : attempt;
        }
        if (attempt == ReclaimAttempt::Submitted) {
            result = attempt;
        }
    }
    return result;
}

CacheReclaimer::ReclaimAttempt CacheReclaimer::SubmitLruBatch(const std::shared_ptr<RequestContext> &request_context,
                                                              const InstanceInfoConstPtr &instance_info,
                                                              const WaterLevelExceed &water_level_exceed,
                                                              CacheLocationDelRequest &request) noexcept {
    const auto &ins_id = instance_info->instance_id();
    const auto &ins_gr = instance_info->instance_group_name();
    // 3. inspect the cache location status for every blocks so that:
    //    a) cache locations in CLS_SERVING status
    //    b) cache locations in CLS_WRITING status *and* is orphaned
    //    are submitted to be deleted
    const std::int64_t begin_tp_filter = TimestampUtil::GetSteadyTimeUs();
    AgeStats create_age_stats;
    BytesByStorageType bytes_by_type{};
    CountsByStorageType location_counts_by_type{};
    std::uint64_t predicted_deleted_keys = 0;
    const auto indexer = meta_indexer_manager_->GetMetaIndexer(ins_id);
    const bool maintenance_read =
        indexer && indexer->PreferSingleTaskReclaimSampling(water_level_exceed.index_water_level_exceed);
    bool no_candidates = false;
    if (!FilterLocIDImpl(request_context.get(),
                         instance_info,
                         request.block_keys,
                         water_level_exceed,
                         request.location_ids,
                         bytes_by_type,
                         location_counts_by_type,
                         predicted_deleted_keys,
                         create_age_stats,
                         false,
                         maintenance_read,
                         &request,
                         &no_candidates)) {
        LOG_WITH_ID(DEBUG, "filter location ID failed");
        return ReclaimAttempt::Deferred;
    }
    METRICS_(cache_reclaimer, reclaim_lru_filter_duration_us) =
        static_cast<double>(TimestampUtil::GetSteadyTimeUs() - begin_tp_filter);
    METRICS_(cache_reclaimer, reclaim_batch_create_age_min_us) = static_cast<double>(create_age_stats.min_us);
    METRICS_(cache_reclaimer, reclaim_batch_create_age_max_us) = static_cast<double>(create_age_stats.max_us);
    METRICS_(cache_reclaimer, reclaim_batch_create_age_avg_us) = static_cast<double>(create_age_stats.avg_us);

    if (water_level_exceed.index_water_level_exceed) {
        if (no_candidates) {
            return ReclaimAttempt::EmptyIndexSample;
        }
        if (!instance_info->cache_budget()->Group().ShouldReclaim()) {
            return ReclaimAttempt::Deferred;
        }
    }
    // 4. submit the final deleting request to the executor
    const std::int64_t begin_tp_submit = TimestampUtil::GetSteadyTimeUs();
    const bool submitted = SubmitDelReq(request_context,
                                        instance_info,
                                        request,
                                        bytes_by_type,
                                        location_counts_by_type,
                                        predicted_deleted_keys,
                                        std::nullopt,
                                        water_level_exceed.index_budget);
    METRICS_(cache_reclaimer, reclaim_lru_submit_duration_us) =
        static_cast<double>(TimestampUtil::GetSteadyTimeUs() - begin_tp_submit);

    if (submitted) {
        METRICS_(cache_reclaimer, reclaim_job_count) += 1;
    }
    return submitted ? ReclaimAttempt::Submitted : ReclaimAttempt::Deferred;
}

CacheReclaimer::ReclaimAttempt CacheReclaimer::ReclaimByLFU(const std::shared_ptr<RequestContext> &request_context,
                                                            const InstanceInfoConstPtr &instance_info,
                                                            const WaterLevelExceed &water_level_exceed,
                                                            const std::int32_t delay_before_delete_ms) noexcept {
    if (!RoundActive()) {
        // fast exiting in the middle of one job round
        return ReclaimAttempt::Deferred;
    }

    // TODO: impl LFU policy
    LOG_WITH_TRACE(WARN, "LFU reclaim policy not supported yet; fall back to LRU policy");
    return ReclaimByLRU(request_context, instance_info, water_level_exceed, delay_before_delete_ms);
}

CacheReclaimer::ReclaimAttempt CacheReclaimer::ReclaimByTTL(const std::shared_ptr<RequestContext> &request_context,
                                                            const InstanceInfoConstPtr &instance_info,
                                                            const WaterLevelExceed &water_level_exceed,
                                                            const std::int32_t delay_before_delete_ms) noexcept {
    if (!RoundActive()) {
        // fast exiting in the middle of one job round
        return ReclaimAttempt::Deferred;
    }

    // TODO: impl TTL policy
    LOG_WITH_TRACE(WARN, "TTL reclaim policy not supported yet; fall back to LRU policy");
    return ReclaimByLRU(request_context, instance_info, water_level_exceed, delay_before_delete_ms);
}

thread_local const CacheReclaimer::RoundContext *CacheReclaimer::round_ = nullptr;

bool CacheReclaimer::RoundActive() const noexcept {
    return job_state_flag_ && !IsPaused() &&
           (!round_ || (round_->generation == reclaim_generation_ &&
                        sched_plan_executor_->Deletes().Generation() == round_->admission_generation));
}

std::size_t CacheReclaimer::AvailableWorkers() const noexcept {
    const auto busy = in_flight_sampling_tasks_.load() + active_filter_tasks_.load();
    return workers_.size() - std::min(workers_.size(), busy);
}

bool CacheReclaimer::WaitForWorkerUntil(std::chrono::steady_clock::time_point deadline) {
    std::unique_lock<std::mutex> lock(schedule_mutex_);
    cv_idle_.wait_until(lock, deadline, [this] { return AvailableWorkers() || !RoundActive(); });
    // Another driver can still win the slot. SubmitTask rechecks capacity.
    return RoundActive() && std::chrono::steady_clock::now() < deadline;
}

std::size_t CacheReclaimer::Parallelism(std::size_t max_slices) const noexcept {
    std::lock_guard<std::mutex> lock(schedule_mutex_);
    const auto limit =
        std::min({workers_.size() / std::max<size_t>(1, active_driver_rounds_), AvailableWorkers(), max_slices});
    size_t k = 1;
    while (k * 2 <= limit) {
        k *= 2;
    }
    return k;
}

std::size_t CacheReclaimer::LocalPartitions(std::size_t count, std::size_t max_slices) const noexcept {
    // Amortize the dispatch and heap setup over at least 256 samples per slice.
    size_t k = Parallelism(max_slices);
    while (k > 1 && count / k < 256) {
        k /= 2;
    }
    return k;
}

void CacheReclaimer::ReclaimCron() noexcept {
    using Clock = std::chrono::steady_clock;
    auto &admission = sched_plan_executor_->Deletes();
    while (IsRunning()) {
        const auto poll = std::chrono::milliseconds(std::max(1u, sleep_interval_ms_.load()));
        {
            std::unique_lock<std::mutex> lock(schedule_mutex_);
            if (!IsRunning())
                break;
            if (IsPaused() || refreshing_) {
                cv_job_state_.wait_for(lock, poll);
            } else if (ready_groups_.empty() && next_refresh_ > Clock::now()) {
                cv_job_state_.wait_until(lock, next_refresh_);
            }
        }
        if (!IsRunning())
            break;
        const auto begin_tp = TimestampUtil::GetSteadyTimeUs();
        HandleDelRes();
        METRICS_(cache_reclaimer, reclaim_res_duration_us) =
            static_cast<double>(TimestampUtil::GetSteadyTimeUs() - begin_tp);
        RoundContext round;
        const auto request_context = std::make_shared<RequestContext>(GenTraceID());
        {
            std::unique_lock<std::mutex> lock(schedule_mutex_);
            if (!IsRunning() || IsPaused() || refreshing_)
                continue;
            // Share a single Registry snapshot among all ready drivers. No
            // driver waits for a previous Group round to finish to refresh it.
            if (ready_groups_.empty()) {
                if (next_refresh_ > Clock::now())
                    continue;
                const auto generation = reclaim_generation_.load();
                const auto admission_generation = admission.Generation();
                refreshing_ = true;
                lock.unlock();
                const auto [ec, groups] = registry_manager_->ListInstanceGroup(request_context.get());
                lock.lock();
                refreshing_ = false;
                if (!IsRunning() || IsPaused() || generation != reclaim_generation_ ||
                    !admission.Accepting(admission_generation)) {
                    // A discarded refresh has no Group round to signal completion.
                    cv_idle_.notify_all();
                    cv_job_state_.notify_all();
                    continue;
                }
                const auto now = Clock::now();
                next_refresh_ = now + poll;
                if (ec != EC_OK) {
                    if (now >= next_refresh_warning_) {
                        next_refresh_warning_ = now + std::chrono::seconds(30);
                        lock.unlock();
                        LOG_WITH_TRACE(WARN, "list instance group failed, error code: [%d]", static_cast<int>(ec));
                    }
                    continue;
                }
                PruneFairRotationStates(groups);
                for (const auto &group : groups) {
                    if (!group)
                        continue;
                    auto &slot = slots_[group->name()];
                    if (slot.in_flight)
                        continue;
                    if (slot.next_run_time > now) {
                        next_refresh_ = std::min(next_refresh_, slot.next_run_time);
                    } else {
                        ready_groups_.push_back({generation, admission_generation, group});
                    }
                }
                std::stable_sort(ready_groups_.begin(), ready_groups_.end(), [&](const auto &a, const auto &b) {
                    return slots_.at(a.group->name()).next_run_time < slots_.at(b.group->name()).next_run_time;
                });
                if (ready_groups_.empty())
                    continue;
                if (ready_groups_.size() > 1)
                    cv_job_state_.notify_all();
            }
            round = std::move(ready_groups_.front());
            ready_groups_.pop_front();
            if (round.generation != reclaim_generation_ || !admission.Accepting(round.admission_generation))
                continue;
            auto &slot = slots_.at(round.group->name());
            if (slot.in_flight)
                continue;
            slot.in_flight = true;
            ++active_driver_rounds_;
        }

        round_ = &round;
        const auto result = TryReclaimOnGroup(request_context, round.group);
        round_ = nullptr;
        auto delay = result.made_progress ? 0u : sleep_interval_ms_.load();
        if (!result.made_progress && result.water_level_exceeded) {
            delay = std::max(delay, 1u);
            METRICS_(cache_reclaimer, reclaim_no_progress_backoff_count) += 1;
        }
        {
            std::lock_guard<std::mutex> lock(schedule_mutex_);
            auto &slot = slots_.at(round.group->name());
            slot.next_run_time = Clock::now() + std::chrono::milliseconds(delay);
            slot.in_flight = false;
            --active_driver_rounds_;
            if (round.generation == reclaim_generation_) {
                next_refresh_ = slots_.size() == 1 ? slot.next_run_time : std::min(next_refresh_, slot.next_run_time);
            }
        }
        cv_idle_.notify_all();

        METRICS_(cache_reclaimer, reclaim_cron_duration_us) =
            static_cast<double>(TimestampUtil::GetSteadyTimeUs() - begin_tp);
        METRICS_(cache_reclaimer, reclaim_cron_count) += 1;
    }
}

bool CacheReclaimer::DoKeySampling(const std::shared_ptr<RequestContext> &request_context,
                                   const std::shared_ptr<const InstanceInfo> &instance_info,
                                   ReclaimCandidateVector &out_candidates) noexcept {
    return DoKeySamplingWithSize(request_context, instance_info, 0, false, out_candidates);
}

bool CacheReclaimer::DoKeySamplingWithSize(const std::shared_ptr<RequestContext> &request_context,
                                           const std::shared_ptr<const InstanceInfo> &instance_info,
                                           const std::size_t total_sampling_size,
                                           const bool bounded_waves,
                                           ReclaimCandidateVector &out_candidates,
                                           const bool index_only) noexcept {
    const std::string &ins_id = instance_info->instance_id();
    const std::string &ins_gr = instance_info->instance_group_name();

    const auto meta_indexer = meta_indexer_manager_->GetMetaIndexer(ins_id);
    if (meta_indexer == nullptr) {
        LOG_WITH_ID(WARN, "meta indexer is nullptr");
        return false;
    }

    const std::size_t total_sampling_sz = bounded_waves ? total_sampling_size : sampling_size_.load();
    std::size_t sampling_sz_per_task = sampling_size_per_task_.load();
    if (total_sampling_sz == 0) {
        KVCM_LOG_ERROR("sampling size == 0");
        return false;
    }
    const std::size_t recover_per_task = group_lru_config_.recover_sampling_size_per_task;
    if (meta_indexer->IsRecovering() && sampling_sz_per_task > 0 && recover_per_task > 0) {
        sampling_sz_per_task = std::min(sampling_sz_per_task, recover_per_task);
    }
    const bool local = meta_indexer->PreferSingleTaskReclaimSampling(index_only);
    size_t partitions = 1;
    if (local) {
        const auto max_slices = round_ ? round_->group->cache_config()->reclaim_strategy()->max_slices_per_group()
                                       : CacheReclaimStrategy::kDefaultMaxSlicesPerGroup;
        partitions = LocalPartitions(total_sampling_sz, max_slices);
    }
    if (local || !sampling_sz_per_task || !meta_indexer->SupportsParallelReclaimSampling(index_only)) {
        sampling_sz_per_task = total_sampling_sz;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(future_timeout_ms_.load());
    auto cancelled = std::make_shared<std::atomic<bool>>(false);
    out_candidates.clear();
    ReclaimCandidateVector sampled;
    sampled.reserve(total_sampling_sz);
    size_t remaining = total_sampling_sz;
    uint32_t part = 0;
    while (remaining) {
        const auto available = AvailableWorkers();
        std::vector<std::future<SamplingResult>> wave;
        wave.reserve(available);
        while (wave.size() < available && remaining) {
            const size_t count = local ? total_sampling_sz / partitions + (part < total_sampling_sz % partitions)
                                       : std::min(remaining, sampling_sz_per_task);
            const ReclaimShardPartition partition{part, static_cast<uint32_t>(partitions)};
            auto future = SubmitSamplingTask([this,
                                              meta_indexer,
                                              trace = request_context->trace_id(),
                                              count,
                                              partition,
                                              index_only,
                                              bounded_waves,
                                              deadline,
                                              cancelled] {
                SamplingResult result;
                if (cancelled->load() || ((round_ || bounded_waves) && !RoundActive()) ||
                    std::chrono::steady_clock::now() >= deadline) {
                    return result;
                }
                RequestContext context(trace);
                result.ec = meta_indexer->SampleReclaimCandidates(
                    &context, count, result.candidates, false, index_only, partition);
                return result;
            });
            if (!future.valid()) {
                break;
            }
            if (local) {
                ++part;
            }
            remaining -= count;
            wave.emplace_back(std::move(future));
        }
        if (wave.empty()) {
            // Back off on initial saturation. A completed Local partition can
            // be empty, so measure progress by the remaining sampling budget.
            if (remaining == total_sampling_sz || !WaitForWorkerUntil(deadline)) {
                return false;
            }
            continue;
        }
        for (auto &future : wave) {
            if (future.wait_until(deadline) != std::future_status::ready ||
                ((round_ || bounded_waves) && !RoundActive())) {
                cancelled->store(true);
                return false;
            }
            auto result = future.get();
            if (result.ec != ErrorCode::EC_OK || (result.candidates.empty() && partitions == 1)) {
                cancelled->store(true);
                return false;
            }
            sampled.insert(sampled.end(), result.candidates.begin(), result.candidates.end());
        }
    }
    out_candidates = std::move(sampled);
    return !out_candidates.empty();
}

bool CacheReclaimer::MakeBatchByLRU(const RequestContext *request_context,
                                    const std::shared_ptr<const InstanceInfo> &instance_info,
                                    const ReclaimCandidateVector &candidates,
                                    std::vector<std::int64_t> &out_batch,
                                    AgeStats &out_lru_age_stats) const noexcept {
    const std::size_t batching_size = batching_size_.load();
    return MakeBatchByLRUWithSize(
        request_context, instance_info, candidates, batching_size, out_batch, out_lru_age_stats);
}

bool CacheReclaimer::MakeBatchByLRUWithSize(const RequestContext *request_context,
                                            const std::shared_ptr<const InstanceInfo> &instance_info,
                                            const ReclaimCandidateVector &candidates,
                                            const std::size_t batching_size,
                                            std::vector<std::int64_t> &out_batch,
                                            AgeStats &out_lru_age_stats) const noexcept {
    if (batching_size == 0) {
        out_batch.clear();
        out_lru_age_stats.Clear();
        return true;
    }

    std::vector<std::pair<std::int64_t, std::int64_t>> key_tp_vec; // vector of {key, last_access_time}
    key_tp_vec.reserve(candidates.size());
    for (const auto &candidate : candidates) {
        key_tp_vec.emplace_back(candidate.key, candidate.last_access_time_us);
    }

    // A repeated Redis key can carry a newer timestamp in a later response.
    // Collapse it before selecting the cold prefix.
    std::sort(key_tp_vec.begin(), key_tp_vec.end(), [](const auto &lhs, const auto &rhs) {
        return lhs.first != rhs.first ? lhs.first < rhs.first : lhs.second > rhs.second;
    });
    key_tp_vec.erase(std::unique(key_tp_vec.begin(),
                                 key_tp_vec.end(),
                                 [](const auto &a, const auto &b) { return a.first == b.first; }),
                     key_tp_vec.end());
    const auto effective_batch_size = std::min(batching_size, key_tp_vec.size());
    std::partial_sort(key_tp_vec.begin(),
                      key_tp_vec.begin() + effective_batch_size,
                      key_tp_vec.end(),
                      [](const auto &lhs, const auto &rhs) {
                          return std::tie(lhs.second, lhs.first) < std::tie(rhs.second, rhs.first);
                      });
    key_tp_vec.resize(effective_batch_size);
    out_batch.clear();
    out_batch.reserve(effective_batch_size);
    const int64_t now_us = TimestampUtil::GetCurrentTimeUs();
    int64_t age_sum = 0;
    int64_t age_count = 0;
    for (const auto &[key, tp] : key_tp_vec) {
        out_batch.push_back(key);
        if (tp > 0) {
            const int64_t age = now_us - tp;
            out_lru_age_stats.min_us = std::min(out_lru_age_stats.min_us, age);
            out_lru_age_stats.max_us = std::max(out_lru_age_stats.max_us, age);
            age_sum += age;
            ++age_count;
        }
    }

    if (out_batch.empty()) {
        out_batch.clear();
        out_lru_age_stats.Clear();
        return true;
    }

    if (age_count > 0) {
        out_lru_age_stats.avg_us = age_sum / age_count;
    } else {
        out_lru_age_stats.Clear();
    }

    return true;
}

bool CacheReclaimer::FilterLocID(RequestContext *request_context,
                                 const std::shared_ptr<const InstanceInfo> &instance_info,
                                 const std::vector<std::int64_t> &batch,
                                 const WaterLevelExceed &water_level_exceed,
                                 std::vector<std::vector<std::string>> &out_loc_ids,
                                 BytesByStorageType &out_bytes_by_type,
                                 CountsByStorageType &out_location_counts_by_type,
                                 std::uint64_t &out_predicted_deleted_keys,
                                 AgeStats &out_create_age_stats) noexcept {
    return FilterLocIDImpl(request_context,
                           instance_info,
                           batch,
                           water_level_exceed,
                           out_loc_ids,
                           out_bytes_by_type,
                           out_location_counts_by_type,
                           out_predicted_deleted_keys,
                           out_create_age_stats,
                           false,
                           false);
}

bool CacheReclaimer::FilterLocIDImpl(RequestContext *request_context,
                                     const std::shared_ptr<const InstanceInfo> &instance_info,
                                     const std::vector<std::int64_t> &batch,
                                     const WaterLevelExceed &water_level_exceed,
                                     std::vector<std::vector<std::string>> &out_loc_ids,
                                     BytesByStorageType &out_bytes_by_type,
                                     CountsByStorageType &out_location_counts_by_type,
                                     std::uint64_t &out_predicted_deleted_keys,
                                     AgeStats &out_create_age_stats,
                                     bool eligibility_only,
                                     bool maintenance_read,
                                     CacheLocationDelRequest *output,
                                     bool *out_no_candidates,
                                     std::size_t *out_quota_deferred_keys,
                                     CacheLocationMapVector *out_loc_maps,
                                     const CacheLocationMapVector *prefetched_loc_maps) noexcept {
    const std::string &ins_id = instance_info->instance_id();
    const std::string &ins_gr = instance_info->instance_group_name();

    out_loc_ids.clear();
    out_bytes_by_type.fill(0);
    out_location_counts_by_type.fill(0);
    out_predicted_deleted_keys = 0;
    out_create_age_stats = AgeStats{};
    if (out_no_candidates) {
        *out_no_candidates = false;
    }
    if (out_quota_deferred_keys) {
        *out_quota_deferred_keys = 0;
    }
    if (out_loc_maps) {
        out_loc_maps->clear();
    }

    DeleteDemand scratch;
    auto &selected = output ? output->demand : scratch;
    if (output) {
        selected = {};
        output->expected_location_values.clear();
        output->expected_locations.assign(batch.size(), {});
    }
    const auto group =
        round_ ? round_->group
               : (registry_manager_ ? registry_manager_->GetInstanceGroup(request_context, ins_gr).second : nullptr);
    selected.adaptive = group ? group->adaptive_reclaim_enabled() : true;
    selected.scale = ReclaimWindowScale(group.get());
    if (!eligibility_only &&
        !sched_plan_executor_->Deletes().RemainingRequests(DeleteSource::Reclaimer, selected.adaptive)) {
        RecordPendingLimitReject(ins_gr, "process");
        out_loc_ids.resize(batch.size());
        out_create_age_stats.Clear();
        return true;
    }

    // get the location map of each block in the batch (or reuse fresh prefetched maps)
    CacheLocationMapVector fetched_loc_maps;
    const CacheLocationMapVector *loc_maps_ptr = prefetched_loc_maps;
    if (loc_maps_ptr == nullptr) {
        if (maintenance_read) {
            const auto indexer = meta_indexer_manager_->GetMetaIndexer(ins_id);
            if (!indexer) {
                return false;
            }
            const auto result = indexer->GetLocationMapsForMaintenance(request_context, batch, fetched_loc_maps);
            if (result.error_codes.size() != batch.size() ||
                std::any_of(result.error_codes.begin(), result.error_codes.end(), [](const auto ec) {
                    return ec != ErrorCode::EC_OK && ec != ErrorCode::EC_NOENT;
                })) {
                LOG_WITH_ID(WARN, "maintenance location read failed");
                return false;
            }
        } else {
            const auto meta_searcher = meta_searcher_manager_->GetMetaSearcher(ins_id);
            if (meta_searcher == nullptr) {
                LOG_WITH_ID(WARN, "meta searcher is nullptr");
                return false;
            }
            const BlockMask blk_mask(std::in_place_type<BlockMaskVector>, batch.size(), false);
            assert(std::holds_alternative<BlockMaskVector>(blk_mask));
            if (const auto ec = meta_searcher->BatchGetLocation(request_context, batch, blk_mask, fetched_loc_maps);
                ec != ErrorCode::EC_OK) {
                LOG_WITH_ID(WARN, "get cache location maps failed, error code: [%d]", static_cast<std::int32_t>(ec));
                return false;
            }
        }
        loc_maps_ptr = &fetched_loc_maps;
    }

    const auto &loc_maps = *loc_maps_ptr;
    if (loc_maps.size() != batch.size()) {
        LOG_WITH_ID(WARN,
                    "get cache location maps failed: result vec size [%zu] not match batch size [%zu]",
                    loc_maps.size(),
                    batch.size());
        return false;
    }

    const auto copy_fences = migration_manager_ ? migration_manager_->SnapshotCopyLocationFences(ins_id, batch)
                                                : CopyLocationFenceSnapshot{};
    const bool in_storage_type_eviction_zone = water_level_exceed.CheckStorageTypeWaterLevelExceed();
    out_loc_ids.reserve(loc_maps.size());

    // 多层存储 keep_both 配套：构建"冷层" storage 集合（迁移策略的 target_storage）。
    // 在"总水位超限"分支下，对同时拥有冷/热副本的 block 优先淘汰热(源)副本、保留冷副本，
    // 避免 LRU 不分层导致先淘汰冷副本而使 keep_both 失去读加速收益。类型超限(硬驱逐)分支不参与。
    std::unordered_set<std::string> cold_storages;
    if (!in_storage_type_eviction_zone && group && group->cache_config()) {
        for (const auto &s : group->cache_config()->migration_strategies()) {
            if (s != nullptr && !s->target_storage_name().empty()) {
                cold_storages.insert(s->target_storage_name());
            }
        }
    }
    const auto loc_on_cold_storage = [&cold_storages](const CacheLocation &loc) -> bool {
        if (cold_storages.empty() || !loc.HasSpecs()) {
            return false;
        }
        std::string scratch;
        std::string_view hostname;
        if (!loc.TryGetSpecHostName(0, hostname) &&
            !StandardUri::ExtractHostName(loc.SpecUriView(0, scratch), hostname)) {
            return false;
        }
        return cold_storages.count(std::string(hostname)) > 0;
    };
    const auto pending = pending_locations_.Snapshot(ins_id, batch);
    const auto is_pending_location = [&pending](const std::int64_t block_key, const std::string &location_id) -> bool {
        return pending.Contains(block_key, location_id);
    };
    const auto cold_locations_cover_specs =
        [&is_pending_location, &loc_on_cold_storage](
            const std::int64_t block_key, const CacheLocationMap &loc_map, const CacheLocation &source_loc) -> bool {
        if (!source_loc.HasSpecs()) {
            return false;
        }
        for (size_t i = 0; i < source_loc.SpecCount(); ++i) {
            const std::string &name = source_loc.SpecName(i);
            const bool covered =
                std::any_of(loc_map.begin(), loc_map.end(), [&](const CacheLocationMap::value_type &entry) {
                    const CacheLocationConstPtr &loc_ptr = entry.second;
                    if (!loc_ptr || loc_ptr->status() != CacheLocationStatus::CLS_SERVING ||
                        IsEventReportStorageType(loc_ptr->type()) || is_pending_location(block_key, loc_ptr->id()) ||
                        !loc_on_cold_storage(*loc_ptr)) {
                        return false;
                    }
                    for (size_t j = 0; j < loc_ptr->SpecCount(); ++j) {
                        if (loc_ptr->SpecName(j) == name) {
                            return true;
                        }
                    }
                    return false;
                });
            if (!covered) {
                return false;
            }
        }
        return true;
    };

    struct DescribedCandidate {
        std::size_t block_idx{0};
        const CacheLocationConstPtr *loc_ptr{nullptr};
        DataStorageType base_type{DataStorageType::DATA_STORAGE_TYPE_UNKNOWN};
        std::size_t type_idx{0};
        DeleteTargetCost cost;
        bool admitted{false};
        DeleteBlockReason reject_reason{DeleteBlockReason::Limit};
    };

    const int64_t now_us = TimestampUtil::GetCurrentTimeUs();
    int64_t create_age_sum = 0;
    int64_t create_age_count = 0;
    KeyVector keys_to_touch;
    std::vector<std::size_t> valid_location_counts;
    size_t pending_skips = 0;
    std::vector<DescribedCandidate> described_candidates;
    if (!eligibility_only) {
        out_loc_ids.resize(loc_maps.size());
        valid_location_counts.assign(loc_maps.size(), 0);
        described_candidates.reserve(loc_maps.size());
    }
    for (std::size_t block_idx = 0; block_idx < loc_maps.size(); ++block_idx) {
        const auto &loc_map = loc_maps[block_idx];
        const std::int64_t block_key = batch[block_idx];
        const auto copy_fence = copy_fences.find(block_key);
        std::vector<std::string> loc_id_vec;
        std::size_t valid_location_count = 0;

        // 总水位超限分支：若 block 同时有冷层与非冷层(热/源)副本，则只淘汰已被冷层覆盖的热副本、保留冷副本。
        bool keep_cold_evict_hot = false;
        if (!in_storage_type_eviction_zone && !cold_storages.empty()) {
            bool has_cold = false;
            bool has_hot = false;
            for (const auto &[_, loc_ptr] : loc_map) {
                if (!loc_ptr) {
                    continue;
                }
                const auto &loc = *loc_ptr;
                if (IsEventReportStorageType(loc.type())) {
                    continue;
                }
                if (is_pending_location(block_key, loc.id())) {
                    continue;
                }
                if (loc.status() != CacheLocationStatus::CLS_SERVING) {
                    continue;
                }
                if (loc_on_cold_storage(loc)) {
                    has_cold = true;
                } else {
                    has_hot = true;
                }
            }
            keep_cold_evict_hot = has_cold && has_hot;
        }

        for (const auto &[_, loc_ptr] : loc_map) {
            if (!loc_ptr) {
                continue;
            }
            // Reporter-owned locations are not reclaim candidates, but still
            // keep the metadata key alive after all ordinary locations have
            // been removed. Count them before filtering so key-count credit is
            // only granted when the deletion can actually remove the key.
            ++valid_location_count;
            const auto &loc = *loc_ptr;
            if (IsEventReportStorageType(loc.type())) {
                // Generic reclamation must not remove metadata owned by a
                // ReportEvent reporter. Dedicated lifecycle/snapshot cleanup
                // uses metadata-only conditional deletion instead.
                continue;
            }
            if (is_pending_location(block_key, loc.id())) {
                ++pending_skips;
                continue;
            }
            // A new leader has no record of the previous leader's in-flight writes.
            // Honor the same creation-time grace as GC before treating them as orphans.
            const bool is_active_copy_target = loc.status() == CacheLocationStatus::CLS_WRITING &&
                                               copy_fence != copy_fences.end() &&
                                               copy_fence->second.ProtectsTarget(loc.id());
            const bool is_orphaned_writing =
                loc.status() == CacheLocationStatus::CLS_WRITING && !is_active_copy_target && loc.create_time() > 0 &&
                now_us >= loc.create_time() &&
                (now_us - loc.create_time()) / 1000 >= async_delete_config_.orphan_writing_grace_period_ms &&
                write_location_manager_ != nullptr && !write_location_manager_->HasLocationId(loc.id());
            if (loc.status() == CacheLocationStatus::CLS_SERVING && copy_fence != copy_fences.end() &&
                copy_fence->second.ProtectsSource(loc.id())) {
                continue;
            }
            if (loc.status() == CacheLocationStatus::CLS_SERVING || is_orphaned_writing) {
                bool selected_by_water_level = false;
                if (in_storage_type_eviction_zone) {
                    // some storage type water level exceeded; only collect the
                    // location with matched type but fairness is ignored
                    // TODO (rui): implement the fair eviction
                    if (water_level_exceed.GetWaterLevelExceedByType(loc.type())) {
                        selected_by_water_level = true;
                    }
                } else if (keep_cold_evict_hot && loc.status() == CacheLocationStatus::CLS_SERVING &&
                           loc_on_cold_storage(loc)) {
                    // 多副本 keep_both：保留冷层副本，不淘汰（优先腾出热层空间）。
                } else if (keep_cold_evict_hot && loc.status() == CacheLocationStatus::CLS_SERVING &&
                           !cold_locations_cover_specs(block_key, loc_map, loc)) {
                    // spec group 场景下，只有当该热 location 的 specs 已被冷层 SERVING location 覆盖时才删热。
                } else {
                    // there's no storage type water level exceeded
                    // and since the reclaiming is triggered, the total
                    // usage water level must be exceeded; ignore the
                    // type detection
                    selected_by_water_level = true;
                }
                if (!selected_by_water_level) {
                    continue;
                }

                const DataStorageType base_type = ToBaseType(loc.type());
                const std::size_t type_idx = ToIndex(base_type);
                if (type_idx >= out_bytes_by_type.size()) {
                    LOG_WITH_ID(WARN, "skip location with invalid storage type index: [%zu]", type_idx);
                    continue;
                }

                // Discovery must not reserve a budget for unselected candidates.
                // Admission below re-runs the same eligibility rules on fresh maps.
                if (eligibility_only) {
                    loc_id_vec.emplace_back(loc.id());
                    continue;
                }

                auto &admission = sched_plan_executor_->Deletes();
                auto cost = admission.Describe(loc, ins_id.size(), DeleteSource::Reclaimer, ins_gr, selected);
                described_candidates.push_back(
                    {block_idx, &loc_ptr, base_type, type_idx, std::move(cost), false, DeleteBlockReason::Limit});
            }
        }
        if (eligibility_only) {
            if (maintenance_read && loc_id_vec.empty()) {
                keys_to_touch.push_back(block_key);
            }
            out_loc_ids.emplace_back(std::move(loc_id_vec));
        } else {
            valid_location_counts[block_idx] = valid_location_count;
        }
    }
    if (!eligibility_only) {
        // A full delete window is backpressure, not an empty sample.
        if (out_no_candidates) {
            *out_no_candidates = described_candidates.empty();
        }
        std::vector<uint8_t> block_deferred_by_quota(loc_maps.size(), 0);
        if (!described_candidates.empty()) {
            auto &admission = sched_plan_executor_->Deletes();
            DeleteAdmission::BatchAppender appender(admission, DeleteSource::Reclaimer, selected);
            for (auto &cand : described_candidates) {
                bool fits_alone = false;
                const bool check_empty_window = (maintenance_read || out_quota_deferred_keys) &&
                                                !block_deferred_by_quota[cand.block_idx] && cand.cost.adaptive_backend;
                cand.admitted =
                    appender.TryAppend(cand.cost, &cand.reject_reason, check_empty_window ? &fits_alone : nullptr);
                if (!cand.admitted && fits_alone) {
                    block_deferred_by_quota[cand.block_idx] = 1;
                }
            }
        }
        bool has_expected_location = false;
        std::uint64_t memory_skip_count = 0;
        for (const auto &cand : described_candidates) {
            if (!cand.admitted) {
                if (cand.reject_reason == DeleteBlockReason::Memory) {
                    ++memory_skip_count;
                } else if (cand.reject_reason == DeleteBlockReason::Limit) {
                    RecordPendingLimitReject(ins_gr, ToString(cand.base_type));
                }
                continue;
            }
            const auto &loc = **cand.loc_ptr;
            const auto location_bytes = cand.cost.size.bytes;
            if (output) {
                if (cand.cost.adaptive_backend) {
                    has_expected_location = true;
                    output->expected_locations[cand.block_idx].push_back(*cand.loc_ptr);
                } else {
                    output->expected_locations[cand.block_idx].push_back(nullptr);
                }
            }
            out_loc_ids[cand.block_idx].emplace_back(loc.id());
            out_location_counts_by_type[cand.type_idx] = SaturatingAdd(out_location_counts_by_type[cand.type_idx], 1);
            out_bytes_by_type[cand.type_idx] = SaturatingAdd(out_bytes_by_type[cand.type_idx], location_bytes);
            if (loc.create_time() > 0) {
                const int64_t age = now_us - loc.create_time();
                out_create_age_stats.min_us = std::min(out_create_age_stats.min_us, age);
                out_create_age_stats.max_us = std::max(out_create_age_stats.max_us, age);
                create_age_sum += age;
                ++create_age_count;
            }
        }
        if (memory_skip_count > 0) {
            METRICS_(cache_reclaimer, free_busy_budget_skip_location_count) += memory_skip_count;
        }
        if (output && !has_expected_location) {
            output->expected_locations.clear();
        }
        for (std::size_t block_idx = 0; block_idx < loc_maps.size(); ++block_idx) {
            const auto &loc_id_vec = out_loc_ids[block_idx];
            if (!loc_id_vec.empty() && loc_id_vec.size() == valid_location_counts[block_idx]) {
                out_predicted_deleted_keys = SaturatingAdd(out_predicted_deleted_keys, 1);
            }
            // Backpressure alone must not promote a cold key in the local metadata LRU.
            if (maintenance_read && loc_id_vec.empty() && !block_deferred_by_quota[block_idx]) {
                keys_to_touch.push_back(batch[block_idx]);
            }
            if (out_quota_deferred_keys && loc_id_vec.empty() && block_deferred_by_quota[block_idx]) {
                ++*out_quota_deferred_keys;
            }
        }
    }
    if (pending_skips) {
        METRICS_(cache_reclaimer, duplicate_pending_location_filtered_count) += pending_skips;
    }
    if (!keys_to_touch.empty()) {
        if (const std::shared_ptr<MetaIndexer> indexer = meta_indexer_manager_->GetMetaIndexer(ins_id); indexer) {
            METRICS_(cache_reclaimer, maintenance_touch_key_count) +=
                indexer->TouchKeysForMaintenance(keys_to_touch, water_level_exceed.index_water_level_exceed);
        }
    }
    if (out_loc_maps != nullptr && prefetched_loc_maps == nullptr) {
        *out_loc_maps = std::move(fetched_loc_maps);
    }
    if (create_age_count == 0) {
        out_create_age_stats.Clear();
        return true;
    }
    out_create_age_stats.avg_us = create_age_sum / create_age_count;
    return true;
}

void CacheReclaimer::TryMigrateOnGroup(
    const std::shared_ptr<RequestContext> &request_context,
    const std::shared_ptr<const InstanceGroup> &instance_group,
    const InstanceGroupQuota &quota,
    const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos) noexcept {
    if (!RoundActive()) {
        return;
    }
    if (instance_group == nullptr || migration_manager_ == nullptr || registry_manager_ == nullptr) {
        return;
    }
    const std::string &ins_gr = instance_group->name();

    const auto cache_config = instance_group->cache_config();
    if (cache_config == nullptr) {
        return;
    }
    const auto &strategies = cache_config->migration_strategies();
    if (strategies.empty()) {
        return;
    }
    const auto data_storage_manager = registry_manager_->data_storage_manager();
    if (data_storage_manager == nullptr) {
        LOG_WITH_GR(WARN, "data storage manager is nullptr; skip migration");
        return;
    }
    const auto usage = GetGroupUsageData(request_context.get(), instance_infos);
    if (usage == nullptr) {
        LOG_WITH_GR(WARN, "group usage data is nullptr; skip migration");
        return;
    }

    struct CachedMigrationBatch {
        bool built = false;
        bool ok = false;
        std::vector<std::int64_t> batch;
    };
    std::unordered_map<std::string, CachedMigrationBatch> migration_batch_cache;
    const auto configured_copy_concurrency = cache_config->effective_migration_copy_max_concurrency();
    const std::size_t max_concurrent_copy =
        configured_copy_concurrency > 0 ? static_cast<std::size_t>(configured_copy_concurrency) : 0;
    // active Copy 与已排队/运行的异步 Prepare 一起用于提前剪枝，避免慢 Create 期间每轮 cron
    // 都继续给同一 group 堆积新 Job；最终硬限制仍在 BatchSubmit 内原子执行。
    const std::size_t active_copy = migration_manager_->ActiveTaskCountForGroup(ins_gr);
    const std::size_t pending_prepare = migration_manager_->PendingAsyncMigrationPrepareCountForGroup(ins_gr);
    constexpr auto kMaxSize = std::numeric_limits<std::size_t>::max();
    const std::size_t estimated_inflight =
        active_copy > kMaxSize - pending_prepare ? kMaxSize : active_copy + pending_prepare;
    std::size_t available_copy_slots =
        max_concurrent_copy > estimated_inflight ? max_concurrent_copy - estimated_inflight : 0;

    for (const auto &strategy : strategies) {
        if (strategy == nullptr) {
            continue;
        }
        const std::string &src_name = strategy->source_storage_name();
        const auto backend = data_storage_manager->GetDataStorageBackend(src_name);
        if (backend == nullptr) {
            LOG_WITH_GR(WARN, "migration source storage [%s] not found; skip", src_name.c_str());
            continue;
        }
        const DataStorageType src_type = ToBaseType(backend->GetType());

        // NOTE: reclaimer 水位粒度仅到存储 type（per-storage 容量/用量暂不可得，见 GetWaterLevelExceed
        // 的 TODO），故迁移触发水位用 source storage 对应 type 的 type 级近似。
        std::int64_t capacity = 0;
        for (const auto &storage_quota : quota.quota_config()) {
            if (storage_quota.storage_spec() == src_type) {
                capacity = storage_quota.capacity();
                break;
            }
        }
        if (capacity <= 0) {
            LOG_WITH_GR(DEBUG, "no positive capacity for source type of [%s]; skip migration", src_name.c_str());
            continue;
        }

        const double water_level =
            static_cast<double>(usage->GetGroupUsageByType(src_type)) / static_cast<double>(capacity);
        const double migration_threshold = strategy->trigger_threshold();
        if (water_level + kEpsilon <= migration_threshold) {
            continue; // 低于迁移区间下界
        }

        const bool copy_enabled = strategy->methods().copy().enabled();
        const bool mark_enabled = strategy->methods().mark().enabled();
        if (!copy_enabled && !mark_enabled) {
            continue;
        }
        if (copy_enabled && !mark_enabled && available_copy_slots == 0) {
            continue;
        }

        LOG_WITH_GR(DEBUG,
                    "migration triggered: src_storage [%s] type [%d] wl [%f] migration_thr [%f] "
                    "group_copy_concurrency [%zu] active_copy [%zu] pending_prepare [%zu] "
                    "available_copy_slots [%zu]",
                    src_name.c_str(),
                    static_cast<std::int32_t>(src_type),
                    water_level,
                    migration_threshold,
                    max_concurrent_copy,
                    active_copy,
                    pending_prepare,
                    available_copy_slots);

        for (const auto &instance_info : instance_infos) {
            if (!instance_info) {
                continue;
            }
            const std::shared_ptr<MetaIndexer> eligible_indexer =
                meta_indexer_manager_->GetMetaIndexer(instance_info->instance_id());
            if (!eligible_indexer) {
                continue;
            }
            // Copy-only route 没有 fallback Mark 可做。异步化后无法在本线程获知每个 Job
            // 实际提交了几个 Copy，因此按剩余 block slot 至多放行同样数量的 Prepare Job，
            // 防止 group limit 很小时仍为大量 instance 排队做无效的 fresh meta read。
            if (copy_enabled && !mark_enabled && available_copy_slots == 0) {
                break;
            }
            auto &cached = migration_batch_cache[instance_info->instance_id()];
            if (!cached.built) {
                cached.built = true;
                cached.ok = BuildMigrationCandidateBatch(request_context, instance_info, cached.batch);
            }
            if (!cached.ok || cached.batch.empty()) {
                continue;
            }
            const bool submitted = SubmitMigrationPrepareJob(request_context, instance_info, *strategy, cached.batch);
            if (submitted && copy_enabled && !mark_enabled) {
                --available_copy_slots;
            }
        }
    }
}

bool CacheReclaimer::BuildMigrationCandidateBatch(const std::shared_ptr<RequestContext> &request_context,
                                                  const std::shared_ptr<const InstanceInfo> &instance_info,
                                                  std::vector<std::int64_t> &out_batch) noexcept {
    out_batch.clear();
    if (instance_info == nullptr) {
        return false;
    }

    // 采样 + LRU 取最冷 batch（复用回收侧的采样与排序）。
    ReclaimCandidateVector candidates;
    if (!DoKeySampling(request_context, instance_info, candidates)) {
        return false;
    }
    AgeStats lru_age_stats;
    if (!MakeBatchByLRU(request_context.get(), instance_info, candidates, out_batch, lru_age_stats)) {
        return false;
    }
    return true;
}

std::vector<std::vector<std::string>>
CacheReclaimer::SnapshotPendingLocations(const std::string &instance_id, const std::vector<std::int64_t> &batch) const {
    std::vector<std::vector<std::string>> snapshot(batch.size());
    const auto pending = pending_locations_.Snapshot(instance_id, batch);
    if (!pending) {
        return snapshot;
    }
    for (std::size_t block_idx = 0; block_idx < batch.size(); ++block_idx) {
        pending.SnapshotBlock(batch[block_idx], snapshot[block_idx]);
    }
    return snapshot;
}

bool CacheReclaimer::SubmitMigrationPrepareJob(const std::shared_ptr<RequestContext> &request_context,
                                               const std::shared_ptr<const InstanceInfo> &instance_info,
                                               const MigrationStrategy &strategy,
                                               const std::vector<std::int64_t> &batch) noexcept {
    if (!RoundActive()) {
        return false;
    }
    if (instance_info == nullptr || migration_manager_ == nullptr) {
        return false;
    }
    if (batch.empty()) {
        return false;
    }

    const bool copy_enabled = strategy.methods().copy().enabled();
    const bool mark_enabled = strategy.methods().mark().enabled();
    if (!copy_enabled && !mark_enabled) {
        return false;
    }

    const std::string &ins_id = instance_info->instance_id();
    const std::string &ins_gr = instance_info->instance_group_name();
    const std::string &src_name = strategy.source_storage_name();
    const std::string &dst_name = strategy.target_storage_name();

    auto copy_counter = METRICS_(cache_reclaimer, migration_copy_submitted_total);
    auto mark_counter = METRICS_(cache_reclaimer, migration_mark_submitted_total);
    MigrationManager::AsyncMigrationPrepareJob job;
    job.trace_id = request_context->trace_id();
    job.instance_group_name = ins_gr;
    job.instance_id = ins_id;
    job.source_storage_name = src_name;
    job.target_storage_name = dst_name;
    job.block_keys = batch;
    // 只复制与本 batch 相关的在途 Location。
    // executor worker 不得读取 CacheReclaimer 的任何可变状态。
    job.pending_location_ids_by_block = SnapshotPendingLocations(ins_id, batch);
    job.on_dispatched = [copy_counter, mark_counter, ins_id, src_name, dst_name](
                            const MigrationManager::DispatchBatchResult &dispatch) mutable {
        if (dispatch.copy_submitted > 0) {
            copy_counter += dispatch.copy_submitted;
        }
        if (dispatch.mark_submitted > 0) {
            mark_counter += dispatch.mark_submitted;
        }
        KVCM_LOG_DEBUG("async migration dispatched: instance [%s] src [%s] dst [%s] "
                       "copy_submitted [%lld] mark_submitted [%lld]",
                       ins_id.c_str(),
                       src_name.c_str(),
                       dst_name.c_str(),
                       static_cast<long long>(dispatch.copy_submitted),
                       static_cast<long long>(dispatch.mark_submitted));
    };
    return migration_manager_->SubmitAsyncMigrationPrepare(std::move(job));
}

bool CacheReclaimer::SubmitDelReq(const std::shared_ptr<RequestContext> &request_context,
                                  const std::shared_ptr<const InstanceInfo> &instance_info,
                                  const CacheLocationDelRequest &req,
                                  const BytesByStorageType &bytes_by_type,
                                  const CountsByStorageType &location_counts_by_type,
                                  const std::uint64_t predicted_deleted_keys,
                                  std::optional<std::uint64_t> selection_epoch,
                                  const std::shared_ptr<GroupCacheBudget> &index_budget) noexcept {
    const auto primary_epoch = primary_epoch_guard_.Capture();
    if (!RoundActive() || (selection_epoch && *selection_epoch != primary_epoch)) {
        // fast exiting in the middle of one job round
        return false;
    }

    const std::string &ins_id = instance_info->instance_id();
    const std::string &ins_gr = instance_info->instance_group_name();
    if (req.block_keys.size() != req.location_ids.size()) {
        LOG_WITH_ID(WARN,
                    "skip invalid reclaim request: block key count [%zu] != location vector count [%zu]",
                    req.block_keys.size(),
                    req.location_ids.size());
        return false;
    }

    std::uint64_t blk_count = 0;
    std::uint64_t loc_count = 0;
    CacheLocationDelRequest final_req{ins_id, {}, {}, req.delay};
    final_req.block_keys.reserve(req.block_keys.size());
    final_req.location_ids.reserve(req.location_ids.size());
    if (!req.expected_location_values.empty()) {
        final_req.expected_location_values.reserve(req.expected_location_values.size());
    }
    if (!req.expected_locations.empty()) {
        final_req.expected_locations.reserve(req.expected_locations.size());
    }
    std::vector<PendingBlockLocation> pending_locations;
    pending_locations.reserve(req.block_keys.size());
    PendingLocationIndex::BlockMap request_pending_locations;
    request_pending_locations.reserve(req.block_keys.size());
    const auto pending = pending_locations_.Snapshot(ins_id, req.block_keys);
    for (std::size_t i = 0; i != req.block_keys.size(); ++i) {
        if (!req.location_ids[i].empty()) {
            const std::int64_t block_key = req.block_keys[i];
            blk_count = SaturatingAdd(blk_count, 1);
            loc_count = SaturatingAdd(loc_count, req.location_ids[i].size());
            final_req.block_keys.emplace_back(block_key);
            final_req.location_ids.emplace_back(req.location_ids[i]);
            if (!req.expected_location_values.empty()) {
                final_req.expected_location_values.push_back(req.expected_location_values[i]);
            }
            if (!req.expected_locations.empty()) {
                final_req.expected_locations.push_back(req.expected_locations[i]);
            }
            auto &seen_slot = request_pending_locations[block_key];
            for (const auto &location_id : req.location_ids[i]) {
                if (!seen_slot.Insert(location_id)) {
                    LOG_WITH_ID(WARN,
                                "skip reclaim request containing duplicate location, block: [%ld], location: [%s]",
                                block_key,
                                location_id.c_str());
                    return false;
                }
                if (pending.Contains(block_key, location_id)) {
                    METRICS_(cache_reclaimer, duplicate_pending_location_filtered_count) += 1;
                    LOG_WITH_ID(WARN,
                                "skip reclaim request containing pending location, block: [%ld], location: [%s]",
                                block_key,
                                location_id.c_str());
                    return false;
                }
                pending_locations.push_back({block_key, location_id});
            }
        }
    }

    if (blk_count == 0 || loc_count == 0) {
        LOG_WITH_ID(DEBUG, "skip empty reclaim request");
        return false;
    }
    if (req.demand.size.locations != loc_count) {
        LOG_WITH_ID(ERROR, "reclaim admission target count does not match selected Locations");
        return false;
    }
    DeleteBlockReason reason = DeleteBlockReason::Limit;
    final_req.reservation = sched_plan_executor_->Deletes().TryReserve(
        DeleteSource::Reclaimer,
        req.demand,
        &reason,
        round_ ? std::optional<uint64_t>(round_->admission_generation) : std::nullopt);
    if (!final_req.reservation) {
        if (reason == DeleteBlockReason::Memory) {
            METRICS_(cache_reclaimer, free_busy_budget_skip_location_count) += loc_count;
        } else if (reason == DeleteBlockReason::Limit) {
            RecordPendingLimitReject(ins_gr, "executor");
        }
        return false;
    }
    final_req.free_busy = final_req.reservation->protocol;
    if (!RoundActive() || !final_req.reservation->Active() || !primary_epoch_guard_.IsCurrent(primary_epoch)) {
        return false;
    }
    auto submit_result = sched_plan_executor_->SubmitAsync(final_req);
    if (!submit_result.accepted) {
        final_req.reservation->Finish();
        LOG_WITH_ID(WARN, "schedule plan executor rejected async reclaim request");
        return false;
    }

    const auto submitted_at = std::chrono::steady_clock::now();
    const auto non_negative_delay = std::max(final_req.delay, std::chrono::microseconds::zero());
    const auto credit_deadline =
        submitted_at + non_negative_delay + std::chrono::milliseconds(async_delete_config_.inflight_delete_timeout_ms);
    std::forward_list<DeleteHandler> staged;
    staged.emplace_front(request_context,
                         ins_id,
                         ins_gr,
                         blk_count,
                         loc_count,
                         std::move(pending_locations),
                         bytes_by_type,
                         location_counts_by_type,
                         predicted_deleted_keys,
                         submitted_at,
                         credit_deadline,
                         std::move(submit_result.future),
                         std::move(submit_result.ready));
    staged.front().reservation_ = std::move(final_req.reservation);
    staged.front().index_budget_ = index_budget;
    AddDeleteHandlerState(staged);

    METRICS_(cache_reclaimer, block_submit_count) += blk_count;
    METRICS_(cache_reclaimer, location_submit_count) += loc_count;
    METRICS_(cache_reclaimer, delete_submit_count) += 1;

    if (event_manager_ != nullptr) {
        auto reclaim_submit_event = std::make_shared<CacheReclaimSubmitEvent>(ins_id);
        reclaim_submit_event->SetEventTriggerTime();
        reclaim_submit_event->SetAdditionalArgs(final_req.block_keys, final_req.location_ids, final_req.delay.count());
        event_manager_->Publish(reclaim_submit_event);
    }

    LOG_WITH_ID(DEBUG,
                "submit reclaim request to schedule plan executor OK, "
                "with effective cache block count: [%" PRIu64 "], "
                "cache location count: [%" PRIu64 "], bytes: [%" PRIu64 "]",
                blk_count,
                loc_count,
                req.demand.size.bytes);
    return true;
}

std::shared_ptr<CacheReclaimer::GroupUsageData> CacheReclaimer::GetGroupUsageData(
    const RequestContext *request_context,
    const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos) const noexcept {
    const auto data = std::make_shared<GroupUsageData>();
    for (const auto &instance_info : instance_infos) {
        if (!instance_info) {
            continue;
        }
        const std::string &ins_id = instance_info->instance_id();
        const std::string &ins_gr = instance_info->instance_group_name();
        const auto meta_indexer = meta_indexer_manager_->GetMetaIndexer(ins_id);
        if (meta_indexer == nullptr) {
            LOG_WITH_ID(WARN, "meta indexer is nullptr");
            continue;
        }

        // Usage counters are maintained in memory and read atomically. Do not call PersistMetaData
        // here: persistence does not refresh these values, and durability is already covered by
        // CacheManagerMetricsRecorder::RecorderLoop, which persists every instance every 5 seconds.
        const std::size_t ins_used_key_cnt = meta_indexer->GetKeyCount();
        const std::size_t ins_max_key_cnt = meta_indexer->GetMaxKeyCount();

        const std::size_t ins_used_byte_size = meta_indexer->GetStorageUsage();

        data->grp_used_key_cnt_ += ins_used_key_cnt;
        data->grp_max_key_cnt_ += ins_max_key_cnt;
        data->grp_used_byte_sz_ += ins_used_byte_size;

        for (std::size_t idx = 1; idx < static_cast<std::size_t>(DataStorageType::COUNT); ++idx) {
            const auto type = static_cast<DataStorageType>(idx);
            if (type == DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS || IsEventReportStorageType(type)) {
                continue;
            }
            data->AddGroupUsageByType(type, meta_indexer->GetStorageUsageByType(type));
        }
    }
    return data;
}

void CacheReclaimer::FinishIndexRound(const std::shared_ptr<GroupCacheBudget> &budget,
                                      const IndexRound &round) noexcept {
    // Sampling all local caches can take shard locks. Leave the group occupied
    // while refreshing so a peer cannot start a second round on the old sample.
    if (round.succeeded) {
        budget->Refresh();
    } else if (round.partial) {
        budget->RefreshAfterPartialReclaim(round.sample);
    } else {
        budget->DeferReclaim(round.sample);
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    index_rounds_.erase(budget);
}

void CacheReclaimer::HandleDelRes() noexcept {
    std::forward_list<DeleteHandler> completed;
    struct Failure {
        std::shared_ptr<RequestContext> context;
        std::string instance;
        std::string group;
        std::string reason;
        ErrorCode status;
        uint64_t locations;
    };
    std::vector<Failure> failures;
    std::vector<std::pair<std::shared_ptr<GroupCacheBudget>, IndexRound>> finished;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        const auto now = std::chrono::steady_clock::now();
        const auto settle_index = [&](DeleteHandler &handler, ErrorCode status) {
            // A credit timeout releases the index round only. A late terminal
            // result still releases the reservation and pending locations once.
            auto budget = std::move(handler.index_budget_);
            if (!budget) {
                return;
            }
            auto &round = index_rounds_.at(budget);
            round.succeeded |= status == EC_OK;
            round.partial |= status == EC_PARTIAL_OK;
            if (--round.pending == 0) {
                finished.emplace_back(std::move(budget), round);
            }
        };
        auto prev = delete_handlers_.before_begin();
        auto it = delete_handlers_.begin();
        while (it != delete_handlers_.end()) {
            auto &handler = *it;
            auto warn = [&](std::string reason, ErrorCode status = EC_ERROR) {
                failures.push_back({handler.req_ctx_,
                                    handler.ins_id_,
                                    handler.ins_gr_,
                                    std::move(reason),
                                    status,
                                    handler.loc_count_});
            };
            const auto status = handler.fut_.valid() ? PollAsyncDeleteStatus(handler.fut_, handler.ready_)
                                                     : std::future_status::deferred;
            if (status == std::future_status::ready) {
                std::optional<PlanExecuteResult> outcome;
                try {
                    outcome = handler.fut_.get();
                } catch (const std::exception &e) { warn(e.what()); } catch (...) {
                    warn("unknown delete future exception, keeping pending locations and quota");
                }
                if (outcome) {
                    auto &result = *outcome;
                    METRICS_(cache_reclaimer, delete_complete_count) += 1;
                    if (result.status == EC_OK) {
                        METRICS_(cache_reclaimer, block_del_count) += handler.blk_count_;
                        METRICS_(cache_reclaimer, location_del_count) += handler.loc_count_;
                    } else {
                        METRICS_(cache_reclaimer, delete_fail_count) += 1;
                        if (!result.error_logged)
                            warn(std::move(result.error_message), result.status);
                    }
                    settle_index(handler, result.status);
                    ReleaseDeleteHandlerState(handler);
                    ++it;
                    completed.splice_after(completed.before_begin(), delete_handlers_, prev);
                    continue;
                }
                handler.outcome_unknown_reported_ = true;
            } else if (status == std::future_status::deferred) {
                if (!handler.outcome_unknown_reported_) {
                    warn("invalid or deferred future, keeping pending locations and quota");
                    handler.outcome_unknown_reported_ = true;
                }
            } else if (handler.credit_enabled_ && now >= handler.credit_deadline_) {
                METRICS_(cache_reclaimer, credit_timeout_count) += 1;
                warn("credit deadline exceeded, keeping pending locations and quota");
            } else {
                ++prev;
                ++it;
                continue;
            }
            settle_index(handler, EC_ERROR);
            DisableCredit(handler);
            ++prev;
            ++it;
        }
    }
    for (auto &handler : completed) {
        if (handler.reservation_)
            handler.reservation_->Finish();
        pending_locations_.EraseBatch(handler.ins_id_, handler.pending_locations_);
    }
    for (const auto &[budget, round] : finished) {
        FinishIndexRound(budget, round);
    }
    for (const auto &[request_context, ins_id, ins_gr, reason, code, locations] : failures) {
        LOG_WITH_ID(WARN,
                    "reclaim request failed or delayed, locations [%zu], code [%d], reason [%s]",
                    static_cast<size_t>(locations),
                    static_cast<int>(code),
                    reason.c_str());
    }
    UpdateAsyncDeleteMetrics();
}

const char *CacheReclaimer::FairWeightDimensionName(const FairWeightDimension dimension) noexcept {
    switch (dimension) {
    case FairWeightDimension::STORAGE_TYPE_BYTES:
        return "storage_type_bytes";
    case FairWeightDimension::GROUP_BYTES:
        return "group_bytes";
    case FairWeightDimension::GROUP_KEYS:
        return "group_keys";
    case FairWeightDimension::NONE:
    default:
        return "none";
    }
}

bool CacheReclaimer::AllocateFairBudget(const std::size_t total_budget,
                                        const std::vector<std::uint64_t> &weights,
                                        const std::vector<std::string> &instance_ids,
                                        std::vector<std::size_t> &out_allocations) noexcept {
    out_allocations.clear();
    if (weights.size() != instance_ids.size()) {
        return false;
    }
    out_allocations.resize(weights.size(), 0);
    if (total_budget == 0) {
        return true;
    }

    using uint128_t = unsigned __int128;
    constexpr uint128_t kUint128Max = ~static_cast<uint128_t>(0);
    uint128_t total_weight = 0;
    for (const std::uint64_t weight : weights) {
        if (total_weight > kUint128Max - static_cast<uint128_t>(weight)) {
            return false;
        }
        total_weight += static_cast<uint128_t>(weight);
    }
    if (total_weight == 0) {
        return false;
    }

    struct RemainderEntry {
        std::size_t index;
        uint128_t remainder;
    };
    std::vector<RemainderEntry> remainders;
    remainders.reserve(weights.size());
    std::size_t allocated = 0;
    for (std::size_t i = 0; i != weights.size(); ++i) {
        if (weights[i] == 0) {
            continue;
        }
        const uint128_t numerator = static_cast<uint128_t>(total_budget) * static_cast<uint128_t>(weights[i]);
        const uint128_t quotient = numerator / total_weight;
        if (quotient > static_cast<uint128_t>(std::numeric_limits<std::size_t>::max())) {
            return false;
        }
        const std::size_t allocation = static_cast<std::size_t>(quotient);
        if (allocation > total_budget - allocated) {
            return false;
        }
        out_allocations[i] = allocation;
        allocated += allocation;
        remainders.push_back({i, numerator % total_weight});
    }

    const std::size_t unallocated = total_budget - allocated;
    if (unallocated > remainders.size()) {
        return false;
    }
    std::sort(remainders.begin(), remainders.end(), [&instance_ids](const auto &lhs, const auto &rhs) {
        if (lhs.remainder != rhs.remainder) {
            return lhs.remainder > rhs.remainder;
        }
        if (instance_ids[lhs.index] != instance_ids[rhs.index]) {
            return instance_ids[lhs.index] < instance_ids[rhs.index];
        }
        return lhs.index < rhs.index;
    });
    for (std::size_t i = 0; i != unallocated; ++i) {
        ++out_allocations[remainders[i].index];
    }
    return true;
}

bool CacheReclaimer::BuildFairReclaimPlan(const RequestContext *request_context,
                                          const WaterLevelExceed &water_level_exceed,
                                          const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos,
                                          const std::size_t configured_sampling_size,
                                          const std::size_t configured_batch_size,
                                          FairReclaimPlan &out_plan,
                                          bool equal_weights) const noexcept {
    out_plan = FairReclaimPlan{};
    out_plan.configured_sampling_size = configured_sampling_size;
    out_plan.configured_batch_size = configured_batch_size;
    out_plan.normalized_sampling_size = configured_sampling_size;

    if (configured_sampling_size == 0 || configured_batch_size == 0) {
        LOG_WITH_TRACE(WARN,
                       "skip fair reclaim plan because configured sampling size [%zu] or batching size [%zu] is zero",
                       configured_sampling_size,
                       configured_batch_size);
        return false;
    }
    if (configured_sampling_size < configured_batch_size) {
        out_plan.normalized_sampling_size = configured_batch_size;
        out_plan.sampling_size_normalized = true;
        KVCM_INTERVAL_LOG_WARN(10,
                               "trace_id [%s] | normalize fair sampling size from [%zu] to batching size [%zu]",
                               request_context->trace_id().c_str(),
                               configured_sampling_size,
                               configured_batch_size);
    }

    if (water_level_exceed.CheckStorageTypeWaterLevelExceed()) {
        out_plan.weight_dimension = FairWeightDimension::STORAGE_TYPE_BYTES;
    } else if (water_level_exceed.GetGroupBytesWaterLevelExceed()) {
        out_plan.weight_dimension = FairWeightDimension::GROUP_BYTES;
    } else if (water_level_exceed.GetGroupKeysWaterLevelExceed() || water_level_exceed.index_water_level_exceed) {
        out_plan.weight_dimension = FairWeightDimension::GROUP_KEYS;
    } else {
        return false;
    }

    out_plan.items.reserve(instance_infos.size());
    for (std::size_t i = 0; i != instance_infos.size(); ++i) {
        const auto &instance_info = instance_infos[i];
        if (instance_info == nullptr) {
            LOG_WITH_TRACE(WARN, "skip nullptr instance when building fair reclaim plan");
            continue;
        }

        const std::string &ins_id = instance_info->instance_id();
        const std::string &ins_gr = instance_info->instance_group_name();
        const auto meta_indexer = meta_indexer_manager_->GetMetaIndexer(ins_id);
        if (meta_indexer == nullptr) {
            LOG_WITH_ID(WARN, "skip instance without meta indexer when building fair reclaim plan");
            continue;
        }

        std::uint64_t weight = 0;
        switch (out_plan.weight_dimension) {
        case FairWeightDimension::STORAGE_TYPE_BYTES:
            for (std::size_t type_index = 1; type_index < static_cast<std::size_t>(DataStorageType::COUNT);
                 ++type_index) {
                const auto type = static_cast<DataStorageType>(type_index);
                if (type == DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS || IsEventReportStorageType(type) ||
                    !water_level_exceed.GetWaterLevelExceedByType(type)) {
                    continue;
                }
                weight = SaturatingAdd(weight, meta_indexer->GetStorageUsageByType(type));
            }
            break;
        case FairWeightDimension::GROUP_BYTES:
            // Group byte watermarks exclude reporter-owned EventReport usage. Keep the
            // fair weight on the same quota-chargeable storage types. VCNS_HF3FS aliases
            // the HF3FS slot and must be skipped to avoid double counting.
            for (std::size_t type_index = 1; type_index < static_cast<std::size_t>(DataStorageType::COUNT);
                 ++type_index) {
                const auto type = static_cast<DataStorageType>(type_index);
                if (type == DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS || IsEventReportStorageType(type)) {
                    continue;
                }
                weight = SaturatingAdd(weight, meta_indexer->GetStorageUsageByType(type));
            }
            break;
        case FairWeightDimension::GROUP_KEYS:
            weight = water_level_exceed.SamplingWeight(*instance_info, *meta_indexer);
            break;
        case FairWeightDimension::NONE:
        default:
            break;
        }

        if (weight == 0) {
            ++out_plan.zero_weight_instance_count;
            continue;
        }
        // Fixed shares only include resident instances, even during recovery.
        out_plan.items.push_back({instance_info, ins_id, equal_weights ? 1 : weight, 0, 0, 0, 0, i});
    }

    out_plan.effective_instance_count = out_plan.items.size();
    if (out_plan.effective_instance_count == 0) {
        LOG_WITH_TRACE(WARN,
                       "water level exceeded but all instances have zero weight for fair dimension [%s]",
                       FairWeightDimensionName(out_plan.weight_dimension));
        return false;
    }

    const auto checked_multiply = [](const std::size_t lhs, const std::size_t rhs, std::size_t &out) {
        if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
            return false;
        }
        out = lhs * rhs;
        return true;
    };
    const auto multiplier = water_level_exceed.index_water_level_exceed ? 1 : out_plan.effective_instance_count;
    if (!checked_multiply(configured_batch_size, multiplier, out_plan.group_batch_size) ||
        !checked_multiply(out_plan.normalized_sampling_size, multiplier, out_plan.group_sampling_size)) {
        LOG_WITH_TRACE(ERROR,
                       "fair reclaim Group budget overflow, batch [%zu], sampling [%zu], instance count [%zu]",
                       configured_batch_size,
                       out_plan.normalized_sampling_size,
                       out_plan.effective_instance_count);
        return false;
    }

    std::vector<std::uint64_t> weights;
    std::vector<std::string> instance_ids;
    weights.reserve(out_plan.items.size());
    instance_ids.reserve(out_plan.items.size());
    for (const auto &item : out_plan.items) {
        weights.push_back(item.weight);
        instance_ids.push_back(item.instance_id);
    }

    std::vector<std::size_t> batch_allocations;
    if (!AllocateFairBudget(out_plan.group_batch_size, weights, instance_ids, batch_allocations)) {
        LOG_WITH_TRACE(ERROR, "allocate fair batch budget failed");
        return false;
    }
    for (std::size_t i = 0; i != out_plan.items.size(); ++i) {
        out_plan.items[i].raw_batch_size = batch_allocations[i];
        out_plan.items[i].raw_sampling_size = batch_allocations[i];
    }

    const std::size_t extra_sampling_budget = out_plan.group_sampling_size - out_plan.group_batch_size;
    std::vector<std::size_t> sampling_item_indexes;
    std::vector<std::uint64_t> sampling_weights;
    std::vector<std::string> sampling_instance_ids;
    for (std::size_t i = 0; i != out_plan.items.size(); ++i) {
        if (out_plan.items[i].raw_batch_size == 0) {
            continue;
        }
        sampling_item_indexes.push_back(i);
        sampling_weights.push_back(out_plan.items[i].weight);
        sampling_instance_ids.push_back(out_plan.items[i].instance_id);
    }

    std::vector<std::size_t> extra_sampling_allocations;
    if (!AllocateFairBudget(
            extra_sampling_budget, sampling_weights, sampling_instance_ids, extra_sampling_allocations)) {
        LOG_WITH_TRACE(ERROR, "allocate fair extra sampling budget failed");
        return false;
    }
    for (std::size_t i = 0; i != sampling_item_indexes.size(); ++i) {
        auto &item = out_plan.items[sampling_item_indexes[i]];
        if (extra_sampling_allocations[i] > std::numeric_limits<std::size_t>::max() - item.raw_sampling_size) {
            LOG_WITH_TRACE(ERROR, "fair sampling item budget overflow");
            return false;
        }
        item.raw_sampling_size += extra_sampling_allocations[i];
    }

    constexpr std::size_t kPerInstanceHardLimit = kSizeLimit - 1;
    const std::size_t per_instance_batch_limit = std::min(configured_batch_size, kPerInstanceHardLimit);
    const std::size_t per_instance_sampling_limit = std::min(out_plan.normalized_sampling_size, kPerInstanceHardLimit);
    using uint128_t = unsigned __int128;
    for (auto &item : out_plan.items) {
        item.sampling_size = std::min(item.raw_sampling_size, per_instance_sampling_limit);
        item.batch_size = std::min(item.raw_batch_size, per_instance_batch_limit);
        const bool sampling_size_capped = item.sampling_size != item.raw_sampling_size;

        // Preserve the configured sampling amplification after clipping.
        // Otherwise sampling can hit its limit before batching and gradually
        // degrade into selecting every sampled key instead of the oldest subset.
        if (sampling_size_capped && out_plan.normalized_sampling_size > configured_batch_size) {
            uint128_t max_batch_for_sampling = static_cast<uint128_t>(item.sampling_size) *
                                               static_cast<uint128_t>(configured_batch_size) /
                                               static_cast<uint128_t>(out_plan.normalized_sampling_size);
            // Ratios above the hard sampling limit cannot be preserved exactly.
            // Do not turn an already allocated nonzero batch into permanent
            // no-progress; this does not grant a minimum to raw zero allocations.
            if (max_batch_for_sampling == 0 && item.batch_size > 0) {
                max_batch_for_sampling = 1;
            }
            item.batch_size = std::min(item.batch_size, static_cast<std::size_t>(max_batch_for_sampling));
        }
        const bool item_capped = item.batch_size != item.raw_batch_size || sampling_size_capped;
        if (item.batch_size == 0) {
            if (item_capped) {
                LOG_WITH_TRACE(DEBUG,
                               "drop fair plan item [%s] because capped batch size is zero, raw batch/sample "
                               "[%zu/%zu], capped sample [%zu]",
                               item.instance_id.c_str(),
                               item.raw_batch_size,
                               item.raw_sampling_size,
                               item.sampling_size);
            }
            item.sampling_size = 0;
            continue;
        }
        if (item_capped) {
            ++out_plan.capped_item_count;
        }
    }
    out_plan.items.erase(std::remove_if(out_plan.items.begin(),
                                        out_plan.items.end(),
                                        [](const FairReclaimPlanItem &item) { return item.batch_size == 0; }),
                         out_plan.items.end());
    std::sort(out_plan.items.begin(), out_plan.items.end(), [](const auto &lhs, const auto &rhs) {
        if (lhs.weight != rhs.weight) {
            return lhs.weight > rhs.weight;
        }
        if (lhs.batch_size != rhs.batch_size) {
            return lhs.batch_size > rhs.batch_size;
        }
        if (lhs.instance_id != rhs.instance_id) {
            return lhs.instance_id < rhs.instance_id;
        }
        return lhs.original_index < rhs.original_index;
    });
    return true;
}

std::vector<std::size_t> CacheReclaimer::PrepareFairExecutionOrder(const std::string &instance_group,
                                                                   const FairReclaimPlan &plan) noexcept {
    if (plan.items.empty()) {
        return {};
    }

    std::unordered_map<std::string, std::size_t> remaining_indices;
    remaining_indices.reserve(plan.items.size());
    for (std::size_t i = 0; i != plan.items.size(); ++i) {
        remaining_indices.emplace(plan.items[i].instance_id, i);
    }

    auto &rotation = FairRotation(instance_group);
    std::deque<std::string> next_ids;
    std::vector<std::size_t> execution_order;
    execution_order.reserve(plan.items.size());

    // Keep waiting IDs in their previous order, even when usage rankings change.
    // Missing/zero-budget IDs are absent from the new plan and are discarded here.
    for (auto &instance_id : rotation.instance_ids) {
        const auto it = remaining_indices.find(instance_id);
        if (it == remaining_indices.end()) {
            continue;
        }
        execution_order.push_back(it->second);
        next_ids.push_back(std::move(instance_id));
        remaining_indices.erase(it);
    }

    // First use follows the plan's usage order; new eligible IDs join behind waiters.
    for (std::size_t i = 0; i != plan.items.size(); ++i) {
        const auto &instance_id = plan.items[i].instance_id;
        if (remaining_indices.erase(instance_id) != 0) {
            execution_order.push_back(i);
            next_ids.push_back(instance_id);
        }
    }
    rotation.instance_ids = std::move(next_ids);
    return execution_order;
}

CacheReclaimer::FairRotationState &CacheReclaimer::FairRotation(const std::string &name) {
    std::lock_guard<std::mutex> lock(schedule_mutex_);
    return fair_rotation_by_group_[name];
}

CacheReclaimer::GroupLruRotationState &CacheReclaimer::GroupRotation(const std::string &name) {
    std::lock_guard<std::mutex> lock(schedule_mutex_);
    return group_lru_rotation_by_group_[name];
}

// Called with schedule_mutex_ held. References into the maps stay valid
// until the corresponding driver releases its slot.
void CacheReclaimer::PruneFairRotationStates(
    const std::vector<std::shared_ptr<const InstanceGroup>> &instance_groups) noexcept {
    if (slots_.empty() && fair_rotation_by_group_.empty() && group_lru_rotation_by_group_.empty()) {
        return;
    }
    std::unordered_set<std::string> active_groups;
    active_groups.reserve(instance_groups.size());
    for (const auto &instance_group : instance_groups) {
        if (instance_group != nullptr) {
            active_groups.insert(instance_group->name());
        }
    }
    for (auto it = slots_.begin(); it != slots_.end();) {
        if (it->second.in_flight) {
            active_groups.insert(it->first);
        } else if (!active_groups.count(it->first)) {
            it = slots_.erase(it);
            continue;
        }
        ++it;
    }
    auto prune = [&](auto &table) {
        for (auto it = table.begin(); it != table.end();) {
            if (!active_groups.count(it->first)) {
                it = table.erase(it);
            } else {
                ++it;
            }
        }
    };
    prune(fair_rotation_by_group_);
    prune(group_lru_rotation_by_group_);
}

CacheReclaimer::ReclaimResult
CacheReclaimer::TryReclaimOnGroup(const std::shared_ptr<RequestContext> &request_context,
                                  const std::shared_ptr<const InstanceGroup> &instance_group) noexcept {
    ReclaimResult result;
    if (!RoundActive()) {
        // fast exiting in the middle of one job round
        return result;
    }

    if (instance_group == nullptr) {
        LOG_WITH_TRACE(WARN, "instance group is nullptr");
        return result;
    }

    const std::string &ins_gr = instance_group->name();
    const auto cache_config = instance_group->cache_config();
    if (cache_config == nullptr) {
        LOG_WITH_GR(WARN, "cache config is nullptr");
        return result;
    }

    const auto &reclaim_strategy = cache_config->reclaim_strategy();
    if (reclaim_strategy == nullptr) {
        LOG_WITH_GR(WARN, "reclaim strategy is nullptr");
        return result;
    }

    // Retrieve the list before branching, as in the legacy path. The budget
    // policy only changes planning and execution after this point.
    auto [ec, instance_infos] = registry_manager_->ListInstanceInfo(request_context.get(), ins_gr);
    if (ec != ErrorCode::EC_OK) {
        LOG_WITH_GR(WARN, "list instances info failed, error code: [%d]", static_cast<std::int32_t>(ec));
        return result;
    }
    // KVMeta has its own exact-key lifecycle and reclaimer. Do not spend the
    // fixed-block reclaim or migration budget sampling those namespaces.
    instance_infos.erase(std::remove_if(instance_infos.begin(),
                                        instance_infos.end(),
                                        [](const auto &instance) { return instance && IsKvMetaInstance(*instance); }),
                         instance_infos.end());
    if (instance_infos.empty()) {
        return result;
    }

    const auto quota = GetReclaimQuota(*instance_group);
    const auto budget_policy = reclaim_strategy->instance_reclaim_budget_policy();
    const auto run_policy = [&](const std::shared_ptr<GroupCacheBudget> &index_budget) -> ReclaimResult {
        const bool fixed = budget_policy == InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE;
        const bool fair = budget_policy == InstanceReclaimBudgetPolicy::USAGE_PROPORTIONAL || (fixed && index_budget);
        {
            std::lock_guard<std::mutex> lock(schedule_mutex_);
            if (!fair) {
                fair_rotation_by_group_.erase(ins_gr);
            }
            if (budget_policy != InstanceReclaimBudgetPolicy::GROUP_LRU) {
                group_lru_rotation_by_group_.erase(ins_gr);
            }
        }
        if (fair) {
            return TryReclaimOnGroupFair(request_context, instance_group, quota, instance_infos, index_budget);
        }
        if (fixed) {
            return TryReclaimOnGroupLegacy(request_context, instance_group, quota, instance_infos);
        }
        if (budget_policy == InstanceReclaimBudgetPolicy::GROUP_LRU) {
            return TryReclaimOnGroupLru(request_context, instance_group, quota, instance_infos, index_budget);
        }
        LOG_WITH_GR(ERROR, "invalid instance reclaim mode [%d], skip reclaim", static_cast<int>(budget_policy));
        return {};
    };
    const auto &budget = instance_group->cache_budget();
    bool started = false;
    if (budget && budget->ShouldReclaim()) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (const auto sample = budget->ReclaimSample()) {
            started = index_rounds_.try_emplace(budget, IndexRound{sample}).second;
            result.water_level_exceeded = true;
        }
    }
    if (started) {
        // A peer can harvest even the first request while this driver is
        // admitting later batches. Release the driver's count only at the end.
        result = run_policy(budget);
        std::optional<IndexRound> finished;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            auto &round = index_rounds_.at(budget);
            if (--round.pending == 0) {
                if (result.made_progress || result.empty_index_sample) {
                    finished = round;
                } else {
                    // Admission deferred. Keep the sample eligible for a retry.
                    index_rounds_.erase(budget);
                }
            }
        }
        if (finished) {
            FinishIndexRound(budget, *finished);
        }
        if (!result.made_progress && result.empty_index_sample) {
            result.made_progress = run_policy(nullptr).made_progress;
        }
    } else if (!result.water_level_exceeded) {
        result = run_policy(nullptr);
    }

    // Reclaim admission precedes migration preparation in the same cron round. An accepted
    // delete is recorded before preparing the snapshot. Only Locations still in flight
    // at snapshot time are excluded. A peer may already have harvested a terminal Future.
    // Migration also runs independently when only its lower watermark is reached.
    if (migration_manager_ != nullptr && !cache_config->migration_strategies().empty()) {
        TryMigrateOnGroup(request_context, instance_group, quota, instance_infos);
    }

    return result;
}

CacheReclaimer::ReclaimResult CacheReclaimer::TryReclaimOnGroupLegacy(
    const std::shared_ptr<RequestContext> &request_context,
    const std::shared_ptr<const InstanceGroup> &instance_group,
    const InstanceGroupQuota &quota,
    const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos) noexcept {
    ReclaimResult result;
    const auto &reclaim_strategy = instance_group->cache_config()->reclaim_strategy();
    const std::string &ins_gr = instance_group->name();
    const std::int32_t delay_before_delete_ms = reclaim_strategy->delay_before_delete_ms();
    for (const auto &instance_info : instance_infos) {
        if (!instance_info) {
            continue;
        }
        const std::shared_ptr<MetaIndexer> eligible_indexer =
            meta_indexer_manager_->GetMetaIndexer(instance_info->instance_id());
        if (!eligible_indexer) {
            continue;
        }
        const std::int64_t quota_begin_tp = TimestampUtil::GetSteadyTimeUs();
        const auto water_level_exceed =
            GetWaterLevelExceed(request_context.get(), ins_gr, quota, reclaim_strategy, instance_infos);
        METRICS_(cache_reclaimer, reclaim_quota_duration_us) =
            static_cast<double>(TimestampUtil::GetSteadyTimeUs() - quota_begin_tp);
        if (!IsTriggerReclaiming(water_level_exceed)) {
            if (!result.water_level_exceeded) {
                LOG_WITH_GR(DEBUG, "instance group does not trigger reclaiming");
            } else {
                LOG_WITH_GR(DEBUG, "instance group water level satisfied by in-flight delete credit");
            }
            break;
        }

        result.water_level_exceeded = true;
        const std::int64_t begin_tp = TimestampUtil::GetSteadyTimeUs();
        ReclaimAttempt attempt;
        switch (reclaim_strategy->reclaim_policy()) {
        case ReclaimPolicy::POLICY_LFU:
            attempt = ReclaimByLFU(request_context, instance_info, *water_level_exceed, delay_before_delete_ms);
            break;
        case ReclaimPolicy::POLICY_TTL:
            attempt = ReclaimByTTL(request_context, instance_info, *water_level_exceed, delay_before_delete_ms);
            break;
        case ReclaimPolicy::POLICY_UNSPECIFIED:
        case ReclaimPolicy::POLICY_LRU:
        default:
            attempt = ReclaimByLRU(request_context, instance_info, *water_level_exceed, delay_before_delete_ms);
            break;
        }
        METRICS_(cache_reclaimer, reclaim_job_duration_us) =
            static_cast<double>(TimestampUtil::GetSteadyTimeUs() - begin_tp);
        result.made_progress |= attempt == ReclaimAttempt::Submitted;
    }
    return result;
}

CacheReclaimer::ReclaimResult
CacheReclaimer::TryReclaimOnGroupFair(const std::shared_ptr<RequestContext> &request_context,
                                      const std::shared_ptr<const InstanceGroup> &instance_group,
                                      const InstanceGroupQuota &quota,
                                      const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos,
                                      const std::shared_ptr<GroupCacheBudget> &index_budget) noexcept {
    ReclaimResult result;
    bool all_samples_empty = true;
    const auto &reclaim_strategy = instance_group->cache_config()->reclaim_strategy();
    const std::string &ins_gr = instance_group->name();
    const std::int32_t delay_before_delete_ms = reclaim_strategy->delay_before_delete_ms();
    METRICS_(cache_reclaimer, fair_effective_instance_count) = 0;
    METRICS_(cache_reclaimer, fair_planned_instance_count) = 0;
    METRICS_(cache_reclaimer, fair_sampled_instance_count) = 0;
    METRICS_(cache_reclaimer, fair_submitted_instance_count) = 0;

    const auto read_water_level = [&]() {
        const std::int64_t quota_begin_tp = TimestampUtil::GetSteadyTimeUs();
        auto water_level =
            GetWaterLevelExceed(request_context.get(), ins_gr, quota, reclaim_strategy, instance_infos, index_budget);
        METRICS_(cache_reclaimer, reclaim_quota_duration_us) =
            static_cast<double>(TimestampUtil::GetSteadyTimeUs() - quota_begin_tp);
        return water_level;
    };

    const auto log_water_level_unavailable = [&]() {
        if (!RoundActive()) {
            LOG_WITH_GR(DEBUG, "fair plan stopped because reclaimer is stopping or paused");
        } else {
            LOG_WITH_GR(WARN, "fair plan stopped because water level could not be read");
        }
    };

    const auto initial_water_level = read_water_level();
    if (initial_water_level == nullptr) {
        log_water_level_unavailable();
        return result;
    }
    if (!IsTriggerReclaiming(initial_water_level)) {
        LOG_WITH_GR(DEBUG, "instance group does not trigger reclaiming");
        return result;
    }
    result.water_level_exceeded = true;

    FairReclaimPlan plan;
    const auto batch_size = batching_size_.load();
    const auto configured_batch_size = index_budget && batch_size ? kIndexRoundKeys : batch_size;
    const auto sampling_size = sampling_size_.load();
    const auto configured_sampling_size =
        index_budget && sampling_size ? std::max(sampling_size, configured_batch_size) : sampling_size;
    const bool fixed =
        reclaim_strategy->instance_reclaim_budget_policy() == InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE;
    const bool plan_built = BuildFairReclaimPlan(request_context.get(),
                                                 *initial_water_level,
                                                 instance_infos,
                                                 configured_sampling_size,
                                                 configured_batch_size,
                                                 plan,
                                                 fixed);
    METRICS_(cache_reclaimer, fair_zero_weight_skip_count) += plan.zero_weight_instance_count;
    if (plan.sampling_size_normalized) {
        METRICS_(cache_reclaimer, fair_sampling_size_normalized_count) += 1;
    }
    METRICS_(cache_reclaimer, fair_effective_instance_count) = static_cast<double>(plan.effective_instance_count);
    if (!plan_built) {
        result.empty_index_sample = initial_water_level->index_water_level_exceed && !plan.effective_instance_count &&
                                    configured_sampling_size && configured_batch_size;
        return result;
    }

    const auto execution_order = PrepareFairExecutionOrder(ins_gr, plan);
    if (execution_order.empty()) {
        return result;
    }
    auto &rotation = FairRotation(ins_gr);

    std::uint64_t planned_batch_count = 0;
    std::uint64_t planned_sample_count = 0;
    const std::uint64_t capped_item_count = static_cast<std::uint64_t>(plan.capped_item_count);
    for (const auto &item : plan.items) {
        planned_batch_count = SaturatingAdd(planned_batch_count, item.batch_size);
        planned_sample_count = SaturatingAdd(planned_sample_count, item.sampling_size);
        LOG_WITH_GR(DEBUG,
                    "fair plan item instance [%s], weight [%" PRIu64 "], raw batch [%zu], raw sample [%zu], "
                    "batch [%zu], sample [%zu]",
                    item.instance_id.c_str(),
                    item.weight,
                    item.raw_batch_size,
                    item.raw_sampling_size,
                    item.batch_size,
                    item.sampling_size);
    }
    METRICS_(cache_reclaimer, fair_plan_count) += 1;
    METRICS_(cache_reclaimer, fair_planned_batch_count) += planned_batch_count;
    METRICS_(cache_reclaimer, fair_planned_sample_count) += planned_sample_count;
    METRICS_(cache_reclaimer, fair_item_capped_count) += capped_item_count;
    METRICS_(cache_reclaimer, fair_planned_instance_count) = static_cast<double>(plan.items.size());

    LOG_WITH_GR(DEBUG,
                "fair plan dimension [%s], group bytes exceeded [%d], group keys exceeded [%d], "
                "type exceeded [%d], configured batch/sample [%zu/%zu], normalized sample [%zu], "
                "group batch/sample [%zu/%zu], effective/planned instances [%zu/%zu]",
                FairWeightDimensionName(plan.weight_dimension),
                initial_water_level->GetGroupBytesWaterLevelExceed(),
                initial_water_level->GetGroupKeysWaterLevelExceed(),
                initial_water_level->CheckStorageTypeWaterLevelExceed(),
                plan.configured_batch_size,
                plan.configured_sampling_size,
                plan.normalized_sampling_size,
                plan.group_batch_size,
                plan.group_sampling_size,
                plan.effective_instance_count,
                plan.items.size());

    const auto plan_scope_still_active = [&](const WaterLevelExceed &current_water_level) {
        switch (plan.weight_dimension) {
        case FairWeightDimension::STORAGE_TYPE_BYTES:
            for (std::size_t type_index = 1; type_index < static_cast<std::size_t>(DataStorageType::COUNT);
                 ++type_index) {
                const auto type = static_cast<DataStorageType>(type_index);
                if (type == DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS) {
                    continue;
                }
                if (initial_water_level->GetWaterLevelExceedByType(type) !=
                    current_water_level.GetWaterLevelExceedByType(type)) {
                    return false;
                }
            }
            return current_water_level.CheckStorageTypeWaterLevelExceed();
        case FairWeightDimension::GROUP_BYTES:
            return !current_water_level.CheckStorageTypeWaterLevelExceed() &&
                   current_water_level.GetGroupBytesWaterLevelExceed();
        case FairWeightDimension::GROUP_KEYS:
            return SameReclaimScope(*initial_water_level, current_water_level);
        case FairWeightDimension::NONE:
        default:
            return false;
        }
    };

    std::size_t sampled_instance_count = 0;
    std::size_t submitted_instance_count = 0;
    std::shared_ptr<WaterLevelExceed> water_level_before_next_item;
    for (std::size_t i = 0; i != execution_order.size(); ++i) {
        const auto &item = plan.items[execution_order[i]];
        auto water_level_exceed =
            water_level_before_next_item != nullptr ? std::move(water_level_before_next_item) : read_water_level();
        if (water_level_exceed == nullptr) {
            log_water_level_unavailable();
            break;
        }
        if (!IsTriggerReclaiming(water_level_exceed) || !plan_scope_still_active(*water_level_exceed)) {
            const std::size_t remaining = execution_order.size() - i;
            METRICS_(cache_reclaimer, fair_plan_truncated_count) += 1;
            METRICS_(cache_reclaimer, fair_plan_truncated_instance_count) += remaining;
            LOG_WITH_GR(DEBUG,
                        "fair plan stopped before instance [%s], water level satisfied or trigger scope "
                        "changed, remaining items [%zu]",
                        item.instance_id.c_str(),
                        remaining);
            break;
        }

        if (i == 0) {
            LOG_WITH_GR(DEBUG,
                        "fair rotation starts at instance [%s], largest weight instance [%s], planned items [%zu]",
                        item.instance_id.c_str(),
                        plan.items.front().instance_id.c_str(),
                        execution_order.size());
            if (execution_order.front() != 0) {
                METRICS_(cache_reclaimer, fair_rotation_resume_count) += 1;
            }
        }
        ++sampled_instance_count;
        const std::int64_t begin_tp = TimestampUtil::GetSteadyTimeUs();
        switch (reclaim_strategy->reclaim_policy()) {
        case ReclaimPolicy::POLICY_LFU:
            LOG_WITH_TRACE(WARN, "LFU reclaim policy not supported yet; fall back to fair LRU policy");
            break;
        case ReclaimPolicy::POLICY_TTL:
            LOG_WITH_TRACE(WARN, "TTL reclaim policy not supported yet; fall back to fair LRU policy");
            break;
        case ReclaimPolicy::POLICY_UNSPECIFIED:
        case ReclaimPolicy::POLICY_LRU:
        default:
            break;
        }
        const auto attempt = ReclaimByLRUWithBudget(request_context,
                                                    item.instance_info,
                                                    *initial_water_level,
                                                    delay_before_delete_ms,
                                                    item.sampling_size,
                                                    item.batch_size);
        METRICS_(cache_reclaimer, reclaim_job_duration_us) =
            static_cast<double>(TimestampUtil::GetSteadyTimeUs() - begin_tp);

        // An attempt consumes the scheduling turn, not a guaranteed deletion.
        // Failures and empty candidates must also let the next Instance run.
        auto attempted_id = std::move(rotation.instance_ids.front());
        rotation.instance_ids.pop_front();
        rotation.instance_ids.push_back(std::move(attempted_id));
        METRICS_(cache_reclaimer, fair_rotation_advance_count) += 1;

        const bool submitted = attempt == ReclaimAttempt::Submitted;
        result.made_progress = result.made_progress || submitted;
        all_samples_empty &= attempt == ReclaimAttempt::EmptyIndexSample;
        result.empty_index_sample = all_samples_empty;
        if (!submitted) {
            continue;
        }

        ++submitted_instance_count;
        if (i + 1 == execution_order.size()) {
            continue;
        }
        water_level_before_next_item = read_water_level();
        if (water_level_before_next_item == nullptr) {
            log_water_level_unavailable();
            break;
        }
        if (!IsTriggerReclaiming(water_level_before_next_item) ||
            !plan_scope_still_active(*water_level_before_next_item)) {
            const std::size_t remaining = execution_order.size() - i - 1;
            METRICS_(cache_reclaimer, fair_plan_truncated_count) += 1;
            METRICS_(cache_reclaimer, fair_plan_truncated_instance_count) += remaining;
            LOG_WITH_GR(DEBUG,
                        "fair plan stopped after accepted instance [%s], credit satisfied water level or "
                        "trigger scope changed, "
                        "remaining items [%zu]",
                        item.instance_id.c_str(),
                        remaining);
            break;
        }
    }

    METRICS_(cache_reclaimer, fair_sampled_instance_count) = static_cast<double>(sampled_instance_count);
    METRICS_(cache_reclaimer, fair_submitted_instance_count) = static_cast<double>(submitted_instance_count);
    LOG_WITH_GR(DEBUG,
                "fair rotation finished, attempted/submitted instances [%zu/%zu], next instance [%s]",
                sampled_instance_count,
                submitted_instance_count,
                rotation.instance_ids.front().c_str());
    return result;
}

CacheReclaimer::DeleteHandler::DeleteHandler(std::shared_ptr<RequestContext> req_ctx,
                                             std::string ins_id,
                                             std::string ins_gr,
                                             const std::uint64_t blk_count,
                                             const std::uint64_t loc_count,
                                             std::vector<PendingBlockLocation> pending_locations,
                                             BytesByStorageType bytes_by_type,
                                             CountsByStorageType location_counts_by_type,
                                             const std::uint64_t predicted_deleted_keys,
                                             const std::chrono::steady_clock::time_point submitted_at,
                                             const std::chrono::steady_clock::time_point credit_deadline,
                                             std::future<PlanExecuteResult> fut,
                                             std::shared_ptr<std::atomic<bool>> ready)
    : req_ctx_(std::move(req_ctx))
    , ins_id_(std::move(ins_id))
    , ins_gr_(std::move(ins_gr))
    , blk_count_(blk_count)
    , loc_count_(loc_count)
    , pending_locations_(std::move(pending_locations))
    , bytes_by_type_(std::move(bytes_by_type))
    , location_counts_by_type_(std::move(location_counts_by_type))
    , predicted_deleted_keys_(predicted_deleted_keys)
    , submitted_at_(submitted_at)
    , credit_deadline_(credit_deadline)
    , credit_enabled_(true)
    , outcome_unknown_reported_(false)
    , fut_(std::move(fut))
    , ready_(std::move(ready)) {}

void CacheReclaimer::WorkerRoutine() {
    while (!worker_stop_) {
        std::function<void()> task;

        {
            std::unique_lock<std::mutex> lock(task_queue_mutex_);

            if (!task_queue_.empty()) {
                task = std::move(task_queue_.front());
                task_queue_.pop_front();
            }

            if (!task) {
                if (task_queue_.empty()) {
                    cv_task_queue_.wait(lock, [this] { return worker_stop_ || (!task_queue_.empty()); });
                }
                continue;
            }
        }

        if (task) {
            task();
        }
    }
}

bool CacheReclaimer::SubmitTask(std::function<void()> task, bool filter) {
    // A queued, running or overdue task occupies one physical worker slot.
    // Never queue a second wave behind blocked I/O.
    {
        std::lock_guard<std::mutex> lock(schedule_mutex_);
        if (worker_stop_ || !AvailableWorkers() || (round_ && !RoundActive())) {
            return false;
        }
        ++(filter ? active_filter_tasks_ : in_flight_sampling_tasks_);
    }
    {
        std::lock_guard<std::mutex> lock(task_queue_mutex_);
        task_queue_.emplace_back([this,
                                  filter,
                                  task = std::move(task),
                                  round = round_ ? std::optional<RoundContext>(*round_) : std::nullopt]() mutable {
            round_ = round ? &*round : nullptr;
            task();
            round_ = nullptr;
            task = nullptr;
            if (filter) {
                FinishTask(true);
            }
        });
    }
    cv_task_queue_.notify_one();
    return true;
}

void CacheReclaimer::FinishTask(bool filter) {
    {
        std::lock_guard<std::mutex> lock(schedule_mutex_);
        --(filter ? active_filter_tasks_ : in_flight_sampling_tasks_);
    }
    cv_idle_.notify_all();
}

} // namespace kv_cache_manager
