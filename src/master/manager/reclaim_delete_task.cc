#include <algorithm>
#include <map>
#include <random>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/standard_uri.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/manager/free_busy.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

// Use fixed reason labels. Location IDs and exception details belong in logs.
void FreeBusyResources::RecordRetained(const char *reason, size_t count) const {
    if (metrics && count != 0 && reason != nullptr) {
        try {
            metrics->GetCounter("cache_reclaimer.free_busy_retained_location_count", {{"reason", reason}}) += count;
        } catch (const std::exception &e) { KVCM_LOG_WARN("Failed to record retained Free locations: %s", e.what()); }
    }
}

void FreeBusyResources::RecordOutcome(const char *outcome, DeleteSize size) const {
    if (!metrics || !size.locations) {
        return;
    }
    try {
        const MetricsTags tags{{"outcome", outcome}};
        metrics->GetCounter("cache_reclaimer.delete_result_locations", tags) += size.locations;
        metrics->GetCounter("cache_reclaimer.delete_result_bytes", tags) += size.bytes;
    } catch (const std::exception &e) { KVCM_LOG_WARN("Failed to record reclaim outcome: %s", e.what()); }
}

namespace {
using Clock = FreeBusyTask::Clock;
using Millis = std::chrono::milliseconds;

uint64_t LocationBytes(const CacheLocation &location) {
    uint64_t bytes = 0;
    if (location.GetValidatedTotalSize(bytes)) {
        return bytes;
    }
    std::string scratch;
    for (size_t i = 0; i < location.SpecCount(); ++i) {
        uint64_t size = 0;
        if (!location.TryGetSpecSize(i, size)) {
            size = 0;
            StandardUri::ExtractValidParamAs<uint64_t>(location.SpecUriView(i, scratch), "size", size);
        }
        bytes += size;
    }
    return bytes;
}

// Operational limit for starting another attempt, measured from the first physical delete.
constexpr Millis kRetryDeadline = std::chrono::seconds(30);
constexpr unsigned kMaxRouteRetries = 2;

void RecordRetained(const FreeBusyResources &resources, const char *reason, size_t count) {
    resources.RecordRetained(reason, count);
}

bool HasControlBlock(const std::weak_ptr<DataStorageBackend> &ref) {
    const std::weak_ptr<DataStorageBackend> empty{};
    return ref.owner_before(empty) || empty.owner_before(ref);
}

uint64_t Jitter(uint64_t base, uint64_t max_ms) {
    thread_local std::mt19937 random(std::random_device{}());
    const auto low = base == max_ms ? std::max<uint64_t>(1, base * 4 / 5) : base;
    return std::uniform_int_distribution<uint64_t>(low, std::min(max_ms, base + base / 4))(random);
}

struct TaskCompletion {
    std::mutex mutex;
    size_t remaining = 0;
    PlanExecuteResult result;
    std::function<void(PlanExecuteResult)> done;

    void FinishBatch(bool ok) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!ok && result.status == EC_OK) {
            result = {EC_PARTIAL_OK, "reclaim delete or CAD failed", true};
        }
        if (--remaining == 0) {
            done(std::move(result));
        }
    }
};

enum class SpecState : uint8_t {
    kPending = 0,
    kDone = 1,
    kFailed = 2,
};

struct SavedSpec {
    SpecState state{SpecState::kPending};
    const char *retain_reason{nullptr};
    unsigned route_retries{0};
};

// Reuse the immutable snapshot instead of copying every URI. It also supplies
// the expected value for metadata cleanup if the next Free cannot be issued.
struct SavedLocation {
    CacheLocationConstPtr original;
    std::vector<SavedSpec> specs;
};

// Parsed URIs, worker permits and strong backend/indexer references stay on the call stack.
struct Batch : std::enable_shared_from_this<Batch> {
    Batch(SchedulePlanExecutor &executor,
          std::shared_ptr<DataStorageManager> storage,
          std::shared_ptr<MetaIndexerManager> meta,
          const std::shared_ptr<MetaIndexer> &indexer,
          const CacheLocationDelRequest &request,
          std::string name,
          std::shared_ptr<TaskCompletion> completion)
        : executor(executor)
        , storage(std::move(storage))
        , meta(std::move(meta))
        , indexer(indexer)
        , task(request.free_busy)
        , reservation(request.reservation)
        , instance(request.instance_id)
        , name(std::move(name))
        , completion(std::move(completion))
        , original_backend(this->reservation ? this->reservation->ExpectedBackend(this->name)
                                             : std::weak_ptr<DataStorageBackend>{})
        , next_delay(task->initial_ms) {}

    SchedulePlanExecutor &executor;
    const std::shared_ptr<DataStorageManager> storage;
    const std::shared_ptr<MetaIndexerManager> meta;
    const std::weak_ptr<MetaIndexer> indexer;
    const std::shared_ptr<FreeBusyTask> task;
    const std::shared_ptr<DeleteReservation> reservation;
    const std::string instance, name;
    const std::shared_ptr<TaskCompletion> completion;
    std::map<std::pair<int64_t, std::string>, SavedLocation> records;
    std::weak_ptr<DataStorageBackend> original_backend;
    bool attempted = false;
    uint64_t reserved = 0;
    uint64_t next_delay;
    Clock::time_point deadline;
    bool failed = false;
    bool holds_slot = false;
    bool retried_primary_read = false;

    void ReleaseSlot() {
        if (holds_slot) {
            --task->resources->executing_retries;
            holds_slot = false;
        }
    }

    ~Batch() { task->resources->reserved.fetch_sub(reserved); }

    void Finish(bool ok) {
        ReleaseSlot();
        records.clear();
        task->resources->reserved.fetch_sub(reserved);
        reserved = 0;
        if (reservation) {
            reservation->ReleaseStorage(name);
        }
        completion->FinishBatch(ok && !failed);
    }

    // Also used by the executor's synchronous cancellation callback. Never issue metadata I/O here.
    void Retain(const char *reason) {
        RecordRetained(*task->resources, reason, records.size());
        Finish(false);
    }

    bool IsActive() const { return task->Active() && executor.TaskEpochIsCurrent(); }

    void Stop(const char *reason, const char *detail) {
        if (!IsActive()) {
            Retain("cancelled");
            return;
        }
        ReleaseSlot();
        auto idx = indexer.lock();
        if (!idx || meta->GetMetaIndexer(instance) != idx) {
            Retain("instance_changed");
            return;
        }
        KVCM_LOG_WARN("Reclaim Free stopped: %s, instance[%s] storage[%s]", detail, instance.c_str(), name.c_str());
        ReclaimDeleteLocations remaining;
        remaining.reserve(records.size());
        for (const auto &[id, record] : records) {
            remaining.emplace_back(id.first, record.original);
        }
        CompleteTargets(remaining, idx, /*retry=*/true, 0, reason, /*stop=*/true);
    }

    bool StopIfCancelledOrExpired(bool expired, const char *deadline_reason) {
        if (!IsActive()) {
            Retain("cancelled");
            return true;
        }
        if (!expired) {
            return false;
        }

        // Backoff may outlive the original allocation. Filter stale targets before counting or deleting them.
        auto idx = indexer.lock();
        if (!idx || meta->GetMetaIndexer(instance) != idx) {
            Retain("instance_changed");
            return true;
        }
        ReclaimDeleteLocations current;
        if (ReadTargets(idx, current) != ReadResult::kOk) {
            Retain("primary_read");
        } else if (current.empty()) {
            Finish(true);
        } else {
            CompleteTargets(current, idx, /*retry=*/true, 0, deadline_reason, /*stop=*/true);
        }
        return true;
    }

    void Schedule(uint64_t wait_ms, const char *deadline_reason) {
        ReleaseSlot();
        const auto left = std::chrono::duration_cast<Millis>(deadline - Clock::now()).count();
        if (StopIfCancelledOrExpired(left <= 0 || wait_ms >= static_cast<uint64_t>(left), deadline_reason)) {
            return;
        }
        auto self = shared_from_this();
        if (!executor.SubmitTask(
                reservation && reservation->source == DeleteSource::Trim ? ScheduleTaskClass::kSystem
                                                                         : ScheduleTaskClass::kReclaim,
                [self, deadline_reason]() {
                    try {
                        self->Retry(deadline_reason);
                    } catch (const std::exception &e) {
                        self->Stop("local_error", e.what());
                    } catch (...) {
                        self->Stop("local_error", "retry exception");
                    }
                },
                Millis(wait_ms),
                [self]() { self->Retain("cancelled"); })) {
            Stop("local_error", "retry submission rejected");
        }
    }

    enum class ReadResult {
        kOk,
        kRetryable,
        kFailed
    };

    ReadResult ReadTargets(const std::shared_ptr<MetaIndexer> &idx, ReclaimDeleteLocations &out) {
        KeyVector keys;
        for (const auto &[id, _] : records) {
            if (keys.empty() || keys.back() != id.first) {
                keys.push_back(id.first);
            }
        }
        RequestContext ctx("reclaim_free_retry");
        CacheLocationMapVector maps;
        auto read = idx->GetLocationsFromPrimary(&ctx, keys, maps);
        if (read.error_codes.size() != keys.size() || maps.size() != keys.size()) {
            return ReadResult::kFailed;
        }
        // Validate the entire read before dropping records or assembling a partial delete.
        bool retryable_error = false;
        for (auto ec : read.error_codes) {
            if (ec == EC_ERROR || ec == EC_TIMEOUT || ec == EC_IO_ERROR) {
                retryable_error = true;
            } else if (ec != EC_OK && ec != EC_NOENT) {
                return ReadResult::kFailed;
            }
        }
        if (retryable_error) {
            return ReadResult::kRetryable;
        }
        auto it = records.begin();
        for (size_t i = 0; i < keys.size(); ++i) {
            while (it != records.end() && it->first.first == keys[i]) {
                const auto found = maps[i].find(it->first.second);
                const auto loc = found == maps[i].end() ? nullptr : found->second;
                const auto matches_saved = [&]() {
                    const auto &original = *it->second.original;
                    if (original.SpecCount() != loc->SpecCount()) {
                        return false;
                    }
                    std::string before, now;
                    for (size_t j = 0; j < original.SpecCount(); ++j) {
                        if (original.SpecUriView(j, before) != loc->SpecUriView(j, now)) {
                            return false;
                        }
                    }
                    return true;
                };
                if (read.error_codes[i] == EC_NOENT || !loc || loc->status() != CacheLocationStatus::CLS_DELETING ||
                    !matches_saved()) {
                    it = records.erase(it);
                    continue;
                }
                out.emplace_back(keys[i], loc);
                ++it;
            }
        }
        return ReadResult::kOk;
    }

    void Retry(const char *deadline_reason) {
        if (StopIfCancelledOrExpired(Clock::now() >= deadline, deadline_reason)) {
            return;
        }
        if (!task->resources->TryStartRetry(executor.GetWorkerCount())) {
            Schedule(Jitter(task->initial_ms, task->max_ms), "slot_deadline");
            return;
        }
        holds_slot = true;
        auto idx = indexer.lock();
        if (!idx || meta->GetMetaIndexer(instance) != idx) {
            Retain("instance_changed");
            return;
        }
        ReclaimDeleteLocations current;
        const auto read = ReadTargets(idx, current);
        if (read == ReadResult::kRetryable && !retried_primary_read) {
            retried_primary_read = true;
            Schedule(Jitter(task->initial_ms, task->max_ms), "primary_read");
            return;
        }
        if (read != ReadResult::kOk) {
            Retain("primary_read");
            return;
        }
        if (current.empty()) {
            Finish(true);
            return;
        }
        Send(current, idx, true);
    }

    bool Cad(const ReclaimDeleteLocations &targets,
             const std::shared_ptr<MetaIndexer> &idx,
             bool retry,
             bool storage_failed = false,
             bool retry_cad = true) {
        if (!IsActive()) {
            RecordRetained(*task->resources, "cancelled", targets.size());
            return false;
        }
        if (meta->GetMetaIndexer(instance) != idx) {
            RecordRetained(*task->resources, "instance_changed", targets.size());
            return false;
        }
        const bool check_snapshot = retry || storage_failed;
        KeyVector keys;
        LocationIdsPerKey ids;
        std::vector<std::vector<CacheLocationConstPtr>> expected;
        std::vector<std::vector<MetaSearcher::LocationCADTask>> statuses;
        for (const auto &[key, loc] : targets) {
            if (keys.empty() || keys.back() != key) {
                keys.push_back(key);
                if (check_snapshot) {
                    ids.emplace_back();
                    expected.emplace_back();
                } else {
                    statuses.emplace_back();
                }
            }
            if (check_snapshot) {
                ids.back().push_back(loc->id());
                expected.back().push_back(loc);
            } else {
                statuses.back().push_back({loc->id(), CacheLocationStatus::CLS_DELETING});
            }
        }
        RequestContext ctx("reclaim_free_cad");
        MetaSearcher searcher(idx);
        std::vector<std::vector<ErrorCode>> results;
        if (!IsActive()) {
            RecordRetained(*task->resources, "cancelled", targets.size());
            return false;
        }
        static const std::vector<std::vector<std::string>> kEmptyExpectedValues;
        const auto ec = check_snapshot ? searcher.BatchDeleteLocations(&ctx,
                                                                       keys,
                                                                       ids,
                                                                       results,
                                                                       kEmptyExpectedValues,
                                                                       /*adjust_storage_usage=*/true,
                                                                       /*adjust_reclaimed_key_count=*/true,
                                                                       /*maintenance_no_touch=*/false,
                                                                       /*force_delete_on_noent=*/false,
                                                                       &expected)
                                       : searcher.BatchCADLocationStatus(&ctx, keys, statuses, results);
        DeleteSize cleared, skipped, unresolved;
        ReclaimDeleteLocations again;
        size_t pos = 0;
        for (size_t i = 0; i < keys.size(); ++i) {
            const auto n = check_snapshot ? ids[i].size() : statuses[i].size();
            for (size_t j = 0; j < n; ++j) {
                const auto code = i < results.size() && j < results[i].size() ? results[i][j] : EC_ERROR;
                const auto &loc = targets[pos++].second;
                if (retry_cad && (code == EC_TIMEOUT || code == EC_ERROR || code == EC_IO_ERROR)) {
                    again.emplace_back(keys[i], loc);
                    continue;
                }
                auto &out = code == EC_OK ? cleared : code == EC_MISMATCH || code == EC_NOENT ? skipped : unresolved;
                ++out.locations;
                if (task->resources->metrics) {
                    out.bytes += LocationBytes(*loc);
                }
            }
        }
        const auto &resources = *task->resources;
        resources.RecordOutcome(storage_failed ? "storage_failed" : "released", cleared);
        resources.RecordOutcome("changed", skipped);
        resources.RecordOutcome("cad_failed", unresolved);
        if (unresolved.locations) {
            KVCM_LOG_WARN("Reclaim CAD failed instance[%s] storage[%s] locations[%lu] ec[%d]",
                          instance.c_str(),
                          name.c_str(),
                          unresolved.locations,
                          ec);
        }
        if (!again.empty()) {
            // Recheck task ownership and the expected value on retry. Never send another Free here.
            return Cad(again, idx, true, storage_failed, false) && !unresolved.locations && !skipped.locations;
        }
        return !unresolved.locations && !skipped.locations && ec == EC_OK;
    }

    void Send(const ReclaimDeleteLocations &targets,
              const std::shared_ptr<MetaIndexer> &idx,
              bool retry,
              const std::set<std::string> &skipped = {}) {
        uint64_t needed = 0;
        for (const auto &[key, loc] : targets) {
            needed += FreeBusyTask::RecordBytes(*loc, instance.size());
        }
        if (needed > reserved) {
            const auto extra = needed - reserved;
            if (!(retry ? task->resources->Reserve(extra) : task->Take(extra))) {
                Stop("budget", "insufficient budget for original Free targets");
                return;
            }
        } else if (needed < reserved) {
            // ReadTargets dropped locations. Their reservations are available to other batches now.
            task->resources->reserved.fetch_sub(reserved - needed);
        }
        reserved = needed;
        if (StopIfCancelledOrExpired(retry && Clock::now() >= deadline, "dispatch_deadline")) {
            return;
        }

        struct SentRef {
            size_t target_idx;
            size_t spec_idx;
        };
        std::vector<DataStorageUri> uris_to_send;
        std::vector<SentRef> sent_refs;
        for (size_t target_idx = 0; target_idx < targets.size(); ++target_idx) {
            const auto &[key, loc] = targets[target_idx];
            auto &specs = records.at({key, loc->id()}).specs;
            if (!retry) {
                specs.resize(loc->SpecCount());
            }
            std::string scratch;
            for (size_t spec_idx = 0; spec_idx < specs.size(); ++spec_idx) {
                if (specs[spec_idx].state != SpecState::kPending) {
                    continue;
                }
                const auto uri = loc->SpecUriView(spec_idx, scratch);
                if (!skipped.empty() && skipped.count(std::string(uri))) {
                    specs[spec_idx].state = SpecState::kDone;
                    continue;
                }
                uris_to_send.emplace_back(uri);
                sent_refs.push_back({target_idx, spec_idx});
            }
        }

        const auto stop_reason = [&]() -> const char * {
            if (!IsActive()) {
                return "cancelled";
            }
            return retry && Clock::now() >= deadline ? "dispatch_deadline" : nullptr;
        };

        const char *dispatch_failure_reason = nullptr;
        DataStorageDeleteResult reply;
        if (!uris_to_send.empty()) {
            const bool check_original = std::exchange(attempted, true) || HasControlBlock(original_backend);
            auto can_send = [&] { return stop_reason() == nullptr; };
            reply = storage->WithRegisteredBackend(name, [&](const auto &current) -> DataStorageDeleteResult {
                if (!current || (check_original && original_backend.lock() != current)) {
                    dispatch_failure_reason = !current ? "backend_unavailable" : "backend_changed";
                    return {};
                }
                if (!current->SupportsAdaptiveReclaim()) {
                    dispatch_failure_reason = "backend_changed";
                    return {};
                }
                if (!current->Writable()) {
                    dispatch_failure_reason = "backend_unavailable";
                    return {};
                }
                if (const char *reason = stop_reason()) {
                    dispatch_failure_reason = reason;
                    return {};
                }
                original_backend = current;
                DataStorageDeleteOptions options{can_send};
                if (retry) {
                    options.retry_deadline = deadline;
                }
                return current->Delete(uris_to_send, "location_del_task_trace", options);
            });
        }
        ReleaseSlot();

        size_t effective_busy_count = 0;
        if (!uris_to_send.empty()) {
            if (dispatch_failure_reason) {
                for (const auto &ref : sent_refs) {
                    const auto &[key, loc] = targets[ref.target_idx];
                    auto &saved = records.at({key, loc->id()}).specs[ref.spec_idx];
                    saved.state = SpecState::kFailed;
                    saved.retain_reason = dispatch_failure_reason;
                }
            } else {
                if (reply.items.size() != uris_to_send.size()) {
                    Stop("local_error", "storage returned an inconsistent item count");
                    return;
                }
                if (retry) {
                    task->resources->retry_attempts += reply.requests_sent;
                }
                bool has_busy_item = false;
                for (size_t i = 0; i < sent_refs.size(); ++i) {
                    const auto &ref = sent_refs[i];
                    const auto &[key, loc] = targets[ref.target_idx];
                    auto &saved = records.at({key, loc->id()}).specs[ref.spec_idx];
                    const auto &item = reply.items[i];
                    switch (item.outcome) {
                    case DataStorageDeleteOutcome::kRouteUnavailable:
                        saved.retain_reason = "route_unknown";
                        saved.state =
                            saved.route_retries++ < kMaxRouteRetries ? SpecState::kPending : SpecState::kFailed;
                        break;
                    case DataStorageDeleteOutcome::kFailed:
                        saved.state = SpecState::kFailed;
                        saved.retain_reason = item.retain_reason ? item.retain_reason : "storage_error";
                        break;
                    case DataStorageDeleteOutcome::kBusy:
                        saved.state = SpecState::kPending;
                        saved.retain_reason = nullptr;
                        has_busy_item = true;
                        break;
                    case DataStorageDeleteOutcome::kRetained:
                        // No physical request is safe. The admitted metadata can still be retired by CAD.
                        saved.state = SpecState::kFailed;
                        saved.retain_reason = item.retain_reason ? item.retain_reason : "backend_unavailable";
                        break;
                    case DataStorageDeleteOutcome::kDeleted:
                        saved.state = SpecState::kDone;
                        saved.retain_reason = nullptr;
                        if (item.error != EC_OK && item.error != EC_NOENT) {
                            saved.state = SpecState::kFailed;
                            saved.retain_reason = "storage_error";
                        }
                        break;
                    }
                }
                effective_busy_count = reply.busy_count ? reply.busy_count : (has_busy_item ? 1 : 0);
                if (effective_busy_count) {
                    task->resources->busy_replies += effective_busy_count;
                }
            }
        }

        const uint64_t wait =
            effective_busy_count ? std::max(Jitter(next_delay, task->max_ms), reply.retry_after_ms) : 0;
        if (effective_busy_count || reply.recovery_confirmed) {
            // An oversized hint expires this batch, but must not freeze admission for the whole storage.
            task->Record(name, effective_busy_count ? std::min<uint64_t>(wait, kRetryDeadline.count()) : 0);
        }
        CompleteTargets(targets, idx, retry, wait, effective_busy_count ? "busy_deadline" : "route_unknown");
    }

    void CompleteTargets(const ReclaimDeleteLocations &targets,
                         const std::shared_ptr<MetaIndexer> &idx,
                         bool retry,
                         uint64_t wait,
                         const char *deadline_reason,
                         bool stop = false) {
        if (!IsActive()) {
            Retain("cancelled");
            return;
        }
        ReclaimDeleteLocations completed;
        ReclaimDeleteLocations failed_targets;
        struct FailureSummary {
            size_t count = 0;
            size_t target = 0;
            size_t spec = 0;
        };
        std::map<std::string_view, FailureSummary> failed_specs;
        uint64_t waiting_bytes = 0;
        for (size_t i = 0; i < targets.size(); ++i) {
            const auto &[key, loc] = targets[i];
            const auto record_it = records.find({key, loc->id()});
            if (record_it == records.end()) {
                continue;
            }
            bool has_pending = false;
            auto &specs = record_it->second.specs;
            bool storage_failed = stop && specs.empty();
            for (size_t j = 0; j < specs.size(); ++j) {
                auto &saved = specs[j];
                if (stop && saved.state == SpecState::kPending) {
                    saved.state = SpecState::kFailed;
                    if (!saved.retain_reason) {
                        saved.retain_reason = deadline_reason;
                    }
                }
                has_pending |= saved.state == SpecState::kPending;
                if (saved.state == SpecState::kFailed) {
                    storage_failed = true;
                    // Consume the reason once. A Busy sibling can keep this record across retries.
                    if (const char *reason = std::exchange(saved.retain_reason, nullptr)) {
                        auto &summary = failed_specs[reason];
                        if (++summary.count == 1) {
                            summary.target = i;
                            summary.spec = j;
                        }
                    }
                }
            }
            // ReadTargets may drop this Location during backoff. Its terminal failure still counts.
            failed |= storage_failed;
            if (has_pending) {
                waiting_bytes += FreeBusyTask::RecordBytes(*loc, instance.size());
                continue;
            }
            records.erase(record_it);
            (storage_failed ? failed_targets : completed).emplace_back(key, loc);
        }
        if (!completed.empty() && !Cad(completed, idx, retry)) {
            failed = true;
            KVCM_LOG_WARN("Reclaim CAD failed instance[%s] storage[%s] locations[%zu]",
                          instance.c_str(),
                          name.c_str(),
                          completed.size());
        }
        if (!failed_targets.empty()) {
            Cad(failed_targets, idx, retry, /*storage_failed=*/true);
        }
        for (const auto &[reason, summary] : failed_specs) {
            const auto &[key, loc] = targets[summary.target];
            KVCM_LOG_WARN("Unconfirmed reclaim Free: %s, instance[%s] storage[%s] batch_locations[%zu] "
                          "failed_specs[%zu] sample_key[%ld] sample_location[%s] sample_uri[%s]",
                          reason.data(),
                          instance.c_str(),
                          name.c_str(),
                          targets.size(),
                          summary.count,
                          key,
                          loc->id().c_str(),
                          loc->SpecUriString(summary.spec).c_str());
        }
        if (task->resources->metrics && !failed_specs.empty()) {
            try {
                for (const auto &[reason, summary] : failed_specs) {
                    task->resources->metrics->GetCounter("cache_reclaimer.delete_failed_specs",
                                                         {{"reason", std::string(reason)}}) += summary.count;
                }
            } catch (const std::exception &e) { KVCM_LOG_WARN("Failed to count failed reclaim specs: %s", e.what()); }
        }
        if (records.empty()) {
            Finish(true);
            return;
        }
        task->resources->reserved.fetch_sub(reserved - waiting_bytes);
        reserved = waiting_bytes;
        if (!wait) {
            wait = Jitter(next_delay, task->max_ms);
        }
        KVCM_LOG_DEBUG("Reclaim delete pending instance[%s] storage[%s] locations[%zu] retry[%d] wait_ms[%lu]",
                       instance.c_str(),
                       name.c_str(),
                       records.size(),
                       retry,
                       wait);
        next_delay = std::min(next_delay * 2, task->max_ms);
        Schedule(wait, deadline_reason);
    }
};
} // namespace

void SchedulePlanExecutor::RunReclaimDeleteTask(const CacheLocationDelRequest &request,
                                                const std::shared_ptr<MetaIndexer> &indexer,
                                                std::function<void(PlanExecuteResult)> complete) {
    ReclaimDeleteLocations locations;
    auto result = DoLocationDelTask(request, indexer, &locations);
    struct StorageGroup {
        ReclaimDeleteLocations locations;
        std::set<std::string> skipped;
        bool has_requests{false};
    };
    std::map<std::string, StorageGroup> groups;
    std::string scratch;
    for (const auto &[key, loc] : locations) {
        const size_t spec_count = loc->SpecCount();
        std::string name;
        bool valid = spec_count > 0;
        if (valid) {
            std::string_view first_host;
            if (loc->TryGetSpecHostName(0, first_host)) {
                name.assign(first_host);
                valid = !name.empty();
            } else {
                const DataStorageUri first_uri(loc->SpecUriView(0, scratch));
                if (first_uri.Valid() && !first_uri.GetHostName().empty()) {
                    name = first_uri.GetHostName();
                } else {
                    valid = false;
                }
            }
        }
        for (size_t i = 1; valid && i < spec_count; ++i) {
            std::string_view spec_host;
            if (loc->TryGetSpecHostName(i, spec_host)) {
                if (spec_host != name) {
                    valid = false;
                    break;
                }
                continue;
            }
            const DataStorageUri parsed(loc->SpecUriView(i, scratch));
            if (!parsed.Valid() || parsed.GetHostName() != name) {
                valid = false;
                break;
            }
        }
        if (!valid) {
            // The empty host is reserved for metadata-only cleanup of malformed targets.
            groups[""].locations.emplace_back(key, loc);
            result = {EC_PARTIAL_OK, "invalid reclaim Location", true};
            continue;
        }
        auto &group = groups[name];
        const bool skip_missing =
            !request.confirmed_missing_uris.empty() && data_storage_manager_->ShouldSkipConfirmedMissingDelete(name);
        if (!skip_missing) {
            group.has_requests = true;
        } else {
            for (size_t i = 0; i < spec_count; ++i) {
                const std::string raw_uri = loc->SpecUriString(i);
                if (request.confirmed_missing_uris.count(DataStorageUri(raw_uri).ToUriString())) {
                    group.skipped.insert(raw_uri);
                } else {
                    group.has_requests = true;
                }
            }
        }
        group.locations.emplace_back(key, loc);
    }
    if (request.reservation) {
        std::set<std::string> active;
        for (const auto &entry : groups) {
            active.insert(entry.first);
        }
        request.reservation->RetainStorageBatches(active);
    }
    if (groups.empty()) {
        request.free_busy->ReleaseUnused();
        complete(std::move(result));
        return;
    }
    auto completion = std::make_shared<TaskCompletion>();
    completion->done = std::move(complete);
    completion->result = std::move(result);
    // The extra reference keeps the Future pending through release of unused memory.
    completion->remaining = groups.size() + 1;
    std::vector<std::shared_ptr<Batch>> batches;
    for (auto &[name, group] : groups) {
        const auto &targets = group.locations;
        auto batch =
            std::make_shared<Batch>(*this, data_storage_manager_, meta_manager_, indexer, request, name, completion);
        if (!group.has_requests) {
            if (name.empty()) {
                const auto &[key, loc] = targets.front();
                KVCM_LOG_WARN("Invalid reclaim targets instance[%s] locations[%zu] sample_key[%ld] sample_location[%s]",
                              request.instance_id.c_str(),
                              targets.size(),
                              key,
                              loc->id().c_str());
            }
            batch->Finish(batch->Cad(targets, indexer, /*retry=*/false, /*storage_failed=*/name.empty()));
            continue;
        }
        uint64_t bytes = 0;
        for (const auto &[key, loc] : targets) {
            bytes += FreeBusyTask::IdBytes(loc->id(), request.instance_id.size(), name.size());
        }
        if (!request.free_busy->Take(bytes)) {
            KVCM_LOG_WARN("No Free retry budget, instance[%s] storage[%s] locations[%zu]",
                          request.instance_id.c_str(),
                          name.c_str(),
                          targets.size());
            batch->Cad(targets, indexer, /*retry=*/false, /*storage_failed=*/true);
            batch->Finish(false);
            continue;
        }
        batch->reserved = bytes;
        for (const auto &[key, loc] : targets) {
            batch->records[{key, loc->id()}].original = loc;
        }
        batches.push_back(std::move(batch));
    }
    for (auto &batch : batches) {
        batch->deadline = Clock::now() + kRetryDeadline;
        try {
            const auto &group = groups.at(batch->name);
            batch->Send(group.locations, indexer, false, group.skipped);
        } catch (const std::exception &e) {
            batch->Stop("local_error", e.what());
        } catch (...) {
            batch->Stop("local_error", "initial Free exception");
        }
    }
    request.free_busy->ReleaseUnused();
    completion->FinishBatch(true);
}

} // namespace kv_cache_manager
