#include <algorithm>
#include <map>
#include <random>
#include <utility>

#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/common/request_context.h"
#include "kv_cache_manager/common/standard_uri.h"
#include "kv_cache_manager/data_storage/data_storage_manager.h"
#include "kv_cache_manager/data_storage/data_storage_uri.h"
#include "kv_cache_manager/manager/free_busy.h"
#include "kv_cache_manager/manager/schedule_plan_executor.h"
#include "kv_cache_manager/meta/meta_indexer.h"
#include "kv_cache_manager/meta/meta_indexer_manager.h"
#include "kv_cache_manager/metrics/metrics_registry.h"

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
    kRetained = 2,
    kFailed = 3,
};

struct SavedSpec {
    std::string uri;
    SpecState state{SpecState::kPending};
    const char *retain_reason{nullptr};
    unsigned route_retries{0};
};

// The delayed closure owns only this batch. Location snapshots, parsed URIs,
// worker permits and strong backend/indexer references live on the call stack.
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
    std::map<std::pair<int64_t, std::string>, std::vector<SavedSpec>> records;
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

    void Stop(const char *reason, const char *detail = nullptr) {
        RecordRetained(*task->resources, reason, records.size());
        for (const auto &[id, uris] : records) {
            KVCM_LOG_WARN("Reclaim delete stopped: %s, instance[%s] key[%ld] location[%s] storage[%s]",
                          detail ? detail : reason,
                          instance.c_str(),
                          id.first,
                          id.second.c_str(),
                          name.c_str());
        }
        Finish(false);
    }

    bool StopIfCancelledOrExpired(bool expired, const char *deadline_reason) {
        if (!task->Active()) {
            Stop("cancelled");
            return true;
        }
        if (expired) {
            Expire(deadline_reason);
            return true;
        }
        return false;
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
                [self]() { self->Stop("cancelled", "executor stopped"); })) {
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
                // The original URI list also pins the registered storage name.
                const auto matches_saved = [&]() {
                    if (it->second.size() != loc->SpecCount()) {
                        return false;
                    }
                    std::string scratch;
                    for (size_t j = 0; j < it->second.size(); ++j) {
                        if (it->second[j].uri != loc->SpecUriView(j, scratch)) {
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
            Stop("instance_changed");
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
            Stop("primary_read", "primary read failed");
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
        if (!task->Active() || meta->GetMetaIndexer(instance) != idx) {
            RecordRetained(*task->resources, "cancelled", targets.size());
            return false;
        }
        KeyVector keys;
        LocationIdsPerKey ids;
        std::vector<std::vector<CacheLocationConstPtr>> expected;
        std::vector<std::vector<MetaSearcher::LocationCADTask>> statuses;
        for (const auto &[key, loc] : targets) {
            if (keys.empty() || keys.back() != key) {
                keys.push_back(key);
                if (retry) {
                    ids.emplace_back();
                    expected.emplace_back();
                } else {
                    statuses.emplace_back();
                }
            }
            if (retry) {
                ids.back().push_back(loc->id());
                expected.back().push_back(loc);
            } else {
                statuses.back().push_back({loc->id(), CacheLocationStatus::CLS_DELETING});
            }
        }
        RequestContext ctx("reclaim_free_cad");
        MetaSearcher searcher(idx);
        std::vector<std::vector<ErrorCode>> results;
        static const std::vector<std::vector<std::string>> kEmptyExpectedValues;
        const auto ec = retry ? searcher.BatchDeleteLocations(&ctx,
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
            const auto n = retry ? ids[i].size() : statuses[i].size();
            for (size_t j = 0; j < n; ++j) {
                const auto code = i < results.size() && j < results[i].size() ? results[i][j] : EC_ERROR;
                const auto &loc = targets[pos++].second;
                if (storage_failed && retry_cad && (code == EC_TIMEOUT || code == EC_ERROR || code == EC_IO_ERROR)) {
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
            // The expected value is checked atomically by CAD. Never send another Free here.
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
                // Without the original URI list a delayed callback cannot identify this allocation.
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

        if (!retry) {
            for (const auto &[key, loc] : targets) {
                auto &saved_specs = records.at({key, loc->id()});
                const size_t spec_count = loc->SpecCount();
                saved_specs.reserve(spec_count);
                for (size_t j = 0; j < spec_count; ++j) {
                    std::string uri = loc->SpecUriString(j);
                    const bool skip = skipped.count(uri) != 0;
                    saved_specs.push_back({std::move(uri), skip ? SpecState::kDone : SpecState::kPending, nullptr});
                }
            }
        }

        struct SentRef {
            size_t target_idx;
            size_t spec_idx;
        };
        std::vector<DataStorageUri> uris_to_send;
        std::vector<SentRef> sent_refs;
        for (size_t target_idx = 0; target_idx < targets.size(); ++target_idx) {
            const auto &[key, loc] = targets[target_idx];
            const auto &saved_specs = records.at({key, loc->id()});
            for (size_t spec_idx = 0; spec_idx < saved_specs.size(); ++spec_idx) {
                if (saved_specs[spec_idx].state == SpecState::kPending) {
                    uris_to_send.emplace_back(saved_specs[spec_idx].uri);
                    sent_refs.push_back({target_idx, spec_idx});
                }
            }
        }

        const auto stop_reason = [&]() -> const char * {
            if (!task->Active()) {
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
                    auto &saved = records.at({key, loc->id()})[ref.spec_idx];
                    saved.state = std::string_view(dispatch_failure_reason) == "dispatch_deadline"
                                      ? SpecState::kFailed
                                      : SpecState::kRetained;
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
                    auto &saved = records.at({key, loc->id()})[ref.spec_idx];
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
                        // A late reply is not evidence that the request missed its dispatch deadline.
                        saved.state = SpecState::kRetained;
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

    void Expire(const char *reason) {
        // A deadline rules out another Free. Revalidate the original URIs for metadata-only cleanup.
        auto idx = indexer.lock();
        if (!idx || meta->GetMetaIndexer(instance) != idx) {
            Stop("instance_changed");
            return;
        }
        ReclaimDeleteLocations current;
        if (ReadTargets(idx, current) != ReadResult::kOk) {
            Stop("primary_read");
            return;
        }
        const auto backend = storage->GetDataStorageBackend(name);
        if (!backend || backend != original_backend.lock() || !backend->SupportsAdaptiveReclaim()) {
            Stop(backend ? "backend_changed" : "backend_unavailable");
            return;
        }
        if (!backend->Writable()) {
            Stop("backend_unavailable");
            return;
        }
        for (auto &[id, specs] : records) {
            for (auto &spec : specs) {
                if (spec.state == SpecState::kPending) {
                    spec.state = SpecState::kFailed;
                    if (!spec.retain_reason) {
                        spec.retain_reason = reason;
                    }
                }
            }
        }
        CompleteTargets(current, idx, true, 0, reason);
    }

    void CompleteTargets(const ReclaimDeleteLocations &targets,
                         const std::shared_ptr<MetaIndexer> &idx,
                         bool retry,
                         uint64_t wait,
                         const char *deadline_reason) {
        if (!task->Active() || meta->GetMetaIndexer(instance) != idx) {
            Stop("cancelled");
            return;
        }
        ReclaimDeleteLocations completed;
        ReclaimDeleteLocations failed_targets;
        std::map<std::string_view, size_t> failed_specs;
        uint64_t waiting_bytes = 0;
        for (size_t i = 0; i < targets.size(); ++i) {
            const auto &[key, loc] = targets[i];
            const auto record_it = records.find({key, loc->id()});
            if (record_it == records.end()) {
                continue;
            }
            bool has_pending = false;
            bool storage_failed = false;
            const char *retain_reason = nullptr;
            for (const auto &saved : record_it->second) {
                if (saved.state == SpecState::kPending) {
                    has_pending = true;
                } else if (saved.state == SpecState::kRetained && !retain_reason) {
                    retain_reason = saved.retain_reason ? saved.retain_reason : "backend_unavailable";
                } else if (saved.state == SpecState::kFailed) {
                    storage_failed = true;
                }
            }
            if (has_pending) {
                waiting_bytes += FreeBusyTask::RecordBytes(*loc, instance.size());
                continue;
            }
            if (storage_failed) {
                failed = true;
                for (const auto &saved : record_it->second) {
                    if (saved.state != SpecState::kFailed) {
                        continue;
                    }
                    ++failed_specs[saved.retain_reason];
                    KVCM_LOG_WARN(
                        "Unconfirmed reclaim Free: %s, instance[%s] key[%ld] location[%s] storage[%s] uri[%s]",
                        saved.retain_reason,
                        instance.c_str(),
                        key,
                        loc->id().c_str(),
                        name.c_str(),
                        saved.uri.c_str());
                }
            }
            records.erase(record_it);
            if (retain_reason) {
                failed = true;
                RecordRetained(*task->resources, retain_reason, 1);
                KVCM_LOG_WARN("Reclaim delete stopped: %s, instance[%s] key[%ld] location[%s] storage[%s]",
                              retain_reason,
                              instance.c_str(),
                              key,
                              loc->id().c_str(),
                              name.c_str());
            } else {
                (storage_failed ? failed_targets : completed).emplace_back(key, loc);
            }
        }
        if (!completed.empty() && !Cad(completed, idx, retry)) {
            failed = true;
            KVCM_LOG_WARN("Reclaim CAD failed instance[%s] storage[%s] locations[%zu]",
                          instance.c_str(),
                          name.c_str(),
                          completed.size());
        }
        if (!failed_targets.empty()) {
            Cad(failed_targets, idx, true, true);
        }
        if (task->resources->metrics && !failed_specs.empty()) {
            try {
                for (const auto &[reason, count] : failed_specs) {
                    task->resources->metrics->GetCounter("cache_reclaimer.delete_failed_specs",
                                                         {{"reason", std::string(reason)}}) += count;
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
            KVCM_LOG_WARN("Invalid reclaim target instance[%s] key[%ld] storage[%s] location[%s]",
                          request.instance_id.c_str(),
                          key,
                          name.c_str(),
                          loc->ToJsonString().c_str());
            RecordRetained(*request.free_busy->resources, "invalid_uri", 1);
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
            batch->Finish(batch->Cad(targets, indexer, false));
            continue;
        }
        uint64_t bytes = 0;
        for (const auto &[key, loc] : targets) {
            bytes += FreeBusyTask::IdBytes(loc->id(), request.instance_id.size(), name.size());
        }
        if (!request.free_busy->Take(bytes)) {
            RecordRetained(*request.free_busy->resources, "budget", targets.size());
            for (const auto &[key, loc] : targets) {
                KVCM_LOG_WARN("No retry ID budget instance[%s] key[%ld] location[%s] storage[%s]",
                              request.instance_id.c_str(),
                              key,
                              loc->id().c_str(),
                              name.c_str());
            }
            batch->Finish(false);
            continue;
        }
        batch->reserved = bytes;
        for (const auto &[key, loc] : targets) {
            batch->records[{key, loc->id()}];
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
