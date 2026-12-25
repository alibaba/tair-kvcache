#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <unordered_set>

#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/cache_reclaim_strategy.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/manager/cache_reclaimer.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"

namespace kv_cache_manager {

struct CacheReclaimer::SamplingNotifier {
    std::mutex mux;
    std::condition_variable cv;
    std::atomic<std::uint64_t> completed_seq{0};

    void Notify() noexcept {
        {
            std::lock_guard<std::mutex> lock(mux);
            completed_seq.fetch_add(1, std::memory_order_release);
        }
        cv.notify_one();
    }
};

std::future<CacheReclaimer::SamplingResult>
CacheReclaimer::SubmitSamplingTask(std::function<SamplingResult()> sample,
                                   std::shared_ptr<std::atomic<bool>> ready,
                                   std::shared_ptr<SamplingNotifier> notifier) {
    struct SamplingTaskCompletion {
        SamplingTaskCompletion(std::shared_ptr<std::promise<SamplingResult>> p,
                               std::shared_ptr<std::atomic<bool>> r,
                               std::shared_ptr<SamplingNotifier> n)
            : promise(std::move(p)), ready(std::move(r)), notifier(std::move(n)) {}

        SamplingTaskCompletion(const SamplingTaskCompletion &) = delete;
        SamplingTaskCompletion &operator=(const SamplingTaskCompletion &) = delete;
        SamplingTaskCompletion(SamplingTaskCompletion &&) = delete;
        SamplingTaskCompletion &operator=(SamplingTaskCompletion &&) = delete;

        ~SamplingTaskCompletion() {
            if (!completed) {
                promise.reset();
                if (ready) {
                    ready->store(true, std::memory_order_release);
                }
                if (notifier) {
                    notifier->Notify();
                }
            }
        }

        void Complete(SamplingResult result) noexcept {
            completed = true;
            promise->set_value(std::move(result));
            if (ready) {
                ready->store(true, std::memory_order_release);
            }
            if (notifier) {
                notifier->Notify();
            }
        }

        std::shared_ptr<std::promise<SamplingResult>> promise;
        std::shared_ptr<std::atomic<bool>> ready;
        std::shared_ptr<SamplingNotifier> notifier;
        bool completed{false};
    };

    auto promise = std::make_shared<std::promise<SamplingResult>>();
    auto future = promise->get_future();
    auto completion =
        std::make_shared<SamplingTaskCompletion>(std::move(promise), std::move(ready), std::move(notifier));
    in_flight_sampling_tasks_.fetch_add(1);
    SubmitTask([this, sample = std::move(sample), completion = std::move(completion)]() {
        SamplingResult result;
        try {
            result = sample();
        } catch (...) {
            result = SamplingResult{};
            KVCM_LOG_WARN("key sampling task threw an exception");
        }
        in_flight_sampling_tasks_.fetch_sub(1);
        completion->Complete(std::move(result));
    });
    return future;
}

bool CacheReclaimer::SameReclaimScope(const WaterLevelExceed &initial, const WaterLevelExceed &current) noexcept {
    if (initial.CheckStorageTypeWaterLevelExceed()) {
        if (!current.CheckStorageTypeWaterLevelExceed()) {
            return false;
        }
        for (std::size_t i = 1; i < static_cast<std::size_t>(DataStorageType::COUNT); ++i) {
            const auto type = static_cast<DataStorageType>(i);
            if (initial.GetWaterLevelExceedByType(type) != current.GetWaterLevelExceedByType(type)) {
                return false;
            }
        }
        return true;
    }
    if (current.CheckStorageTypeWaterLevelExceed()) {
        return false;
    }
    if (initial.index_water_level_exceed) {
        return current.index_water_level_exceed;
    }
    if (initial.GetGroupBytesWaterLevelExceed()) {
        return current.GetGroupBytesWaterLevelExceed();
    }
    return initial.GetGroupKeysWaterLevelExceed() && current.GetGroupKeysWaterLevelExceed() &&
           !current.GetGroupBytesWaterLevelExceed();
}

bool CacheReclaimer::BuildGroupLruPlan(const RequestContext *request_context,
                                       const std::string &instance_group,
                                       const WaterLevelExceed &scope,
                                       const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos,
                                       std::size_t configured_sampling_size,
                                       std::size_t configured_batch_size,
                                       GroupLruPlan &out_plan) noexcept {
    out_plan = GroupLruPlan{};
    if (configured_sampling_size == 0 || configured_batch_size == 0 || group_lru_config_.max_sampling_size == 0 ||
        group_lru_config_.max_delete_requests_per_round == 0 || group_lru_config_.min_sampling_ratio == 0 ||
        (group_lru_config_.recover_sampling_ratio_pct != 0 && group_lru_config_.recover_sampling_ratio_pct < 100) ||
        !scope.CheckGroupWaterLevelExceed()) {
        return false;
    }
    if (configured_batch_size > std::numeric_limits<std::size_t>::max() / group_lru_config_.min_sampling_ratio) {
        KVCM_LOG_ERROR("trace_id [%s] group [%s] Group LRU sampling ratio overflow",
                       request_context->trace_id().c_str(),
                       instance_group.c_str());
        return false;
    }
    out_plan.configured_batch_size = configured_batch_size;
    out_plan.normalized_sampling_size =
        std::max(configured_sampling_size, configured_batch_size * group_lru_config_.min_sampling_ratio);

    struct EligibleInstance {
        std::shared_ptr<const InstanceInfo> info;
        std::uint64_t key_count;
    };
    std::map<std::string, EligibleInstance> eligible;
    bool any_recovering = false;
    for (const auto &info : instance_infos) {
        if (!info) {
            continue;
        }
        const auto indexer = meta_indexer_manager_->GetMetaIndexer(info->instance_id());
        if (!indexer) {
            continue;
        }
        const auto key_count = scope.SamplingWeight(*info, *indexer);
        std::uint64_t usage = 0;
        if (!scope.CheckStorageTypeWaterLevelExceed() && !scope.GetGroupBytesWaterLevelExceed()) {
            usage = key_count;
        } else {
            for (std::size_t i = 1; i < static_cast<std::size_t>(DataStorageType::COUNT); ++i) {
                const auto type = static_cast<DataStorageType>(i);
                if (type == DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS || IsEventReportStorageType(type) ||
                    (scope.CheckStorageTypeWaterLevelExceed() && !scope.GetWaterLevelExceedByType(type))) {
                    continue;
                }
                usage = SaturatingAdd(usage, indexer->GetStorageUsageByType(type));
            }
        }
        if (usage > 0) {
            any_recovering =
                any_recovering ||
                (indexer->IsRecovering() && !indexer->PreferSingleTaskReclaimSampling(scope.index_water_level_exceed));
            eligible.emplace(info->instance_id(), EligibleInstance{info, key_count});
        }
    }
    out_plan.eligible_instance_count = eligible.size();
    if (eligible.empty()) {
        return false;
    }
    if (any_recovering && group_lru_config_.recover_sampling_ratio_pct >= 100) {
        const unsigned __int128 scaled_recover =
            (static_cast<unsigned __int128>(configured_batch_size) * group_lru_config_.recover_sampling_ratio_pct +
             99) /
            100;
        if (scaled_recover <= std::numeric_limits<std::size_t>::max()) {
            out_plan.normalized_sampling_size =
                std::min(out_plan.normalized_sampling_size, static_cast<std::size_t>(scaled_recover));
        }
    }
    const auto n = eligible.size();
    if (configured_batch_size > std::numeric_limits<std::size_t>::max() / n ||
        out_plan.normalized_sampling_size > std::numeric_limits<std::size_t>::max() / n) {
        KVCM_LOG_ERROR("trace_id [%s] group [%s] Group LRU budget overflow",
                       request_context->trace_id().c_str(),
                       instance_group.c_str());
        return false;
    }
    const auto multiplier = scope.index_water_level_exceed ? 1 : n;
    out_plan.theoretical_batch_size = configured_batch_size * multiplier;
    const auto sampling_plan =
        std::min(out_plan.normalized_sampling_size * multiplier, group_lru_config_.max_sampling_size);

    auto &queue = group_lru_rotation_by_group_[instance_group].instance_ids;
    std::deque<std::string> next_queue;
    std::unordered_set<std::string> present;
    for (const auto &id : queue) {
        if (eligible.count(id) && present.insert(id).second) {
            next_queue.push_back(id);
        }
    }
    for (const auto &[id, _] : eligible) {
        if (present.insert(id).second) {
            next_queue.push_back(id);
        }
    }
    queue.swap(next_queue);

    const std::size_t covered_count = std::min(n, sampling_plan);
    out_plan.partial = covered_count < n;
    std::vector<std::string> ids;
    std::vector<std::uint64_t> weights;
    ids.reserve(covered_count);
    weights.reserve(covered_count);
    for (std::size_t i = 0; i < covered_count; ++i) {
        ids.push_back(queue[i]);
        weights.push_back(eligible.at(queue[i]).key_count);
    }
    if (std::all_of(weights.begin(), weights.end(), [](auto weight) { return weight == 0; })) {
        std::fill(weights.begin(), weights.end(), 1);
    }
    const auto base_pool = std::max(covered_count, sampling_plan / 2 + sampling_plan % 2);
    std::vector<std::size_t> base, extra;
    if (!AllocateFairBudget(base_pool, std::vector<std::uint64_t>(covered_count, 1), ids, base) ||
        !AllocateFairBudget(sampling_plan - base_pool, weights, ids, extra)) {
        return false;
    }
    out_plan.items.reserve(covered_count);
    for (std::size_t i = 0; i < covered_count; ++i) {
        const auto sample_size = std::min(base[i] + extra[i], kSizeLimit - 1);
        out_plan.items.push_back({eligible.at(ids[i]).info, sample_size});
        out_plan.sampling_size += sample_size;
    }
    return !out_plan.items.empty();
}

std::size_t CacheReclaimer::GroupLruBatchSize(const GroupLruPlan &plan, std::size_t successful_sampling_size) noexcept {
    if (successful_sampling_size == 0 || plan.configured_batch_size == 0 || plan.normalized_sampling_size == 0) {
        return 0;
    }
    const auto scaled = static_cast<unsigned __int128>(successful_sampling_size) * plan.configured_batch_size /
                        plan.normalized_sampling_size;
    return std::min(plan.theoretical_batch_size, std::max(std::size_t{1}, static_cast<std::size_t>(scaled)));
}

CacheReclaimer::GroupLruCandidatePool::GroupLruCandidatePool(std::size_t size)
    : window_size(size == 0 ? CacheReclaimStrategy::kDefaultGroupLruLocationReadBatchSize
                            : std::min<std::size_t>(size, CacheReclaimStrategy::kMaxGroupLruLocationReadBatchSize)) {}

bool CacheReclaimer::FilterGroupLruCandidates(const std::shared_ptr<RequestContext> &request_context,
                                              const WaterLevelExceed &scope,
                                              const GroupLruPlan &plan,
                                              GroupLruCandidatePool &pool,
                                              std::size_t refill) noexcept {
    auto &states = pool.states;
    const auto &candidates = pool.samples;
    auto &selected = pool.selected;
    auto &overflow = pool.overflow;
    auto &rotation = group_lru_rotation_by_group_[plan.items.front().instance_info->instance_group_name()];
    const auto deadline = pool.deadline;
    auto &stats = pool.stats;
    auto target = refill ? refill : stats.target;
    const auto occupied = stats.target - target;
    selected.clear();
    selected.reserve(target);
    while (!overflow.empty() && selected.size() < target) {
        auto entry = std::move(overflow.front());
        overflow.pop_front();
        if (states[entry.candidate.instance_index].collected) {
            selected.push_back(std::move(entry));
        }
    }

    // A failed Instance contributes neither victims nor sampling budget, even
    // when a previous window already contributed some of its keys.
    const auto trim_selection = [&]() {
        const auto uncollected = [&](const auto &entry) { return !states[entry.candidate.instance_index].collected; };
        selected.erase(std::remove_if(selected.begin(), selected.end(), uncollected), selected.end());
        overflow.erase(std::remove_if(overflow.begin(), overflow.end(), uncollected), overflow.end());
        // A failure during refill cannot undo slots already consumed at admission.
        stats.target = GroupLruBatchSize(plan, pool.usable_samples);
        target = stats.target > occupied ? stats.target - occupied : 0;
        if (selected.size() > target) {
            overflow.insert(overflow.begin(),
                            std::make_move_iterator(selected.begin() + target),
                            std::make_move_iterator(selected.end()));
            selected.resize(target);
        }
    };

    std::vector<std::int64_t> keys;
    auto &pos = pool.next;
    auto &eligible = pool.eligible;
    auto &window_locations = pool.window_locations;
    while (pos < candidates.size() && selected.size() < target) {
        if (pos == pool.window_end) {
            pool.window_end = pos + std::min(pool.window_size, candidates.size() - pos);
            const auto span = pool.window_end - pos;
            eligible.assign(span, 0);
            window_locations.clear();
            window_locations.resize(span);
            for (auto i = pos; i < pool.window_end; ++i) {
                auto &state = states[candidates[i].instance_index];
                if (state.collected) {
                    state.positions.push_back(i);
                }
            }
        }
        const auto end = pool.window_end;
        const auto begin = end - eligible.size();

        // Read in batches, but advance pos strictly in global LRU order.
        const auto &waiter = states.front();
        while (pos < end && selected.size() < target) {
            auto index = candidates[pos].instance_index;
            if (states[index].positions.empty()) {
                const auto offset = pos - begin;
                if (eligible[offset]) {
                    selected.push_back({candidates[pos], std::move(window_locations[offset])});
                }
                ++pos;
                continue;
            }

            // Rejected keys can bring the waiter into the required prefix between reads.
            if (!refill && rotation.prioritize_location_waiter && waiter.checked == 0 && !waiter.positions.empty() &&
                waiter.positions.front() - pos < target - selected.size()) {
                index = 0;
            }
            auto &state = states[index];
            keys.clear();
            keys.reserve(state.positions.size());
            for (auto i : state.positions) {
                keys.push_back(candidates[i].block_key);
            }
            std::vector<std::vector<std::string>> location_ids;
            BytesByStorageType bytes{};
            CountsByStorageType counts{};
            std::uint64_t predicted_keys = 0;
            AgeStats ages;
            if (!IsRunning() || IsPaused()) {
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
            const auto &info = plan.items[index].instance_info;
            // Account for work attempted even if the read fails or its results are discarded.
            stats.eligibility_read_keys += keys.size();
            ++stats.eligibility_read_batches;
            CacheLocationMapVector batch_locations;
            const bool ok = FilterLocIDImpl(request_context.get(),
                                            info,
                                            keys,
                                            scope,
                                            location_ids,
                                            bytes,
                                            counts,
                                            predicted_keys,
                                            ages,
                                            true,
                                            true,
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            &batch_locations);
            if (!IsRunning() || IsPaused()) {
                state.failed = true;
                return false;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                state.failed = true;
                rotation.timed_out_instance = info->instance_id();
                if (now >= next_group_lru_timeout_warning_) {
                    next_group_lru_timeout_warning_ = now + std::chrono::seconds(30);
                    KVCM_LOG_WARN("trace_id [%s] group [%s] instance [%s] Group LRU eligibility read exceeded "
                                  "collection deadline, batch keys [%zu]",
                                  request_context->trace_id().c_str(),
                                  info->instance_group_name().c_str(),
                                  info->instance_id().c_str(),
                                  keys.size());
                }
                break;
            }
            if (!ok) {
                state.failed = true;
                state.collected = false;
                pool.usable_samples -= state.sampled;
                trim_selection();
            } else {
                state.checked += keys.size();
                for (std::size_t j = 0; j < keys.size(); ++j) {
                    if (!location_ids[j].empty()) {
                        const auto offset = state.positions[j] - begin;
                        eligible[offset] = 1;
                        window_locations[offset] = std::move(batch_locations[j]);
                        ++state.eligible;
                    }
                }
            }
            state.positions.clear();
        }
        if (pos < end && selected.size() < target) {
            // Deadline: consume any prefetched results without more I/O, then
            // retain only Instances whose entire sample was checked in time.
            for (; pos < end; ++pos) {
                const auto offset = pos - begin;
                if (eligible[offset]) {
                    selected.push_back({candidates[pos], std::move(window_locations[offset])});
                }
            }
            for (auto &state : states) {
                if (state.collected && state.checked < state.sampled) {
                    state.collected = false;
                    pool.usable_samples -= state.sampled;
                }
            }
            trim_selection();
            overflow.clear();
            pos = candidates.size();
            break;
        }
    }
    return true;
}

bool CacheReclaimer::CollectGroupLruCandidates(const std::shared_ptr<RequestContext> &request_context,
                                               const WaterLevelExceed &scope,
                                               GroupLruPlan &plan,
                                               GroupLruCandidatePool &pool) noexcept {
    auto &out_candidates = pool.samples;
    auto &stats = pool.stats;
    if (plan.items.empty()) {
        return false;
    }
    const auto collect_begin = TimestampUtil::GetSteadyTimeUs();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(future_timeout_ms_.load());
    pool.deadline = deadline;
    // As in the existing sampler, zero disables per-Instance task splitting.
    const auto per_task = sampling_size_per_task_.load();
    const auto available_at_start = workers_.size() - std::min(workers_.size(), in_flight_sampling_tasks_.load());
    const auto per_instance_tasks = std::max(std::size_t{1}, available_at_start / plan.items.size());
    struct Task {
        std::size_t instance_index;
        std::future<SamplingResult> future;
        std::shared_ptr<std::atomic<bool>> ready;
    };
    auto notifier = std::make_shared<SamplingNotifier>();
    auto &states = pool.states;
    states.resize(plan.items.size());
    std::deque<std::size_t> ready;
    for (std::size_t i = 0; i < states.size(); ++i) {
        states[i].remaining = plan.items[i].sampling_size;
        ready.push_back(i);
    }
    auto &rotation = group_lru_rotation_by_group_[plan.items.front().instance_info->instance_group_name()];
    auto &queue = rotation.instance_ids;
    const auto priority_index = rotation.prioritize_location_waiter ? std::size_t{0} : states.size();
    std::vector<Task> tasks;
    tasks.reserve(workers_.size());
    while ((!ready.empty() || !tasks.empty()) && IsRunning() && !IsPaused() &&
           std::chrono::steady_clock::now() < deadline) {
        // A completed task releases a slot independently of other Instances.
        // Bound each Instance to its share of initially available workers, so
        // a slow backend cannot consume the workers released by healthy peers.
        while (tasks.size() < workers_.size() && in_flight_sampling_tasks_.load() < workers_.size() && !ready.empty() &&
               IsRunning() && !IsPaused() && std::chrono::steady_clock::now() < deadline) {
            const auto index = ready.front();
            ready.pop_front();
            auto &state = states[index];
            if (state.failed) {
                continue;
            }
            const auto &id = plan.items[index].instance_info->instance_id();
            if (!state.started) {
                state.started = true;
                // First attempts always follow the current queue prefix.
                // Move even a failed attempt behind never-attempted Instances.
                if (!queue.empty() && queue.front() == id) {
                    queue.push_back(std::move(queue.front()));
                    queue.pop_front();
                }
            }
            const auto indexer = meta_indexer_manager_->GetMetaIndexer(id);
            if (!indexer) {
                state.failed = true;
                continue;
            }
            const auto recover_per_task = group_lru_config_.recover_sampling_size_per_task;
            const auto effective_per_task = (indexer->IsRecovering() && per_task > 0 && recover_per_task > 0)
                                                ? std::min(per_task, recover_per_task)
                                                : per_task;
            const bool index_only = scope.index_water_level_exceed;
            const auto count = indexer->PreferSingleTaskReclaimSampling(index_only) || effective_per_task == 0
                                   ? state.remaining
                                   : std::min(effective_per_task, state.remaining);
            state.remaining -= count;
            ++state.outstanding;
            if (state.remaining > 0 && state.outstanding < per_instance_tasks) {
                ready.push_back(index);
            }
            // A request-local collector must not be shared by parallel workers.
            auto task_context = std::make_shared<RequestContext>(request_context->trace_id());
            auto cancelled = state.cancelled;
            auto ready_flag = std::make_shared<std::atomic<bool>>(false);
            tasks.push_back({index,
                             SubmitSamplingTask(
                                 [this, indexer, task_context, cancelled, count, deadline, index_only]() {
                                     SamplingResult result;
                                     const auto active = [&]() {
                                         return !cancelled->load(std::memory_order_relaxed) && IsRunning() &&
                                                !IsPaused() && std::chrono::steady_clock::now() < deadline;
                                     };
                                     if (!active()) {
                                         return result;
                                     }
                                     result.ec = indexer->SampleReclaimCandidates(
                                         task_context.get(), count, result.candidates, true, index_only);
                                     if (result.ec != ErrorCode::EC_OK) {
                                         return result;
                                     }
                                     if (result.candidates.size() > count || !active()) {
                                         return SamplingResult{};
                                     }
                                     return result;
                                 },
                                 ready_flag,
                                 notifier),
                             std::move(ready_flag)});
        }
        const auto seq_before_poll = notifier->completed_seq.load(std::memory_order_acquire);
        bool received = false;
        for (auto &task : tasks) {
            if (!task.future.valid() || !task.ready->load(std::memory_order_acquire)) {
                continue;
            }
            auto sampled = task.future.get();
            received = true;
            auto &state = states[task.instance_index];
            const bool was_at_limit = state.outstanding == per_instance_tasks;
            --state.outstanding;
            if (sampled.ec != ErrorCode::EC_OK) {
                state.failed = true;
                state.cancelled->store(true, std::memory_order_relaxed);
            }
            if (state.failed) {
                state.times.clear();
                continue;
            }
            METRICS_(cache_reclaimer, group_lru_sampled_key_count) += sampled.candidates.size();
            for (const auto &candidate : sampled.candidates) {
                std::int64_t time = candidate.last_access_time_us;
                if (time <= 0) {
                    time = 0;
                    METRICS_(cache_reclaimer, group_lru_invalid_time_count) += 1;
                }
                auto [it, inserted] = state.times.emplace(candidate.key, time);
                if (!inserted) {
                    it->second = std::max(it->second, time);
                }
            }
            if (state.remaining > 0) {
                // Below the limit this Instance is already in ready. Only
                // crossing the limit queues it again, avoiding duplicates.
                if (was_at_limit) {
                    ready.push_back(task.instance_index);
                }
            }
        }
        tasks.erase(std::remove_if(tasks.begin(), tasks.end(), [](const auto &task) { return !task.future.valid(); }),
                    tasks.end());
        if (tasks.empty() && (ready.empty() || in_flight_sampling_tasks_.load() >= workers_.size())) {
            // No task owned by this collector can release capacity: the pool
            // is saturated by earlier rounds, or there is no remaining work.
            break;
        }
        if (!received && !tasks.empty()) {
            // Wake immediately when any sampling task finishes instead of
            // blocking on tasks.front().future.wait_for(1ms).
            const auto now = std::chrono::steady_clock::now();
            if (now < deadline) {
                const auto wait_until = std::min(deadline, now + std::chrono::milliseconds(1));
                std::unique_lock<std::mutex> lock(notifier->mux);
                notifier->cv.wait_until(lock, wait_until, [&]() {
                    return notifier->completed_seq.load(std::memory_order_acquire) != seq_before_poll || !IsRunning() ||
                           IsPaused();
                });
            }
        }
    }
    // Only complete samples participate. A timed-out reader yields once, and
    // only if there is another nonempty sample to make progress with.
    std::size_t started = 0, sampled = 0;
    auto skip = states.size();
    for (std::size_t i = 0; i < states.size(); ++i) {
        auto &state = states[i];
        state.cancelled->store(true, std::memory_order_relaxed);
        started += state.started;
        state.collected = state.started && !state.failed && state.remaining == 0 && state.outstanding == 0;
        if (state.collected) {
            state.sampled = state.times.size();
            sampled += state.sampled;
            if (state.sampled > 0 && rotation.timed_out_instance == plan.items[i].instance_info->instance_id()) {
                skip = i;
            }
        }
    }
    if (started > 0) {
        rotation.timed_out_instance.reset();
    }
    if (skip < states.size() && sampled > states[skip].sampled) {
        states[skip].collected = false;
        sampled -= states[skip].sampled;
    } else {
        // The sole usable sample keeps its normal turn even if time runs out before its first read.
        skip = states.size();
    }

    std::int64_t sort_us = 0;
    bool active = IsRunning() && !IsPaused() && std::chrono::steady_clock::now() < deadline;
    if (active && sampled > 0) {
        out_candidates.reserve(sampled);
        for (std::size_t i = 0; i < states.size(); ++i) {
            auto &state = states[i];
            if (state.collected) {
                for (const auto &[key, time] : state.times) {
                    out_candidates.push_back({i, key, time});
                }
            }
            state.times.clear();
        }

        const auto sort_begin = TimestampUtil::GetSteadyTimeUs();
        std::sort(out_candidates.begin(), out_candidates.end(), [&](const auto &a, const auto &b) {
            return std::tie(a.lru_time_us, plan.items[a.instance_index].instance_info->instance_id(), a.block_key) <
                   std::tie(b.lru_time_us, plan.items[b.instance_index].instance_info->instance_id(), b.block_key);
        });
        sort_us = TimestampUtil::GetSteadyTimeUs() - sort_begin;
        METRICS_(cache_reclaimer, group_lru_sort_duration_us) = sort_us;
        stats.unique_sampled_keys = out_candidates.size();
        pool.usable_samples = stats.unique_sampled_keys;
        stats.target = GroupLruBatchSize(plan, pool.usable_samples);
        active = FilterGroupLruCandidates(request_context, scope, plan, pool);
    }

    std::size_t collected = 0, failed = 0, eligible = 0;
    for (std::size_t i = 0; i < states.size(); ++i) {
        auto &state = states[i];
        if (!active && state.checked < state.sampled) {
            state.collected = false;
        }
        failed += state.failed;
        if (state.collected) {
            ++collected;
            eligible += state.eligible;
            stats.successful_sampling_size += plan.items[i].sampling_size;
        }
    }
    plan.partial = collected < plan.eligible_instance_count;
    if (started > 0) {
        std::unordered_set<std::string> yielded;
        for (std::size_t i = 0; i < states.size(); ++i) {
            const auto &state = states[i];
            // Early completion also consumes the turn of warmer samples.
            if (state.collected || state.checked > 0 || state.failed || i == skip ||
                (i == priority_index && state.started)) {
                // A protected waiter whose sampling timed out must also yield,
                // otherwise it could block every later Location attempt.
                yielded.insert(plan.items[i].instance_info->instance_id());
            }
        }
        std::deque<std::string> waiting_ids, yielded_ids;
        for (auto &id : queue) {
            (yielded.count(id) ? yielded_ids : waiting_ids).push_back(std::move(id));
        }
        waiting_ids.insert(waiting_ids.end(),
                           std::make_move_iterator(yielded_ids.begin()),
                           std::make_move_iterator(yielded_ids.end()));
        queue.swap(waiting_ids);
        rotation.prioritize_location_waiter = plan.partial;
    }
    METRICS_(cache_reclaimer, group_lru_collect_duration_us) =
        TimestampUtil::GetSteadyTimeUs() - collect_begin - sort_us;
    METRICS_(cache_reclaimer, group_lru_started_instance_count) += started;
    METRICS_(cache_reclaimer, group_lru_collected_instance_count) += collected;
    METRICS_(cache_reclaimer, group_lru_failed_instance_count) += failed;
    METRICS_(cache_reclaimer, group_lru_skipped_instance_count) += plan.eligible_instance_count - started;
    if (std::chrono::steady_clock::now() >= deadline && collected < plan.items.size()) {
        METRICS_(cache_reclaimer, group_lru_deadline_count) += 1;
    }
    if (!active || collected == 0 || !IsRunning() || IsPaused()) {
        return false;
    }
    METRICS_(cache_reclaimer, group_lru_candidate_count) += eligible;
    return true;
}

CacheReclaimer::ReclaimResult
CacheReclaimer::TryReclaimOnGroupLru(const std::shared_ptr<RequestContext> &request_context,
                                     const std::shared_ptr<const InstanceGroup> &instance_group,
                                     const InstanceGroupQuota &quota,
                                     const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos,
                                     const std::shared_ptr<GroupCacheBudget> &index_budget) noexcept {
    ReclaimResult result;
    // Prefetched locations belong to the epoch that started this round.
    const auto selection_epoch = primary_epoch_guard_.Capture();
    if (!IsRunning() || IsPaused() || selection_epoch == 0) {
        return result;
    }
    const auto &reclaim_strategy = instance_group->cache_config()->reclaim_strategy();
    const auto policy = reclaim_strategy->reclaim_policy();
    if (policy != ReclaimPolicy::POLICY_UNSPECIFIED && policy != ReclaimPolicy::POLICY_LRU) {
        KVCM_LOG_WARN("group [%s] Group LRU requires an LRU reclaim policy", instance_group->name().c_str());
        return result;
    }
    const auto delay = reclaim_strategy->delay_before_delete_ms();
    const auto read_water_level = [&]() {
        return GetWaterLevelExceed(
            request_context.get(), instance_group->name(), quota, reclaim_strategy, instance_infos, index_budget);
    };
    const auto initial = read_water_level();
    if (!IsTriggerReclaiming(initial)) {
        return result;
    }
    result.water_level_exceeded = true;
    const auto process_full = [&]() {
        return !sched_plan_executor_->Deletes().RemainingRequests(DeleteSource::Reclaimer,
                                                                  instance_group->adaptive_reclaim_enabled());
    };
    if (process_full()) {
        METRICS_(cache_reclaimer, group_lru_backpressure_stop_count) += 1;
        return result;
    }
    const auto batch_size = batching_size_.load();
    const auto round_size = initial->index_water_level_exceed && batch_size ? kIndexRoundKeys : batch_size;
    GroupLruPlan plan;
    if (!BuildGroupLruPlan(request_context.get(),
                           instance_group->name(),
                           *initial,
                           instance_infos,
                           sampling_size_.load(),
                           round_size,
                           plan)) {
        METRICS_(cache_reclaimer, group_lru_plan_failure_count) += 1;
        result.empty_index_sample =
            initial->index_water_level_exceed && !plan.eligible_instance_count && batch_size && sampling_size_.load();
        return result;
    }
    METRICS_(cache_reclaimer, group_lru_plan_count) += 1;
    METRICS_(cache_reclaimer, group_lru_eligible_instance_count) += plan.eligible_instance_count;
    GroupLruCandidatePool pool(reclaim_strategy->group_lru_location_read_batch_size());
    auto &candidates = pool.selected;
    const auto &stats = pool.stats;
    const bool collected = CollectGroupLruCandidates(request_context, *initial, plan, pool);
    const auto record_read_metrics = [&]() {
        METRICS_(cache_reclaimer, group_lru_unique_sampled_key_count) += stats.unique_sampled_keys;
        METRICS_(cache_reclaimer, group_lru_eligibility_read_key_count) += stats.eligibility_read_keys;
        METRICS_(cache_reclaimer, group_lru_eligibility_read_batch_count) += stats.eligibility_read_batches;
    };
    if (plan.partial) {
        METRICS_(cache_reclaimer, group_lru_partial_plan_count) += 1;
    }
    if (!collected) {
        record_read_metrics();
        return result;
    }
    result.empty_index_sample = initial->index_water_level_exceed && candidates.empty();
    const auto top_count = candidates.size();
    METRICS_(cache_reclaimer, group_lru_selected_block_count) += top_count;

    const auto scope_active = [&]() {
        const auto current = read_water_level();
        if (!current) {
            return false;
        }
        if (!IsTriggerReclaiming(current)) {
            METRICS_(cache_reclaimer, group_lru_watermark_stop_count) += 1;
            return false;
        }
        if (!SameReclaimScope(*initial, *current)) {
            METRICS_(cache_reclaimer, group_lru_scope_change_stop_count) += 1;
            return false;
        }
        return true;
    };
    const auto request_limit =
        std::min(batch_size, initial->index_water_level_exceed ? kIndexRequestKeys : kSizeLimit - 1);
    const auto submit_begin = TimestampUtil::GetSteadyTimeUs();
    std::size_t attempted_requests = 0;
    std::size_t refill = 0;
    for (std::size_t position = 0; position < candidates.size() || refill > 0;) {
        if (!IsRunning() || IsPaused() || !scope_active()) {
            break;
        }
        if (process_full()) {
            METRICS_(cache_reclaimer, group_lru_backpressure_stop_count) += 1;
            break;
        }
        if (attempted_requests >= group_lru_config_.max_delete_requests_per_round) {
            METRICS_(cache_reclaimer, group_lru_request_limit_count) += 1;
            break;
        }
        if (position == candidates.size()) {
            // Only whole keys deferred by Tair Mempool free a slot. Continue with the
            // same ordered sample, including results already read in the last window.
            if (!FilterGroupLruCandidates(request_context, *initial, plan, pool, refill) || candidates.empty()) {
                break;
            }
            position = 0;
            refill = 0;
            continue;
        }
        const auto index = candidates[position].candidate.instance_index;
        const auto &info = plan.items[index].instance_info;
        CacheLocationDelRequest request;
        request.instance_id = info->instance_id();
        request.delay = std::chrono::milliseconds(delay);
        const auto request_begin = position;
        CacheLocationMapVector prefetched_locations;
        prefetched_locations.reserve(std::min(request_limit, candidates.size() - position));
        while (position < candidates.size() && candidates[position].candidate.instance_index == index &&
               request.block_keys.size() < request_limit) {
            auto &entry = candidates[position++];
            request.block_keys.push_back(entry.candidate.block_key);
            prefetched_locations.push_back(std::move(entry.locations));
        }
        BytesByStorageType bytes{};
        CountsByStorageType counts{};
        std::uint64_t predicted_keys = 0;
        AgeStats ages;
        std::size_t quota_deferred_keys = 0;
        if (!FilterLocIDImpl(request_context.get(),
                             info,
                             request.block_keys,
                             *initial,
                             request.location_ids,
                             bytes,
                             counts,
                             predicted_keys,
                             ages,
                             false,
                             true,
                             &request,
                             nullptr,
                             &quota_deferred_keys,
                             nullptr,
                             &prefetched_locations)) {
            continue;
        }
        refill += quota_deferred_keys;
        const auto nonempty_blocks = std::count_if(request.location_ids.begin(),
                                                   request.location_ids.end(),
                                                   [](const auto &locations) { return !locations.empty(); });
        if (nonempty_blocks == 0) {
            continue;
        }
        if (!IsRunning() || IsPaused() || !scope_active()) {
            break;
        }
        ++attempted_requests;
        METRICS_(cache_reclaimer, group_lru_delete_request_count) += 1;
        if (SubmitDelReq(request_context, info, request, bytes, counts, predicted_keys, selection_epoch)) {
            // These gauges describe the last accepted request, not the whole
            // candidate pool. Blocks removed by the final Location filter do
            // not contribute; creation ages already cover its selected Locations.
            AgeStats lru_ages;
            const auto now_us = TimestampUtil::GetCurrentTimeUs();
            __int128 age_sum = 0;
            std::size_t age_count = 0;
            for (std::size_t i = 0; i < request.block_keys.size(); ++i) {
                const auto time_us = candidates[request_begin + i].candidate.lru_time_us;
                if (request.location_ids[i].empty() || time_us <= 0) {
                    continue;
                }
                const auto age_us = now_us - time_us;
                lru_ages.min_us = std::min(lru_ages.min_us, age_us);
                lru_ages.max_us = std::max(lru_ages.max_us, age_us);
                age_sum += age_us;
                ++age_count;
            }
            if (age_count == 0) {
                lru_ages.Clear();
            } else {
                lru_ages.avg_us = static_cast<std::int64_t>(age_sum / age_count);
            }
            METRICS_(cache_reclaimer, reclaim_batch_lru_age_min_us) = static_cast<double>(lru_ages.min_us);
            METRICS_(cache_reclaimer, reclaim_batch_lru_age_max_us) = static_cast<double>(lru_ages.max_us);
            METRICS_(cache_reclaimer, reclaim_batch_lru_age_avg_us) = static_cast<double>(lru_ages.avg_us);
            METRICS_(cache_reclaimer, reclaim_batch_create_age_min_us) = static_cast<double>(ages.min_us);
            METRICS_(cache_reclaimer, reclaim_batch_create_age_max_us) = static_cast<double>(ages.max_us);
            METRICS_(cache_reclaimer, reclaim_batch_create_age_avg_us) = static_cast<double>(ages.avg_us);
            result.made_progress = true;
            METRICS_(cache_reclaimer, reclaim_job_count) += 1;
            METRICS_(cache_reclaimer, group_lru_submitted_block_count) += nonempty_blocks;
            if (!scope_active()) {
                break;
            }
        }
    }
    METRICS_(cache_reclaimer, group_lru_submit_duration_us) = TimestampUtil::GetSteadyTimeUs() - submit_begin;
    record_read_metrics();
    KVCM_LOG_DEBUG("trace_id [%s] group [%s] Group LRU: eligible [%zu] covered [%zu] partial [%d] "
                   "sample budget [%zu] successful [%zu] top blocks [%zu] request attempts [%zu] "
                   "unique samples [%zu] target [%zu] eligibility read keys [%zu] batches [%zu] window [%zu]",
                   request_context->trace_id().c_str(),
                   instance_group->name().c_str(),
                   plan.eligible_instance_count,
                   plan.items.size(),
                   plan.partial,
                   plan.sampling_size,
                   stats.successful_sampling_size,
                   top_count,
                   attempted_requests,
                   stats.unique_sampled_keys,
                   stats.target,
                   stats.eligibility_read_keys,
                   stats.eligibility_read_batches,
                   pool.window_size);
    return result;
}

} // namespace kv_cache_manager
