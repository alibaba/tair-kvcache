#include "src/master/manager/corrupt_part_reclaimer.h"

#include <algorithm>
#include <charconv>
#include <exception>
#include <string_view>
#include <utility>
#include <vector>

#include "src/master/common/jsonizable.h"
#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/config/registry_manager.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/manager/meta_searcher_manager.h"
#include "src/master/metrics/metrics_lifecycle.h"

namespace kv_cache_manager {
namespace {
constexpr std::string_view kInstancePrefix = "kvs-";
constexpr size_t kDigestHexSize = 64;
constexpr size_t kMaxPending = 4096;

bool IsDigest(std::string_view digest) {
    return digest.size() == kDigestHexSize && digest.find_first_not_of("0123456789abcdef") == digest.npos;
}
} // namespace

CorruptPartReclaimer::CorruptPartReclaimer(std::shared_ptr<RegistryManager> registry,
                                           std::shared_ptr<MetaSearcherManager> searchers,
                                           std::shared_ptr<MetricsLifecycle> lifecycle)
    : registry_(std::move(registry)), searchers_(std::move(searchers)), lifecycle_(std::move(lifecycle)) {}

CorruptPartReclaimer::~CorruptPartReclaimer() { Stop(); }

// The exact stored URI includes the provider, address, incarnation and generation.
// Length-safe encoding keeps independent releases distinct across address reuse.
std::string CorruptPartReclaimer::Task::Encode() const {
    return Jsonizable::ToJsonString(std::vector<std::string>{instance, std::to_string(key), location, spec, digest, uri});
}

bool CorruptPartReclaimer::Task::Decode(const std::string &id) {
    std::vector<std::string> fields;
    if (!Jsonizable::FromJsonString(id, fields) || fields.size() != 6) {
        return false;
    }
    const auto &number = fields[1];
    auto result = std::from_chars(number.data(), number.data() + number.size(), key);
    if (result.ec != std::errc{} || result.ptr != number.data() + number.size()) {
        return false;
    }
    instance = std::move(fields[0]);
    location = std::move(fields[2]);
    spec = std::move(fields[3]);
    digest = std::move(fields[4]);
    uri = std::move(fields[5]);
    return Valid();
}

bool CorruptPartReclaimer::Task::Valid() const {
    if (instance.rfind(kInstancePrefix, 0) != 0 || !IsDigest(std::string_view(instance).substr(kInstancePrefix.size())) ||
        !IsDigest(digest) || location.empty() || spec.empty()) {
        return false;
    }
    uint64_t index = 0;
    const auto result = std::from_chars(digest.data(), digest.data() + 16, index, 16);
    const DataStorageUri target(uri);
    uint64_t generation = 0;
    target.GetParamAs("alloc_generation", generation);
    return result.ec == std::errc{} && index == static_cast<uint64_t>(key) && target.Valid() &&
           target.GetProtocol() == kTairMempoolUriScheme && target.GetParam("crc_format") == kRankTailFormat &&
           !target.GetParam("alloc_instance").empty() && generation != 0;
}

ErrorCode CorruptPartReclaimer::Recover() {
    std::unique_lock admissions(admissions_);
    std::lock_guard lock(mutex_);
    std::map<std::string, std::string> entries;
    const auto ec = registry_->LoadCorruptPartTasks(entries);
    if (ec != EC_OK) {
        return ec;
    }
    stopped_ = false;
    for (const auto &[id, phase] : entries) {
        Work work{};
        if (!work.task.Decode(id) || (phase != "pending" && phase != "detached" && phase != "retired")) {
            KVCM_LOG_ERROR("Ignoring invalid corrupt part retirement record");
            continue;
        }
        if (phase == "detached") {
            work.phase = Phase::Detached;
        } else if (phase == "retired") {
            work.phase = Phase::Retired;
        }
        tasks_.try_emplace(id, std::move(work));
    }
    WakeLocked();
    return EC_OK;
}

void CorruptPartReclaimer::Stop() {
    std::unique_lock admissions(admissions_);
    {
        std::lock_guard lock(mutex_);
        stopped_ = true;
        wake_.notify_all();
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    std::lock_guard lock(mutex_);
    tasks_.clear();
}

void CorruptPartReclaimer::WakeLocked() {
    if (!tasks_.empty() && !worker_.joinable()) {
        worker_ = std::thread(&CorruptPartReclaimer::Run, this);
    }
    wake_.notify_one();
}

ErrorCode CorruptPartReclaimer::Submit(RequestContext *context, const std::shared_ptr<MetaSearcher> &searcher,
                                        const std::string &instance, int64_t key, const std::string &location,
                                        const std::string &spec, const std::string &digest, const std::string &uri) {
    Work work{{instance, key, location, spec, digest, uri}};
    if (!work.task.Valid()) {
        return EC_BADARGS;
    }
    const auto id = work.task.Encode();
    std::shared_lock admission(admissions_);
    std::unique_lock lock(mutex_);
    if (stopped_) {
        return EC_ERROR;
    }
    if (const auto it = tasks_.find(id); it != tasks_.end()) {
        // A concurrent admission might still fail its first registry write.
        return it->second.next == Clock::time_point::max() ? EC_ERROR : EC_OK;
    }
    if (tasks_.size() >= kMaxPending) {
        KVCM_LOG_WARN("Corrupt part retirement queue full");
        return EC_ERROR;
    }

    // Reserve a slot, but do not let the worker dispatch it until the
    // synchronous metadata mutation completes. Unrelated reports can proceed.
    auto it = tasks_.emplace(id, work).first;
    it->second.next = Clock::time_point::max();
    lock.unlock();
    bool recorded = false;
    ErrorCode ec = EC_ERROR;
    try {
        recorded = registry_->SaveCorruptPartTask(id, "pending") == EC_OK;
        if (recorded) {
            ec = Detach(context, searcher, id, work);
        }
    } catch (const std::exception &) {
        KVCM_LOG_WARN("Exception admitting corrupt part retirement");
    }
    lock.lock();
    if (!recorded) {
        tasks_.erase(it);
        return EC_ERROR;
    }
    it->second = std::move(work);
    WakeLocked();
    return ec;
}

ErrorCode CorruptPartReclaimer::Detach(RequestContext *context, const std::shared_ptr<MetaSearcher> &searcher,
                                        const std::string &id, Work &work) {
    const auto &task = work.task;
    MetaSearcher::DeleteLocationSpecsTask remove{task.location, {task.spec}};
    remove.quarantine_uri = task.uri;
    remove.quarantine_checksum = task.digest;
    std::vector<std::vector<ErrorCode>> results;
    auto ec = searcher->BatchDeleteLocationSpecs(context, {task.key}, {{remove}}, results);
    if (ec != EC_OK || results.size() != 1 || results.front().size() != 1 || results.front().front() != EC_OK) {
        return ec == EC_OK ? EC_ERROR : ec;
    }

    // EC_OK also covers conditional no-ops. The marker is written under the
    // same metadata lock as the removal, and survives a crash between that
    // update and promotion of this pending intent to detached.
    ec = searcher->CheckQuarantinedSpec(context, task.key, remove, false);
    if (ec == EC_NOENT) {
        work.phase = Phase::Done;
        return EC_OK;
    }
    if (ec != EC_OK) {
        return ec;
    }
    if (registry_->SaveCorruptPartTask(id, "detached") != EC_OK) {
        return EC_ERROR;
    }
    work.phase = Phase::Detached;
    return EC_OK;
}

ErrorCode CorruptPartReclaimer::Process(const std::string &id, Work &work) {
    const auto &task = work.task;
    auto context = std::make_shared<RequestContext>("corrupt_part_reclaim");
    if (work.phase == Phase::Pending) {
        const auto searcher = searchers_->GetMetaSearcher(task.instance);
        if (!searcher || Detach(context.get(), searcher, id, work) != EC_OK) {
            return EC_ERROR;
        }
    }
    if (work.phase == Phase::Detached) {
        // Storage replacement can close a backend even while a shared_ptr exists.
        std::shared_lock removal(lifecycle_->removal_mut_);
        const DataStorageUri uri(task.uri);
        const auto storage = registry_->data_storage_manager();
        auto backend = storage ? storage->GetDataStorageBackend(uri.GetHostName()) : nullptr;
        if (!backend || backend->GetType() != DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL) {
            return EC_ERROR;
        }
        const auto expected = task.instance.substr(kInstancePrefix.size()) + task.digest;
        const auto ec = backend->RetireCorruptPart(uri, expected, context->trace_id());
        if (ec == EC_MISMATCH) {
            // No evidence, mismatched owner or an older backend. Leave the
            // quarantine marker in place and never issue a normal Delete.
            KVCM_LOG_WARN("Corrupt part retirement unconfirmed, retaining quarantine");
        } else if (ec != EC_OK) {
            return ec;
        }
        work.phase = ec == EC_OK ? Phase::Retired : Phase::Done;
    }
    if (work.phase == Phase::Retired) {
        if (registry_->SaveCorruptPartTask(id, "retired") != EC_OK) {
            return EC_ERROR;
        }
        const auto searcher = searchers_->GetMetaSearcher(task.instance);
        if (searcher) {
            MetaSearcher::DeleteLocationSpecsTask remove{task.location, {task.spec}};
            remove.quarantine_uri = task.uri;
            remove.quarantine_checksum = task.digest;
            const auto ec = searcher->CheckQuarantinedSpec(context.get(), task.key, remove, true);
            if (ec != EC_OK && ec != EC_NOENT) {
                return ec;
            }
        } else if (registry_->GetInstanceInfo(context.get(), task.instance)) {
            return EC_ERROR;
        }
        work.phase = Phase::Done;
    }
    return registry_->RemoveCorruptPartTask(id);
}

void CorruptPartReclaimer::Run() {
    std::unique_lock lock(mutex_);
    while (!stopped_) {
        if (tasks_.empty()) {
            wake_.wait(lock);
            continue;
        }
        auto it = std::min_element(tasks_.begin(), tasks_.end(), [](const auto &a, const auto &b) {
            return a.second.next < b.second.next;
        });
        const auto next = it->second.next;
        if (next == Clock::time_point::max()) {
            wake_.wait(lock);
            continue;
        }
        if (Clock::now() < next) {
            wake_.wait_until(lock, next);
            continue;
        }

        // No registry or provider IO under the queue lock. Keep the id in
        // the map during dispatch to coalesce duplicate reports.
        auto work = it->second;
        const auto &id = it->first;
        lock.unlock();
        ErrorCode ec = EC_ERROR;
        try {
            ec = Process(id, work);
        } catch (const std::exception &) {
            KVCM_LOG_WARN("Exception processing corrupt part retirement");
        }
        lock.lock();
        if (ec == EC_OK) {
            tasks_.erase(it);
        } else {
            const auto delay = std::min(30000u, 100u << std::min(work.retries, 9u));
            ++work.retries;
            if ((work.retries & (work.retries - 1)) == 0) {
                KVCM_LOG_WARN("Corrupt part retirement failed, attempt[%u], ec[%d]", work.retries, ec);
            }
            work.next = Clock::now() + std::chrono::milliseconds(delay);
            it->second = std::move(work);
        }
    }
}

} // namespace kv_cache_manager
