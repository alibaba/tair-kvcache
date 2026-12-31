#include "src/master/meta/metadata_encoding_pipeline.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include "src/master/meta/common.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {

void AddBytes(size_t &bytes, size_t value) {
    bytes = value > std::numeric_limits<size_t>::max() - bytes ? std::numeric_limits<size_t>::max() : bytes + value;
}

size_t FieldsBytes(const FieldMap &fields) {
    size_t bytes = 0;
    for (const auto &[name, value] : fields) {
        AddBytes(bytes, sizeof(FieldMap::value_type) + 4 * sizeof(void *));
        AddBytes(bytes, name.capacity());
        AddBytes(bytes, value.capacity());
    }
    return bytes;
}

} // namespace

struct MetadataEncodingPipeline::Impl {
    static constexpr uint32_t kMaxWorkers = 8;
    using GapLanes = std::bitset<2048>;
    struct Entry {
        KeyType key = 0;
        size_t index = 0;
        bool must_persist = false;
        CacheLocationMap locations;
        PropertyMap properties;
        LocationIdVector erase_ids;
    };
    struct Job {
        MetadataMutationKind kind = MetadataMutationKind::kPut;
        std::vector<Entry> entries;
        std::unique_ptr<GapLanes> gap;
        std::shared_ptr<MetadataMutationObserver> observer;
        bool replicate = true;
        size_t bytes = sizeof(Job) + 128;
        uint64_t ticket = 0;
    };
    struct Worker {
        std::deque<std::unique_ptr<Job>> queue;
        std::condition_variable ready;
        uint64_t accepted = 0;
        uint64_t completed = 0;
        size_t records = 0;
    };
    struct Admission {
        size_t records = 0;
        size_t bytes = 0;
    };
    using Admissions = std::array<Admission, kMaxWorkers>;
    struct Reservation {
        Impl &owner;
        Admissions &remaining;
        bool replicate;
        bool active = false;

        void FinishLocked() {
            active = false;
            for (size_t i = 0; i < owner.workers.size(); ++i) {
                const auto &admission = remaining[i];
                if (!admission.records) {
                    continue;
                }
                owner.queued_records -= admission.records;
                owner.queued_bytes -= admission.bytes;
                owner.workers[i].records -= admission.records;
                owner.dropped_records += admission.records;
                if (replicate) {
                    owner.CaptureFailedLocked();
                }
            }
            if (--owner.pending_submissions == 0 && owner.closing) {
                owner.WakeAllWorkers();
            }
        }

        ~Reservation() {
            if (active) {
                std::lock_guard lock(owner.mutex);
                FinishLocked();
            }
        }
    };

    Impl(std::string id, MetaRocksBackend *backend, Options limits)
        : instance_id(std::move(id))
        , rocks(backend)
        , options(limits)
        , workers(std::min({limits.worker_count, limits.lane_count, kMaxWorkers})) {}

    size_t WorkerIndex(KeyType key) const {
        return workers.size() == 1 ? 0 : (HashKey(key) % options.lane_count) % workers.size();
    }

    void WakeAllWorkers() {
        for (auto &worker : workers) {
            worker.ready.notify_one();
        }
    }

    ErrorCode CheckSubmissionLocked(const std::shared_ptr<MetadataMutationObserver> &source) {
        if (!started || closing) {
            return EC_ERROR;
        }
        if (source) {
            if (observer && observer != source) {
                return EC_MISMATCH;
            }
            if (!observer) {
                observer = source;
            }
        }
        return EC_OK;
    }

    static size_t
    EntryBytes(const CacheLocationMap *locations, const PropertyMap *properties, const LocationIdVector *ids) {
        size_t bytes = sizeof(Entry) + 128;
        if (locations) {
            AddBytes(bytes, locations->bucket_count() * sizeof(void *));
            for (const auto &[id, location] : *locations) {
                AddBytes(bytes, sizeof(CacheLocationMap::value_type) + 2 * sizeof(void *));
                AddBytes(bytes, id.capacity());
                if (location) {
                    AddBytes(bytes, location->EstimateMemUsage());
                }
            }
        }
        if (properties) {
            AddBytes(bytes, FieldsBytes(*properties));
        }
        if (ids) {
            AddBytes(bytes, ids->capacity() * sizeof(std::string));
            for (const auto &id : *ids) {
                AddBytes(bytes, id.capacity());
            }
        }
        return bytes;
    }

    // Coalesce a burst of rejections at the queue tail. The marker has a
    // ticket so Drain and handoff cannot overtake it. A full queue can exceed
    // the byte limit by at most one marker per worker (eight workers maximum).
    void MarkGapLocked(uint32_t lane) {
        auto &worker = workers[lane % workers.size()];
        if (worker.queue.empty() || !worker.queue.back()->gap) {
            if (worker.accepted == std::numeric_limits<uint64_t>::max()) {
                CaptureFailedLocked();
                return;
            }
            auto marker = std::make_unique<Job>();
            marker->observer = observer;
            marker->gap = std::make_unique<GapLanes>();
            marker->bytes += sizeof(GapLanes);
            marker->ticket = worker.accepted + 1;
            worker.queue.push_back(std::move(marker));
            ++worker.accepted;
            queued_bytes += worker.queue.back()->bytes;
            worker.ready.notify_one();
        }
        worker.queue.back()->gap->set(lane);
    }

    void CaptureFailedLocked() {
        if (!capture_failed && observer) {
            if (rocks) {
                rocks->InvalidateCheckpoint();
            }
            capture_failed = true;
            failure_pending = true;
            WakeAllWorkers();
        }
    }

    void Fail(ErrorCode error, bool notify_capture = true) noexcept {
        std::lock_guard lock(mutex);
        if (failure == EC_OK) {
            failure = error;
        }
        ++pipeline_errors;
        if (notify_capture) {
            CaptureFailedLocked();
        }
        progress.notify_all();
    }

    void EncodeAndSubmit(Job &job) {
        PreparedMetadataMutations prepared;
        prepared.reserve(job.entries.size());
        size_t encoded_bytes = 0;
        for (auto &entry : job.entries) {
            MetadataMutation mutation(job.kind, entry.key);
            if (job.kind == MetadataMutationKind::kPut || job.kind == MetadataMutationKind::kUpsert) {
                mutation.fields = codec.SerializeToFieldMap(entry.locations, std::move(entry.properties));
            } else if (job.kind == MetadataMutationKind::kDeleteLocations) {
                mutation.erase_fields.reserve(entry.erase_ids.size());
                for (const auto &id : entry.erase_ids) {
                    mutation.erase_fields.push_back(PROPERTY_LOCATION_PREFIX + id);
                }
            }
            AddBytes(encoded_bytes, sizeof(MetadataReplicationRecord) + FieldsBytes(mutation.Fields()) + 128);
            AddBytes(encoded_bytes, mutation.EraseFields().capacity() * sizeof(std::string));
            for (const auto &field : mutation.EraseFields()) {
                AddBytes(encoded_bytes, field.capacity());
            }
            if (encoded_bytes > options.max_bytes) {
                throw std::length_error("encoded metadata batch exceeds its memory limit");
            }
            prepared.push_back(std::make_shared<MetadataReplicationRecord>(std::move(mutation)));
        }
        if (!rocks) {
            if (job.replicate) {
                job.observer->OnPreparedMutations(instance_id, std::move(prepared));
            }
            return;
        }
        if (job.replicate) {
            job.observer->OnPreparedMutations(instance_id, prepared);
        }
        size_t begin = 0;
        while (begin < job.entries.size()) {
            const bool must_persist = job.entries[begin].must_persist;
            size_t end = begin + 1;
            while (end < job.entries.size() && job.entries[end].must_persist == must_persist) {
                ++end;
            }
            KeyVector keys;
            keys.reserve(end - begin);
            for (size_t i = begin; i < end; ++i) {
                keys.push_back(job.entries[i].key);
            }
            PreparedMetadataMutations subset;
            if (keys.size() != prepared.size()) {
                subset.reserve(keys.size());
                for (size_t i = begin; i < end; ++i) {
                    subset.push_back(std::move(prepared[i]));
                }
            }
            const auto results = rocks->SubmitPrepared(nullptr,
                                                       keys,
                                                       subset.empty() ? prepared : subset,
                                                       std::vector<ErrorCode>(keys.size(), EC_OK),
                                                       !job.replicate || (must_persist && options.force_enqueue));
            const auto error =
                std::find_if(results.begin(), results.end(), [](ErrorCode value) { return value != EC_OK; });
            if (results.size() != keys.size() || error != results.end()) {
                if (job.replicate) {
                    // Publication precedes disk admission. A rejected backup is absent even after SyncAll.
                    (void)rocks->PersistCheckpointGap();
                }
                if (must_persist) {
                    if (rocks->HasPersistentFailure()) {
                        // Sync already rejects physical deletion. Keep the successful capture drainable.
                        std::lock_guard lock(mutex);
                        ++pipeline_errors;
                    } else {
                        Fail(error == results.end() ? EC_ERROR : *error, job.replicate);
                    }
                }
            }
            begin = end;
        }
    }

    void Run(size_t worker_index) noexcept {
        for (;;) {
            std::unique_ptr<Job> job;
            std::shared_ptr<MetadataMutationObserver> failed_observer;
            std::function<void()> hook;
            {
                std::unique_lock lock(mutex);
                auto &worker = workers[worker_index];
                worker.ready.wait(lock, [&] {
                    return !worker.queue.empty() || failure_pending || (closing && pending_submissions == 0);
                });
                if (failure_pending) {
                    failed_observer = observer;
                    failure_pending = false;
                }
                if (!worker.queue.empty()) {
                    job = std::move(worker.queue.front());
                    worker.queue.pop_front();
                    try {
                        hook = before_encode;
                    } catch (...) {
                        failure = EC_ERROR;
                        ++pipeline_errors;
                        if (job->replicate) {
                            CaptureFailedLocked();
                        }
                    }
                } else if (!failed_observer && closing && pending_submissions == 0) {
                    return;
                }
            }
            if (failed_observer) {
                if (rocks) {
                    (void)rocks->PersistCheckpointGap();
                }
                failed_observer->OnCaptureFailure(instance_id);
            }
            if (!job) {
                continue;
            }
            try {
                if (job->gap) {
                    // Never publish a cursor beyond the missing mutation before fencing its disk image.
                    if (rocks && rocks->PersistCheckpointGap() != EC_OK) {
                        Fail(EC_IO_ERROR);
                    } else {
                        for (uint32_t lane = worker_index; lane < options.lane_count; lane += workers.size()) {
                            if (job->gap->test(lane)) {
                                job->observer->OnCaptureGap(instance_id, lane);
                            }
                        }
                    }
                } else {
                    if (hook) {
                        hook();
                    }
                    EncodeAndSubmit(*job);
                }
            } catch (...) {
                Fail(EC_ERROR, job->replicate);
            }
            const auto ticket = job->ticket;
            const auto records = job->entries.size();
            const auto bytes = job->bytes;
            job.reset();
            {
                std::lock_guard lock(mutex);
                workers[worker_index].completed = ticket;
                workers[worker_index].records -= records;
                queued_records -= records;
                queued_bytes -= bytes;
                progress.notify_all();
            }
        }
    }

    bool WaitForSubmitted(const KeyVector *keys = nullptr) {
        std::unique_lock lock(mutex);
        if (!started || failure != EC_OK) {
            return false;
        }
        std::vector<bool> selected(workers.size(), !keys || keys->empty());
        if (keys) {
            for (const auto key : *keys) {
                selected[WorkerIndex(key)] = true;
            }
        }
        std::vector<uint64_t> targets(workers.size());
        for (size_t i = 0; i < workers.size(); ++i) {
            if (selected[i]) {
                targets[i] = workers[i].accepted;
            }
        }
        const auto now = std::chrono::steady_clock::now();
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::time_point::max() - now)
                .count();
        const auto deadline = options.sync_timeout_ms >= static_cast<uint64_t>(remaining)
                                  ? std::chrono::steady_clock::time_point::max()
                                  : now + std::chrono::milliseconds(static_cast<int64_t>(options.sync_timeout_ms));
        const auto complete = [&] {
            if (failure != EC_OK) {
                return true;
            }
            for (size_t i = 0; i < workers.size(); ++i) {
                if (selected[i] && workers[i].completed < targets[i]) {
                    return false;
                }
            }
            return true;
        };
        return progress.wait_until(lock, deadline, complete) && failure == EC_OK;
    }

    const std::string instance_id;
    RedisLocationCodec codec;
    MetaRocksBackend *const rocks;
    const Options options;
    std::mutex lifecycle_mutex;
    mutable std::mutex mutex;
    std::condition_variable progress;
    std::deque<Worker> workers;
    std::vector<std::thread> threads;
    std::shared_ptr<MetadataMutationObserver> observer;
    std::function<void()> before_encode;
    size_t queued_records = 0;
    size_t queued_bytes = 0;
    size_t pending_submissions = 0;
    int64_t dropped_records = 0;
    int64_t pipeline_errors = 0;
    bool started = false;
    bool closed = false;
    bool closing = false;
    bool capture_failed = false;
    bool failure_pending = false;
    ErrorCode failure = EC_OK;
};

MetadataEncodingPipeline::MetadataEncodingPipeline(std::string instance_id, MetaRocksBackend *rocks, Options options)
    : impl_(std::make_unique<Impl>(std::move(instance_id), rocks, options)) {}

MetadataEncodingPipeline::~MetadataEncodingPipeline() { (void)Close(); }

ErrorCode MetadataEncodingPipeline::Open() noexcept {
    std::lock_guard lifecycle_lock(impl_->lifecycle_mutex);
    if (impl_->started || impl_->closed || (!impl_->rocks && !impl_->options.best_effort_backup) ||
        impl_->instance_id.empty() || impl_->options.max_records == 0 || impl_->options.max_bytes == 0 ||
        impl_->options.lane_count == 0 || impl_->options.lane_count > 2048 || impl_->options.worker_count == 0 ||
        impl_->options.sync_timeout_ms == 0) {
        return EC_BADARGS;
    }
    try {
        const auto count = impl_->workers.size();
        impl_->threads.reserve(count);
        {
            std::lock_guard lock(impl_->mutex);
            impl_->started = true;
        }
        for (size_t i = 0; i < count; ++i) {
            impl_->threads.emplace_back([this, i] { impl_->Run(i); });
        }
        return EC_OK;
    } catch (...) {
        {
            std::lock_guard lock(impl_->mutex);
            impl_->closing = true;
            impl_->WakeAllWorkers();
        }
        for (auto &thread : impl_->threads) {
            if (thread.joinable()) {
                thread.join();
            }
        }
        std::lock_guard lock(impl_->mutex);
        impl_->started = false;
        impl_->closed = true;
        return EC_ERROR;
    }
}

ErrorCode MetadataEncodingPipeline::Close() noexcept {
    std::lock_guard lifecycle_lock(impl_->lifecycle_mutex);
    {
        std::lock_guard lock(impl_->mutex);
        if (!impl_->started) {
            return impl_->failure;
        }
        impl_->closing = true;
        impl_->WakeAllWorkers();
    }
    for (auto &thread : impl_->threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    std::lock_guard lock(impl_->mutex);
    impl_->started = false;
    impl_->closed = true;
    return impl_->failure;
}

std::vector<ErrorCode> MetadataEncodingPipeline::Submit(MetadataMutationKind kind,
                                                        const KeyVector &keys,
                                                        const CacheLocationMapVector *locations,
                                                        const PropertyMapVector *properties,
                                                        const LocationIdsPerKey *location_ids,
                                                        const std::vector<ErrorCode> &previous,
                                                        const std::vector<size_t> &must_persist_indices,
                                                        std::shared_ptr<MetadataMutationObserver> observer) noexcept {
    return SubmitImpl(
        kind, keys, locations, properties, location_ids, previous, must_persist_indices, std::move(observer), true);
}

std::vector<ErrorCode>
MetadataEncodingPipeline::SubmitUpsert(BatchMetaData &batch,
                                       const std::vector<ErrorCode> &previous,
                                       const std::vector<size_t> &must_persist_indices,
                                       std::shared_ptr<MetadataMutationObserver> observer) noexcept {
    return SubmitImpl(MetadataMutationKind::kUpsert,
                      batch.batch_keys,
                      &batch.batch_locations,
                      &batch.batch_properties,
                      nullptr,
                      previous,
                      must_persist_indices,
                      std::move(observer),
                      true,
                      &batch);
}

std::vector<ErrorCode> MetadataEncodingPipeline::SubmitDiskDeletes(const KeyVector &keys) noexcept {
    try {
        if (!impl_->rocks || impl_->rocks->HasPersistentFailure()) {
            return std::vector<ErrorCode>(keys.size(), EC_IO_ERROR);
        }
        return SubmitImpl(MetadataMutationKind::kDelete,
                          keys,
                          nullptr,
                          nullptr,
                          nullptr,
                          std::vector<ErrorCode>(keys.size(), EC_OK),
                          {},
                          nullptr,
                          false);
    } catch (...) {
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
}

std::vector<ErrorCode> MetadataEncodingPipeline::SubmitImpl(MetadataMutationKind kind,
                                                            const KeyVector &keys,
                                                            const CacheLocationMapVector *locations,
                                                            const PropertyMapVector *properties,
                                                            const LocationIdsPerKey *location_ids,
                                                            const std::vector<ErrorCode> &previous,
                                                            const std::vector<size_t> &must_persist_indices,
                                                            std::shared_ptr<MetadataMutationObserver> observer,
                                                            bool replicate,
                                                            BatchMetaData *consume) noexcept {
    try {
        const bool fields = kind == MetadataMutationKind::kPut || kind == MetadataMutationKind::kUpsert;
        const bool erases = kind == MetadataMutationKind::kDeleteLocations;
        const bool deleting = kind == MetadataMutationKind::kDelete || erases;
        if (replicate && !observer) {
            return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
        }
        if (impl_->workers.empty()) {
            return std::vector<ErrorCode>(keys.size(), EC_ERROR);
        }
        const auto invalid_batch = [&] {
            std::lock_guard lock(impl_->mutex);
            const auto ec = impl_->CheckSubmissionLocked(observer);
            if (ec == EC_OK && replicate) {
                impl_->CaptureFailedLocked();
            }
            return std::vector<ErrorCode>(keys.size(), ec == EC_OK ? EC_BADARGS : ec);
        };
        if ((!fields && !deleting) || previous.size() != keys.size() ||
            (fields &&
             (!locations || !properties || locations->size() != keys.size() || properties->size() != keys.size())) ||
            (erases && (!location_ids || location_ids->size() != keys.size()))) {
            return invalid_batch();
        }
        std::vector<bool> must_persist;
        if (!must_persist_indices.empty()) {
            must_persist.resize(keys.size());
        }
        for (const auto index : must_persist_indices) {
            if (index >= keys.size()) {
                return invalid_batch();
            }
            must_persist[index] = true;
        }
        auto results = previous;
        const auto eligible = [&](size_t index) {
            return (previous[index] == EC_OK || (deleting && previous[index] == EC_NOENT)) &&
                   (!erases || !(*location_ids)[index].empty());
        };
        Impl::Admissions admissions{};
        size_t eligible_count = 0;
        size_t bytes = 0;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (!eligible(i)) {
                continue;
            }
            auto &admission = admissions[impl_->WorkerIndex(keys[i])];
            if (admission.records == 0) {
                admission.bytes = sizeof(Impl::Job) + 128;
                AddBytes(bytes, admission.bytes);
            }
            const auto entry_bytes = Impl::EntryBytes(fields ? &(*locations)[i] : nullptr,
                                                      fields ? &(*properties)[i] : nullptr,
                                                      erases ? &(*location_ids)[i] : nullptr);
            AddBytes(admission.bytes, entry_bytes);
            AddBytes(bytes, entry_bytes);
            ++admission.records;
            ++eligible_count;
            if (eligible_count > impl_->options.max_records || bytes > impl_->options.max_bytes) {
                break;
            }
        }
        // Reserve before materializing the jobs so concurrent producers share the same memory bound.
        Impl::Reservation reservation{*impl_, admissions, replicate};
        {
            std::lock_guard lock(impl_->mutex);
            if (const auto ec = impl_->CheckSubmissionLocked(observer); ec != EC_OK) {
                return std::vector<ErrorCode>(keys.size(), ec);
            }
            if (eligible_count == 0) {
                return results;
            }
            if (eligible_count > impl_->options.max_records - impl_->queued_records ||
                impl_->queued_bytes >= impl_->options.max_bytes || bytes > impl_->options.max_bytes - impl_->queued_bytes) {
                if (replicate && impl_->rocks) {
                    impl_->rocks->InvalidateCheckpoint();
                }
                for (size_t i = 0; i < keys.size(); ++i) {
                    if (eligible(i)) {
                        if (replicate) {
                            impl_->MarkGapLocked(HashKey(keys[i]) % impl_->options.lane_count);
                        }
                        results[i] = EC_TIMEOUT;
                        ++impl_->dropped_records;
                    }
                }
                return results;
            }
            impl_->queued_records += eligible_count;
            impl_->queued_bytes += bytes;
            for (size_t i = 0; i < impl_->workers.size(); ++i) {
                impl_->workers[i].records += admissions[i].records;
            }
            ++impl_->pending_submissions;
            reservation.active = true;
        }
        std::array<std::unique_ptr<Impl::Job>, Impl::kMaxWorkers> jobs;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (!eligible(i)) {
                continue;
            }
            const auto index = impl_->WorkerIndex(keys[i]);
            auto &job = jobs[index];
            if (!job) {
                job = std::make_unique<Impl::Job>();
                job->kind = kind;
                job->observer = observer;
                job->replicate = replicate;
                job->entries.reserve(admissions[index].records);
                job->bytes = admissions[index].bytes;
            }
            auto &entry = job->entries.emplace_back();
            entry.key = keys[i];
            entry.index = i;
            entry.must_persist = !replicate || (!must_persist.empty() && must_persist[i]);
            if (consume) {
                entry.locations = std::move(consume->batch_locations[i]);
                entry.properties = std::move(consume->batch_properties[i]);
            } else if (fields) {
                entry.locations = (*locations)[i];
                entry.properties = (*properties)[i];
            } else if (erases) {
                entry.erase_ids = (*location_ids)[i];
            }
        }
        std::unique_lock lock(impl_->mutex);
        uint32_t wake = 0;
        for (size_t i = 0; i < impl_->workers.size(); ++i) {
            auto &job = jobs[i];
            if (!job) {
                continue;
            }
            if (impl_->closing || impl_->workers[i].accepted == std::numeric_limits<uint64_t>::max()) {
                const auto error = impl_->closing ? EC_ERROR : EC_OUT_OF_RANGE;
                for (const auto &entry : job->entries) {
                    results[entry.index] = error;
                }
                continue;
            }
            auto &worker = impl_->workers[i];
            job->ticket = worker.accepted + 1;
            try {
                worker.queue.push_back(std::move(job));
            } catch (...) {
                for (const auto &entry : job->entries) {
                    results[entry.index] = EC_ERROR;
                }
                continue;
            }
            worker.accepted = worker.queue.back()->ticket;
            if (worker.queue.size() == 1) {
                wake |= 1u << i;
            }
            admissions[i] = {};
        }
        reservation.FinishLocked();
        lock.unlock();
        for (size_t i = 0; wake; ++i, wake >>= 1) {
            if (wake & 1u) {
                impl_->workers[i].ready.notify_one();
            }
        }
        return results;
    } catch (...) {
        {
            std::lock_guard lock(impl_->mutex);
            if (replicate && impl_->CheckSubmissionLocked(observer) == EC_OK) {
                impl_->CaptureFailedLocked();
            }
        }
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
}

bool MetadataEncodingPipeline::Sync(const KeyVector &keys) noexcept {
    try {
        return impl_->WaitForSubmitted(&keys) && (!impl_->rocks || impl_->rocks->Sync(keys));
    } catch (...) {
        return false;
    }
}

bool MetadataEncodingPipeline::Drain() noexcept {
    try {
        return impl_->WaitForSubmitted();
    } catch (...) {
        return false;
    }
}

bool MetadataEncodingPipeline::IsReplicationDrained() const noexcept {
    std::lock_guard lock(impl_->mutex);
    return impl_->started && !impl_->closing && impl_->failure == EC_OK && !impl_->capture_failed &&
           impl_->queued_bytes == 0 && impl_->pending_submissions == 0;
}

bool MetadataEncodingPipeline::SyncAll() noexcept {
    try {
        return impl_->WaitForSubmitted() && (!impl_->rocks || impl_->rocks->SyncAll());
    } catch (...) {
        return false;
    }
}

size_t MetadataEncodingPipeline::GetMemUsage() const noexcept {
    std::lock_guard lock(impl_->mutex);
    return impl_->queued_bytes;
}

MetaStorageBackend::AsyncWriteStats MetadataEncodingPipeline::GetAsyncWriteStats() noexcept {
    std::lock_guard lock(impl_->mutex);
    MetaStorageBackend::AsyncWriteStats result;
    for (const auto &worker : impl_->workers) {
        result.max_async_queue_size = std::max<int64_t>(result.max_async_queue_size, worker.records);
    }
    result.avg_async_queue_size = impl_->workers.empty() ? 0 : impl_->queued_records / impl_->workers.size();
    result.dropped_key_count = std::exchange(impl_->dropped_records, 0);
    result.pipeline_error_count = std::exchange(impl_->pipeline_errors, 0);
    return result;
}

void MetadataEncodingPipeline::SetBeforeEncodeHookForTesting(std::function<void()> hook) {
    std::lock_guard lock(impl_->mutex);
    impl_->before_encode = std::move(hook);
}

} // namespace kv_cache_manager
