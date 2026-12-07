#include "src/master/meta/meta_rocks_backend.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <mutex>
#include <random>
#include <rocksdb/db.h>
#include <rocksdb/options.h>
#include <rocksdb/write_batch.h>
#include <shared_mutex>
#include <thread>
#include <unistd.h>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/common/standard_uri.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_rocks_codec.h"

namespace kv_cache_manager {
namespace {
using Clock = std::chrono::steady_clock;
constexpr char kFormatKey[] = "F";
constexpr char kInstanceKey[] = "I";
constexpr char kSequenceKey[] = "S";
constexpr char kMetadataKey[] = "M";
constexpr char kFormatVersion[] = "kvcm-fieldmap-v1";
constexpr uint64_t kDefaultQueueKeys = 102400;
constexpr uint64_t kDefaultQueueBytes = 64u << 20;
constexpr uint64_t kDefaultSyncTimeoutMs = 30000;
constexpr uint64_t kMaxBatchJobs = 64;
constexpr uint64_t kDefaultMaxBatchKeys = 204800;
constexpr uint64_t kMaxBatchBytes = 16u << 20;
constexpr auto kDropWarningInterval = std::chrono::seconds(30);

const char *WriteKindName(MetaWriteKind kind) {
    switch (kind) {
    case MetaWriteKind::kPut:
        return "put";
    case MetaWriteKind::kUpsert:
        return "upsert";
    case MetaWriteKind::kDelete:
        return "delete";
    case MetaWriteKind::kDeleteLocations:
        return "delete_locations";
    }
    return "unknown";
}

ErrorCode StatusCode(const rocksdb::Status &status) {
    if (status.ok()) {
        return EC_OK;
    }
    if (status.IsNotFound()) {
        return EC_NOENT;
    }
    if (status.IsCorruption()) {
        return EC_CORRUPTION;
    }
    if (status.IsInvalidArgument()) {
        return EC_BADARGS;
    }
    return EC_IO_ERROR;
}
std::string DiskKey(KeyType key) {
    const auto bits = static_cast<uint64_t>(key) ^ (uint64_t{1} << 63);
    std::string encoded(9, 'K');
    for (unsigned i = 0; i < 8; ++i) {
        encoded[i + 1] = static_cast<char>(bits >> (56 - 8 * i));
    }
    return encoded;
}
bool DecodeKey(std::string_view encoded, KeyType &key) {
    if (encoded.size() != 9 || encoded.front() != 'K') {
        return false;
    }
    uint64_t bits = 0;
    for (unsigned i = 1; i < 9; ++i) {
        bits = (bits << 8) | static_cast<unsigned char>(encoded[i]);
    }
    bits ^= uint64_t{1} << 63;
    static_assert(sizeof(key) == sizeof(bits));
    std::memcpy(&key, &bits, sizeof(key));
    return true;
}
std::string Hex(std::string_view bytes) {
    constexpr char alphabet[] = "0123456789abcdef";
    std::string encoded;
    encoded.reserve(bytes.size() * 2);
    for (const unsigned char byte : bytes) {
        encoded.push_back(alphabet[byte >> 4]);
        encoded.push_back(alphabet[byte & 15]);
    }
    return encoded;
}
bool Unhex(std::string_view encoded, std::string &bytes) {
    if (encoded.size() != 18) {
        return false;
    }
    bytes.clear();
    for (size_t i = 0; i < encoded.size(); i += 2) {
        const auto digit = [](char c) {
            return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        };
        const int high = digit(encoded[i]), low = digit(encoded[i + 1]);
        if (high < 0 || low < 0) {
            return false;
        }
        bytes.push_back(static_cast<char>(high * 16 + low));
    }
    KeyType ignored;
    return DecodeKey(bytes, ignored);
}
bool PositiveParameter(const StandardUri &uri, const char *name, uint64_t fallback, uint64_t &out) {
    const auto text = uri.GetParam(name);
    out = fallback;
    if (text.empty()) {
        return !uri.HasParam(name);
    }
    const auto result = std::from_chars(text.data(), text.data() + text.size(), out);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size() && out > 0;
}
bool BooleanParameter(const StandardUri &uri, const char *name, bool fallback, bool &out) {
    if (!uri.HasParam(name)) {
        out = fallback;
        return true;
    }
    const auto value = uri.GetParam(name);
    if (value == "true" || value == "1") {
        out = true;
        return true;
    }
    if (value == "false" || value == "0") {
        out = false;
        return true;
    }
    return false;
}
} // namespace
struct MetaRocksBackend::Impl {
    struct Entry {
        std::string key;
        std::string payload;
    };
    struct Job {
        MetaWriteKind kind = MetaWriteKind::kPut;
        std::vector<Entry> entries;
        std::vector<bool> enabled;
        std::vector<ErrorCode> results;
        uint64_t sequence = 0;
        uint64_t bytes = 0;
        bool published = false;
        bool cancelled = false;
        uint64_t ReservedKeys() const { return std::max<uint64_t>(entries.size(), 1); }
    };
    struct State {
        mutable std::mutex mutex;
        std::condition_variable changed;
        std::string instance;
        std::unique_ptr<rocksdb::DB> database;
        std::deque<std::shared_ptr<Job>> queue;
        std::vector<std::shared_ptr<Job>> batch_jobs;
        std::thread writer;
        uint64_t accepted = 0;
        uint64_t durable = 0;
        uint64_t queued_bytes = 0;
        uint64_t queued_keys = 0;
        uint64_t queue_keys = kDefaultQueueKeys;
        uint64_t queue_bytes = kDefaultQueueBytes;
        uint64_t timeout_ms = kDefaultSyncTimeoutMs;
        uint64_t max_batch_keys = kDefaultMaxBatchKeys;
        bool opened = false;
        bool closing = false;
        bool asynchronous = true;
        bool drop_on_queue_full = true;
        bool backup_incomplete = false;
        uint64_t dropped_keys_total = 0;
        Clock::time_point last_drop_warning;
        ErrorCode failure = EC_OK;
        const pid_t pid = getpid();
        AsyncWriteStats stats;
        std::function<ErrorCode()> before_write;
        void Fail(ErrorCode error) {
            if (failure == EC_OK) {
                failure = error == EC_OK ? EC_IO_ERROR : error;
            }
            changed.notify_all();
        }
        ErrorCode Health() const { return pid != getpid() || !opened || closing ? EC_ERROR : failure; }
        ErrorCode WaitForSequence(uint64_t target, std::unique_lock<std::mutex> &lock) {
            if (!changed.wait_until(lock, Clock::now() + std::chrono::milliseconds(timeout_ms), [&] {
                    return durable >= target || failure != EC_OK || !opened;
                })) {
                return EC_TIMEOUT;
            }
            if (failure != EC_OK) {
                return failure;
            }
            return durable >= target ? EC_OK : EC_ERROR;
        }
        ErrorCode WriteBatch(const std::function<ErrorCode()> &hook) {
            rocksdb::WriteBatch batch;
            bool has_published_write = false;
            for (const auto &job : batch_jobs) {
                if (job->cancelled) {
                    continue;
                }
                has_published_write = true;
                for (size_t i = 0; i < job->entries.size(); ++i) {
                    if (!job->enabled[i]) {
                        continue;
                    }
                    const auto &entry = job->entries[i];
                    rocksdb::Status status;
                    switch (job->kind) {
                    case MetaWriteKind::kPut:
                        status = batch.Put(entry.key, entry.payload);
                        break;
                    case MetaWriteKind::kDelete:
                        status = batch.Delete(entry.key);
                        break;
                    case MetaWriteKind::kUpsert:
                    case MetaWriteKind::kDeleteLocations:
                        status = batch.Merge(entry.key, entry.payload);
                        break;
                    }
                    if (!status.ok()) {
                        return StatusCode(status);
                    }
                }
            }
            if (!has_published_write) {
                return EC_OK;
            }
            const auto status = batch.Put(kSequenceKey, std::to_string(batch_jobs.back()->sequence));
            if (!status.ok()) {
                return StatusCode(status);
            }
            if (hook) {
                const auto error = hook();
                if (error != EC_OK) {
                    return error;
                }
            }
            rocksdb::WriteOptions options;
            options.sync = true;
            return StatusCode(database->Write(options, &batch));
        }
        void Run() noexcept {
            for (;;) {
                batch_jobs.clear();
                std::function<ErrorCode()> hook;
                ErrorCode error = EC_OK;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    changed.wait(lock, [&] {
                        return (closing && queue.empty()) || (!queue.empty() && queue.front()->published);
                    });
                    if (queue.empty()) {
                        break;
                    }
                    uint64_t keys = 0, bytes = 0;
                    for (const auto &job : queue) {
                        if (!job->published || batch_jobs.size() == kMaxBatchJobs) {
                            break;
                        }
                        // A job already admitted to the queue must make progress,
                        // even when it exceeds a batch limit on its own.
                        if (!batch_jobs.empty() &&
                            (keys >= max_batch_keys || job->entries.size() > max_batch_keys - keys ||
                             bytes >= kMaxBatchBytes || job->bytes > kMaxBatchBytes - bytes)) {
                            break;
                        }
                        batch_jobs.push_back(job);
                        keys += job->entries.size();
                        bytes += job->bytes;
                    }
                    try {
                        hook = before_write;
                    } catch (...) {
                        Fail(EC_ERROR);
                    }
                    error = failure;
                }
                const auto begin = Clock::now();
                try {
                    if (error == EC_OK) {
                        error = WriteBatch(hook);
                    }
                } catch (...) {
                    error = EC_IO_ERROR;
                }
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (error != EC_OK) {
                        Fail(error);
                        ++stats.pipeline_error_count;
                    } else {
                        durable = batch_jobs.back()->sequence;
                        for (const auto &job : batch_jobs) {
                            if (!job->cancelled) {
                                for (const bool selected : job->enabled) {
                                    stats.flush_key_count += selected;
                                }
                            }
                        }
                    }
                    for (const auto &job : batch_jobs) {
                        queued_bytes -= job->bytes;
                        queued_keys -= job->ReservedKeys();
                        queue.pop_front();
                    }
                    stats.batch_flush_time_us =
                        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - begin).count();
                    changed.notify_all();
                }
            }
        }
    };
    class Reservation final : public MetaWriteReservation {
    public:
        Reservation(std::shared_ptr<State> state, std::shared_ptr<Job> job)
            : state_(std::move(state)), job_(std::move(job)) {}
        ~Reservation() override {
            if (state_->pid != getpid()) {
                return;
            }
            std::lock_guard<std::mutex> lock(state_->mutex);
            if (!job_->published) {
                job_->cancelled = true;
                job_->published = true;
                state_->changed.notify_all();
            }
        }
        std::vector<ErrorCode> Publish(const std::vector<ErrorCode> &previous) noexcept override {
            if (state_->pid != getpid()) {
                std::fill(job_->results.begin(), job_->results.end(), EC_ERROR);
                return std::move(job_->results);
            }
            std::unique_lock<std::mutex> lock(state_->mutex);
            if (job_->published) {
                std::fill(job_->results.begin(), job_->results.end(), EC_ERROR);
                return std::move(job_->results);
            }
            ErrorCode error = state_->Health();
            if (previous.size() != job_->entries.size()) {
                error = EC_BADARGS;
            }
            for (size_t i = 0; i < job_->entries.size(); ++i) {
                const auto prior = previous.size() == job_->entries.size() ? previous[i] : EC_BADARGS;
                const bool deleting =
                    job_->kind == MetaWriteKind::kDelete || job_->kind == MetaWriteKind::kDeleteLocations;
                job_->enabled[i] = error == EC_OK && (prior == EC_OK || (deleting && prior == EC_NOENT));
                job_->results[i] = error == EC_OK ? prior : error;
            }
            job_->cancelled = error != EC_OK;
            job_->published = true;
            state_->changed.notify_all();
            if (error == EC_OK && !state_->asynchronous) {
                error = state_->WaitForSequence(job_->sequence, lock);
                if (error != EC_OK) {
                    for (auto &result : job_->results) {
                        if (result == EC_OK || result == EC_NOENT) {
                            result = error;
                        }
                    }
                }
            }
            return std::move(job_->results);
        }

    private:
        std::shared_ptr<State> state_;
        std::shared_ptr<Job> job_;
    };
    class DroppedReservation final : public MetaWriteReservation {
    public:
        DroppedReservation(std::shared_ptr<State> state, MetaWriteKind kind, size_t size, uint64_t incoming_bytes)
            : state_(std::move(state))
            , kind_(kind)
            , results_(size, EC_ERROR)
            , incoming_bytes_(incoming_bytes)
            , queued_jobs_(state_->queue.size())
            , queued_keys_(state_->queued_keys)
            , queued_bytes_(state_->queued_bytes) {
            if (incoming_bytes > state_->queue_bytes) {
                reason_ = "job_byte_limit";
            } else if (std::max<uint64_t>(size, 1) > state_->queue_keys - queued_keys_) {
                reason_ = "queue_key_limit";
            } else {
                reason_ = "queue_byte_limit";
            }
        }

        std::vector<ErrorCode> Publish(const std::vector<ErrorCode> &previous) noexcept override {
            if (state_->pid != getpid()) {
                return std::move(results_);
            }
            size_t dropped_keys = 0;
            uint64_t dropped_keys_total = 0;
            bool warn = false;
            {
                std::lock_guard<std::mutex> lock(state_->mutex);
                if (published_ || previous.size() != results_.size()) {
                    std::fill(results_.begin(), results_.end(), EC_BADARGS);
                    return std::move(results_);
                }
                published_ = true;
                const auto health = state_->Health();
                const bool deleting = kind_ == MetaWriteKind::kDelete || kind_ == MetaWriteKind::kDeleteLocations;
                for (size_t i = 0; i < previous.size(); ++i) {
                    results_[i] = previous[i];
                    if (previous[i] == EC_OK || (deleting && previous[i] == EC_NOENT)) {
                        if (health != EC_OK) {
                            results_[i] = health;
                        } else {
                            ++dropped_keys;
                        }
                    }
                }
                if (dropped_keys > 0) {
                    state_->stats.dropped_key_count += dropped_keys;
                    state_->dropped_keys_total += dropped_keys;
                    state_->backup_incomplete = true;
                    const auto now = Clock::now();
                    if (LoggerBroker::IsLevelEnable(Logger::LEVEL_WARN) &&
                        (state_->last_drop_warning == Clock::time_point{} ||
                         now - state_->last_drop_warning >= kDropWarningInterval)) {
                        state_->last_drop_warning = now;
                        dropped_keys_total = state_->dropped_keys_total;
                        warn = true;
                    }
                }
            }
            if (warn) {
                KVCM_LOG_WARN("rocksdb persistence backup dropped, memory write accepted, instance[%s] op[%s] "
                              "reason[%s] dropped_keys[%zu] dropped_keys_total[%llu] queue_jobs[%zu] "
                              "queue_keys[%llu/%llu] "
                              "queue_bytes[%llu/%llu] incoming_bytes[%llu] warn_interval_s[30]",
                              state_->instance.c_str(),
                              WriteKindName(kind_),
                              reason_,
                              dropped_keys,
                              static_cast<unsigned long long>(dropped_keys_total),
                              queued_jobs_,
                              static_cast<unsigned long long>(queued_keys_),
                              static_cast<unsigned long long>(state_->queue_keys),
                              static_cast<unsigned long long>(queued_bytes_),
                              static_cast<unsigned long long>(state_->queue_bytes),
                              static_cast<unsigned long long>(incoming_bytes_));
            }
            return std::move(results_);
        }

    private:
        std::shared_ptr<State> state_;
        MetaWriteKind kind_;
        std::vector<ErrorCode> results_;
        uint64_t incoming_bytes_;
        size_t queued_jobs_;
        uint64_t queued_keys_;
        uint64_t queued_bytes_;
        const char *reason_;
        bool published_ = false;
    };
    explicit Impl(RedisLocationCodec value) : codec(std::move(value)), state(std::make_shared<State>()) {}
    RedisLocationCodec codec;
    LocationIdInterner ids;
    LocationSpecNameInterner names;
    std::shared_ptr<State> state;
    std::shared_mutex lifecycle_mutex; // Exclusive for Open/Close, shared for active disk readers.
    std::string path;
    bool initialized = false;

    ErrorCode OpenDatabase(std::unique_ptr<rocksdb::DB> &database, uint64_t &sequence) {
        if (std::filesystem::is_symlink(path)) {
            return EC_BADARGS;
        }
        std::filesystem::create_directories(std::filesystem::path(path).parent_path());
        rocksdb::Options options;
        options.create_if_missing = true;
        options.compression = rocksdb::kNoCompression;
        options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
        options.max_successive_merges = 16;
        rocksdb::DB *raw = nullptr;
        auto status = rocksdb::DB::Open(options, path, &raw);
        database.reset(raw);
        if (!status.ok()) {
            return StatusCode(status);
        }
        std::string format;
        std::string stored_instance;
        std::string stored_sequence;
        status = database->Get(rocksdb::ReadOptions{}, kFormatKey, &format);
        if (status.IsNotFound()) {
            std::unique_ptr<rocksdb::Iterator> iterator(database->NewIterator(rocksdb::ReadOptions{}));
            iterator->SeekToFirst();
            if (!iterator->status().ok()) {
                return StatusCode(iterator->status());
            }
            if (iterator->Valid()) {
                return EC_CORRUPTION;
            }
            rocksdb::WriteBatch header;
            for (const auto &[key, value] :
                 FieldMap{{kFormatKey, kFormatVersion}, {kInstanceKey, state->instance}, {kSequenceKey, "0"}}) {
                status = header.Put(key, value);
                if (!status.ok()) {
                    return StatusCode(status);
                }
            }
            rocksdb::WriteOptions write;
            write.sync = true;
            sequence = 0;
            return StatusCode(database->Write(write, &header));
        }
        if (!status.ok()) {
            return StatusCode(status);
        }
        if (format != kFormatVersion) {
            return EC_CORRUPTION;
        }
        status = database->Get(rocksdb::ReadOptions{}, kInstanceKey, &stored_instance);
        if (status.ok() && stored_instance != state->instance) {
            return EC_BADARGS;
        }
        if (status.ok()) {
            status = database->Get(rocksdb::ReadOptions{}, kSequenceKey, &stored_sequence);
        }
        if (!status.ok()) {
            return status.IsNotFound() ? EC_CORRUPTION : StatusCode(status);
        }
        const auto parsed =
            std::from_chars(stored_sequence.data(), stored_sequence.data() + stored_sequence.size(), sequence);
        if (parsed.ec != std::errc{} || parsed.ptr != stored_sequence.data() + stored_sequence.size()) {
            return EC_CORRUPTION;
        }
        return EC_OK;
    }
    ErrorCode ReserveDroppedWrite(MetaWriteKind kind,
                                  size_t size,
                                  uint64_t incoming_bytes,
                                  bool allow_drop,
                                  std::unique_ptr<MetaWriteReservation> &out) {
        std::lock_guard<std::mutex> lock(state->mutex);
        const auto health = state->Health();
        if (health != EC_OK) {
            return health;
        }
        if (!allow_drop || !state->drop_on_queue_full) {
            return EC_OUT_OF_LIMIT;
        }
        out = std::make_unique<DroppedReservation>(state, kind, size, incoming_bytes);
        return EC_OK;
    }
    ErrorCode
    ReserveJob(const std::shared_ptr<Job> &job, std::unique_ptr<MetaWriteReservation> &out, bool allow_drop = false) {
        for (const auto &entry : job->entries) {
            if (entry.key.size() > std::numeric_limits<uint32_t>::max() ||
                entry.payload.size() > std::numeric_limits<uint32_t>::max()) {
                return EC_OUT_OF_LIMIT;
            }
        }
        auto reservation = std::make_unique<Reservation>(state, job);
        std::lock_guard<std::mutex> lock(state->mutex);
        const auto health = state->Health();
        if (health != EC_OK) {
            return health;
        }
        if (job->ReservedKeys() > state->queue_keys - state->queued_keys ||
            job->bytes > state->queue_bytes - state->queued_bytes) {
            if (allow_drop && state->drop_on_queue_full) {
                out = std::make_unique<DroppedReservation>(state, job->kind, job->entries.size(), job->bytes);
                return EC_OK;
            }
            return EC_OUT_OF_LIMIT;
        }
        if (state->accepted == std::numeric_limits<uint64_t>::max()) {
            return EC_OUT_OF_RANGE;
        }
        job->sequence = state->accepted + 1;
        state->queue.push_back(job);
        state->accepted = job->sequence;
        state->queued_bytes += job->bytes;
        state->queued_keys += job->ReservedKeys();
        out = std::move(reservation);
        return EC_OK;
    }
    ErrorCode WaitForPendingWrites() {
        if (state->pid != getpid()) {
            return EC_ERROR;
        }
        std::unique_lock<std::mutex> lock(state->mutex);
        const auto health = state->Health();
        return health == EC_OK ? state->WaitForSequence(state->accepted, lock) : health;
    }
    void ReportReadError(ErrorCode error) {
        if (error == EC_CORRUPTION || error == EC_IO_ERROR) {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->Fail(error);
        }
    }
    ErrorCode Read(std::string_view key, FieldMap &fields) {
        fields.clear();
        std::shared_lock<std::shared_mutex> lifecycle_lock(lifecycle_mutex);
        rocksdb::DB *database = nullptr;
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            const auto health = state->Health();
            if (health != EC_OK) {
                return health;
            }
            database = state->database.get();
        }
        std::string encoded;
        const auto status = database->Get(rocksdb::ReadOptions{}, rocksdb::Slice(key.data(), key.size()), &encoded);
        if (!status.ok()) {
            const auto error = StatusCode(status);
            ReportReadError(error);
            return error;
        }
        if (!rocks_meta_detail::DecodeFields(encoded, &fields)) {
            ReportReadError(EC_CORRUPTION);
            return EC_CORRUPTION;
        }
        // Redis hashes do not exist when their last field has been erased.
        return fields.empty() ? EC_NOENT : EC_OK;
    }
};
MetaRocksBackend::MetaRocksBackend() : MetaRocksBackend(RedisLocationCodec{}) {}

MetaRocksBackend::MetaRocksBackend(RedisLocationCodec codec) : impl_(std::make_unique<Impl>(std::move(codec))) {}

MetaRocksBackend::~MetaRocksBackend() {
    if (impl_ && impl_->state->pid != getpid()) {
        // Threads cannot be joined after fork. Child operations are rejected.
        (void)impl_.release();
        return;
    }
    (void)Close();
}

std::string MetaRocksBackend::GetStorageType() noexcept { return "rocksdb"; }

ErrorCode MetaRocksBackend::GetHealth() const noexcept {
    if (impl_->state->pid != getpid()) {
        return EC_ERROR;
    }
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    return impl_->state->Health();
}

size_t MetaRocksBackend::GetMemUsage() const noexcept {
    if (impl_->state->pid != getpid()) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    uint64_t bytes = impl_->state->queued_bytes;
    if (impl_->state->database) {
        uint64_t resident = 0;
        if (impl_->state->database->GetIntProperty("rocksdb.cur-size-all-mem-tables", &resident)) {
            bytes += resident;
        }
        if (impl_->state->database->GetIntProperty("rocksdb.estimate-table-readers-mem", &resident)) {
            bytes += resident;
        }
    }
    return bytes;
}

ErrorCode MetaRocksBackend::Init(const std::string &instance,
                                 const std::shared_ptr<MetaStorageBackendConfig> &config) noexcept {
    try {
        if (!config || instance.empty() || impl_->initialized || instance.find('\0') != std::string::npos) {
            return EC_BADARGS;
        }
        const auto uri = StandardUri::FromUri(config->GetStorageUri());
        if (!uri.Valid() || uri.GetProtocol() != "rocksdb") {
            return EC_BADARGS;
        }
        constexpr std::pair<const char *, const char *> removed_parameters[]{
            {"rocksdb_path", "put the local path in the rocksdb URI"},
            {"rocksdb_queue_items", "use async_max_size in Key-operation units"},
            {"rocksdb_max_batch_keys", "use async_max_batch"},
            {"rocksdb_sync_timeout_ms", "use async_sync_timeout_ms"},
            {"rocksdb_max_batch_jobs", "use async_max_batch; job grouping is managed internally"},
            {"rocksdb_max_batch_bytes", "use async_max_batch; byte grouping is managed internally"}};
        for (const auto &[name, replacement] : removed_parameters) {
            if (uri.HasParam(name)) {
                KVCM_LOG_ERROR("metadata parameter[%s] was removed: %s", name, replacement);
                return EC_BADARGS;
            }
        }
        const auto root = uri.GetPath();
        if (root.empty() || root.find('\0') != std::string::npos || !std::filesystem::path(root).is_absolute()) {
            return EC_BADARGS;
        }
        auto &state = *impl_->state;
        if (!PositiveParameter(uri, "async_max_size", kDefaultQueueKeys, state.queue_keys) ||
            !PositiveParameter(uri, "rocksdb_queue_bytes", kDefaultQueueBytes, state.queue_bytes) ||
            !PositiveParameter(uri, "async_sync_timeout_ms", kDefaultSyncTimeoutMs, state.timeout_ms) ||
            !PositiveParameter(uri, "async_max_batch", kDefaultMaxBatchKeys, state.max_batch_keys) ||
            state.timeout_ms > 3600000 || state.queue_keys > (uint64_t{1} << 32) ||
            state.queue_bytes > (uint64_t{1} << 40) || state.max_batch_keys > (uint64_t{1} << 32)) {
            return EC_BADARGS;
        }
        if (!BooleanParameter(uri, "rocksdb_async", true, state.asynchronous)) {
            return EC_BADARGS;
        }
        const bool can_drop = state.asynchronous && config->GetMemoryPrimary();
        if (!BooleanParameter(uri, "rocksdb_drop_on_queue_full", can_drop, state.drop_on_queue_full) ||
            (state.drop_on_queue_full && !can_drop)) {
            return EC_BADARGS;
        }
        state.instance = instance;
        impl_->path = (std::filesystem::path(root).lexically_normal() / ("instance-" + Hex(instance))).string();
        impl_->initialized = true;
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::Open() noexcept {
    auto &state = *impl_->state;
    if (state.pid != getpid()) {
        return EC_ERROR;
    }
    try {
        std::unique_lock<std::shared_mutex> lifecycle_lock(impl_->lifecycle_mutex);
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!impl_->initialized || state.opened || state.failure != EC_OK) {
            return EC_ERROR;
        }
        std::unique_ptr<rocksdb::DB> database;
        uint64_t sequence = 0;
        const auto error = impl_->OpenDatabase(database, sequence);
        if (error != EC_OK) {
            return error;
        }
        state.database = std::move(database);
        state.accepted = sequence;
        state.durable = sequence;
        state.closing = false;
        state.opened = true;
        try {
            state.batch_jobs.reserve(kMaxBatchJobs);
            state.writer = std::thread([shared = impl_->state] { shared->Run(); });
        } catch (...) {
            state.opened = false;
            state.database.reset();
            return EC_ERROR;
        }
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::Close() noexcept {
    auto &state = *impl_->state;
    if (state.pid != getpid()) {
        return EC_ERROR;
    }
    std::unique_lock<std::shared_mutex> lifecycle_lock(impl_->lifecycle_mutex);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.opened) {
            return state.failure;
        }
        state.closing = true;
        for (const auto &job : state.queue) {
            if (!job->published) {
                // Local may already contain this unpublished change. Fail
                // waiters before the writer can skip it and advance the prefix.
                state.Fail(EC_ERROR);
                job->cancelled = true;
                job->published = true;
            }
        }
        state.changed.notify_all();
    }
    if (state.writer.joinable()) {
        state.writer.join();
    }
    std::lock_guard<std::mutex> lock(state.mutex);
    state.opened = false;
    state.database.reset();
    state.changed.notify_all();
    return state.failure;
}

ErrorCode MetaRocksBackend::ReserveWrite(MetaWriteKind kind,
                                         RequestContext *,
                                         const KeyVector &keys,
                                         const CacheLocationMapVector *locations,
                                         const PropertyMapVector *properties,
                                         const LocationIdsPerKey *ids,
                                         std::unique_ptr<MetaWriteReservation> *out) noexcept {
    return ReserveWriteImpl(kind, keys, locations, properties, ids, out, true);
}

ErrorCode MetaRocksBackend::ReserveStrictWrite(MetaWriteKind kind,
                                               RequestContext *,
                                               const KeyVector &keys,
                                               const CacheLocationMapVector *locations,
                                               const PropertyMapVector *properties,
                                               const LocationIdsPerKey *ids,
                                               std::unique_ptr<MetaWriteReservation> *out) noexcept {
    return ReserveWriteImpl(kind, keys, locations, properties, ids, out, false);
}

ErrorCode MetaRocksBackend::ReserveWriteImpl(MetaWriteKind kind,
                                             const KeyVector &keys,
                                             const CacheLocationMapVector *locations,
                                             const PropertyMapVector *properties,
                                             const LocationIdsPerKey *ids,
                                             std::unique_ptr<MetaWriteReservation> *out,
                                             bool allow_drop) noexcept {
    try {
        if (!out || impl_->state->pid != getpid()) {
            return EC_BADARGS;
        }
        out->reset();
        const bool fields = kind == MetaWriteKind::kPut || kind == MetaWriteKind::kUpsert;
        if ((fields &&
             (!locations || !properties || locations->size() != keys.size() || properties->size() != keys.size())) ||
            (kind == MetaWriteKind::kDeleteLocations && (!ids || ids->size() != keys.size())) ||
            (kind != MetaWriteKind::kPut && kind != MetaWriteKind::kUpsert && kind != MetaWriteKind::kDelete &&
             kind != MetaWriteKind::kDeleteLocations)) {
            return EC_BADARGS;
        }
        auto job = std::make_shared<Impl::Job>();
        job->kind = kind;
        job->entries.resize(keys.size());
        job->enabled.assign(keys.size(), false);
        job->results.assign(keys.size(), EC_ERROR);
        job->bytes = sizeof(Impl::Job) + 128 + job->entries.capacity() * sizeof(Impl::Entry) +
                     job->results.capacity() * sizeof(ErrorCode) + keys.size();
        auto &state = *impl_->state;
        for (size_t i = 0; i < keys.size(); ++i) {
            auto &entry = job->entries[i];
            entry.key = DiskKey(keys[i]);
            if (fields) {
                auto encoded = impl_->codec.SerializeToFieldMap((*locations)[i], (*properties)[i]);
                const bool valid = kind == MetaWriteKind::kPut
                                       ? rocks_meta_detail::EncodeFields(encoded, &entry.payload)
                                       : rocks_meta_detail::EncodeDelta(encoded, {}, &entry.payload);
                if (!valid) {
                    return EC_ERROR;
                }
            } else if (kind == MetaWriteKind::kDeleteLocations) {
                std::vector<std::string> erased;
                erased.reserve((*ids)[i].size());
                for (const auto &id : (*ids)[i]) {
                    erased.push_back(PROPERTY_LOCATION_PREFIX + id);
                }
                if (!rocks_meta_detail::EncodeDelta({}, erased, &entry.payload)) {
                    return EC_ERROR;
                }
            }
            const auto bytes = entry.key.capacity() + entry.payload.capacity() + 2;
            if (job->bytes > state.queue_bytes || bytes > state.queue_bytes - job->bytes) {
                return impl_->ReserveDroppedWrite(kind, keys.size(), job->bytes + bytes, allow_drop, *out);
            }
            job->bytes += bytes;
        }
        return impl_->ReserveJob(job, *out, allow_drop);
    } catch (...) {
        return EC_ERROR;
    }
}

std::vector<ErrorCode> MetaRocksBackend::Submit(MetaWriteKind kind,
                                                RequestContext *,
                                                const KeyVector &keys,
                                                const CacheLocationMapVector *locations,
                                                const PropertyMapVector *properties,
                                                const LocationIdsPerKey *ids,
                                                const std::vector<ErrorCode> *previous) noexcept {
    try {
        std::vector<ErrorCode> gate = previous ? *previous : std::vector<ErrorCode>(keys.size(), EC_OK);
        if (gate.size() != keys.size()) {
            return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
        }
        if (!previous && (kind == MetaWriteKind::kDelete || kind == MetaWriteKind::kDeleteLocations)) {
            if (const auto error = impl_->WaitForPendingWrites(); error != EC_OK) {
                return std::vector<ErrorCode>(keys.size(), error);
            }
            for (size_t i = 0; i < keys.size(); ++i) {
                if (kind == MetaWriteKind::kDeleteLocations && ids && ids->size() == keys.size() && (*ids)[i].empty()) {
                    continue;
                }
                FieldMap fields;
                gate[i] = impl_->Read(DiskKey(keys[i]), fields);
            }
        }
        std::unique_ptr<MetaWriteReservation> reservation;
        const auto error = ReserveWriteImpl(kind, keys, locations, properties, ids, &reservation, false);
        if (error != EC_OK) {
            return std::vector<ErrorCode>(keys.size(), error);
        }
        return reservation->Publish(gate);
    } catch (...) {
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
}

std::vector<ErrorCode> MetaRocksBackend::Put(RequestContext *request_context,
                                             const KeyVector &keys,
                                             const CacheLocationMapVector &locations,
                                             const PropertyMapVector &properties) noexcept {
    return Submit(MetaWriteKind::kPut, request_context, keys, &locations, &properties, nullptr, nullptr);
}

std::vector<ErrorCode> MetaRocksBackend::Put(RequestContext *request_context,
                                             const KeyVector &keys,
                                             const CacheLocationMapVector &locations,
                                             const PropertyMapVector &properties,
                                             const std::vector<ErrorCode> &previous_error_codes) noexcept {
    return Submit(MetaWriteKind::kPut, request_context, keys, &locations, &properties, nullptr, &previous_error_codes);
}

std::vector<ErrorCode> MetaRocksBackend::Upsert(RequestContext *request_context,
                                                const KeyVector &keys,
                                                const CacheLocationMapVector &locations,
                                                const PropertyMapVector &properties) noexcept {
    return Submit(MetaWriteKind::kUpsert, request_context, keys, &locations, &properties, nullptr, nullptr);
}

std::vector<ErrorCode> MetaRocksBackend::Upsert(RequestContext *request_context,
                                                const KeyVector &keys,
                                                const CacheLocationMapVector &locations,
                                                const PropertyMapVector &properties,
                                                const std::vector<ErrorCode> &previous_error_codes) noexcept {
    return Submit(
        MetaWriteKind::kUpsert, request_context, keys, &locations, &properties, nullptr, &previous_error_codes);
}

std::vector<ErrorCode> MetaRocksBackend::ForceUpsert(RequestContext *request_context,
                                                     const KeyVector &keys,
                                                     const CacheLocationMapVector &locations,
                                                     const PropertyMapVector &properties) noexcept {
    return Upsert(request_context, keys, locations, properties);
}

std::vector<ErrorCode> MetaRocksBackend::Delete(RequestContext *request_context, const KeyVector &keys) noexcept {
    return Submit(MetaWriteKind::kDelete, request_context, keys, nullptr, nullptr, nullptr, nullptr);
}

std::vector<ErrorCode> MetaRocksBackend::Delete(RequestContext *request_context,
                                                const KeyVector &keys,
                                                const std::vector<ErrorCode> &previous_error_codes) noexcept {
    return Submit(MetaWriteKind::kDelete, request_context, keys, nullptr, nullptr, nullptr, &previous_error_codes);
}

std::vector<ErrorCode> MetaRocksBackend::ForceDelete(RequestContext *request_context, const KeyVector &keys) noexcept {
    return Delete(request_context, keys);
}

std::vector<ErrorCode> MetaRocksBackend::DeleteLocations(RequestContext *request_context,
                                                         const KeyVector &keys,
                                                         const LocationIdsPerKey &location_ids) noexcept {
    return Submit(MetaWriteKind::kDeleteLocations, request_context, keys, nullptr, nullptr, &location_ids, nullptr);
}

std::vector<ErrorCode> MetaRocksBackend::DeleteLocations(RequestContext *request_context,
                                                         const KeyVector &keys,
                                                         const LocationIdsPerKey &location_ids,
                                                         const std::vector<ErrorCode> &previous_error_codes) noexcept {
    return Submit(
        MetaWriteKind::kDeleteLocations, request_context, keys, nullptr, nullptr, &location_ids, &previous_error_codes);
}

bool MetaRocksBackend::Sync(const KeyVector &) noexcept { return SyncAll(); }

bool MetaRocksBackend::SyncAll() noexcept {
    if (impl_->WaitForPendingWrites() != EC_OK) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    return impl_->state->Health() == EC_OK && !impl_->state->backup_incomplete;
}

void MetaRocksBackend::SetBeforeWriteHookForTesting(std::function<ErrorCode()> hook) {
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    impl_->state->before_write = std::move(hook);
}

MetaStorageBackend::AsyncWriteStats MetaRocksBackend::GetAsyncWriteStats() noexcept {
    if (impl_->state->pid != getpid()) {
        return {};
    }
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    auto stats = impl_->state->stats;
    stats.max_async_queue_size = impl_->state->queued_keys;
    stats.avg_async_queue_size = stats.max_async_queue_size;
    impl_->state->stats = {};
    return stats;
}

std::vector<ErrorCode> MetaRocksBackend::Get(RequestContext *,
                                             const KeyVector &keys,
                                             CacheLocationMapVector &locations,
                                             PropertyMapVector &properties) noexcept {
    try {
        locations.assign(keys.size(), {});
        properties.assign(keys.size(), {});
        if (const auto error = impl_->WaitForPendingWrites(); error != EC_OK) {
            return std::vector<ErrorCode>(keys.size(), error);
        }
        std::vector<ErrorCode> results(keys.size(), EC_OK);
        for (size_t i = 0; i < keys.size(); ++i) {
            FieldMap fields;
            results[i] = impl_->Read(DiskKey(keys[i]), fields);
            if (results[i] == EC_OK) {
                results[i] =
                    impl_->codec.DeserializeFieldMap(fields, locations[i], &properties[i], &impl_->ids, &impl_->names);
                if (results[i] != EC_OK) {
                    locations[i].clear();
                    properties[i].clear();
                    impl_->ReportReadError(results[i]);
                }
            }
        }
        return results;
    } catch (...) {
        locations.clear();
        properties.clear();
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
}

std::vector<ErrorCode> MetaRocksBackend::GetLocations(RequestContext *context,
                                                      const KeyVector &keys,
                                                      CacheLocationMapVector &locations) noexcept {
    PropertyMapVector ignored;
    return Get(context, keys, locations, ignored);
}
std::vector<std::vector<ErrorCode>> MetaRocksBackend::GetLocations(RequestContext *,
                                                                   const KeyVector &keys,
                                                                   const LocationIdsPerKey &ids,
                                                                   LocationsPerKey &locations) noexcept {
    try {
        locations.clear();
        locations.resize(keys.size());
        std::vector<std::vector<ErrorCode>> results(keys.size());
        if (ids.size() != keys.size()) {
            for (auto &row : results) {
                row.assign(1, EC_BADARGS);
            }
            return results;
        }
        const auto failure = impl_->WaitForPendingWrites();
        for (size_t i = 0; i < keys.size(); ++i) {
            locations[i].resize(ids[i].size());
            results[i].assign(ids[i].size(), failure);
            FieldMap fields;
            const auto status = failure == EC_OK ? impl_->Read(DiskKey(keys[i]), fields) : failure;
            for (size_t j = 0; j < ids[i].size(); ++j) {
                if (status != EC_OK) {
                    results[i][j] = status;
                    continue;
                }
                const auto field = fields.find(PROPERTY_LOCATION_PREFIX + ids[i][j]);
                if (field == fields.end() || field->second.empty()) {
                    results[i][j] = EC_NOENT;
                    continue;
                }
                auto location = std::make_shared<CacheLocation>();
                if (!impl_->codec.DeserializeLocation(
                        ids[i][j], field->second, &impl_->ids, &impl_->names, *location)) {
                    results[i][j] = EC_CORRUPTION;
                    impl_->ReportReadError(EC_CORRUPTION);
                    continue;
                }
                locations[i][j] = std::move(location);
                results[i][j] = EC_OK;
            }
        }
        return results;
    } catch (...) {
        return std::vector<std::vector<ErrorCode>>(keys.size(), std::vector<ErrorCode>{EC_ERROR});
    }
}
std::vector<ErrorCode>
MetaRocksBackend::GetLocationIds(RequestContext *, const KeyVector &keys, LocationIdsPerKey &ids) noexcept {
    try {
        ids.assign(keys.size(), {});
        if (const auto error = impl_->WaitForPendingWrites(); error != EC_OK) {
            return std::vector<ErrorCode>(keys.size(), error);
        }
        std::vector<ErrorCode> results(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            FieldMap fields;
            results[i] = impl_->Read(DiskKey(keys[i]), fields);
            if (results[i] == EC_OK) {
                ExtractLocationIds(fields, ids[i]);
            }
        }
        return results;
    } catch (...) {
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
}

std::vector<ErrorCode> MetaRocksBackend::GetProperties(RequestContext *,
                                                       const KeyVector &keys,
                                                       const std::vector<std::string> &names,
                                                       PropertyMapVector &properties) noexcept {
    try {
        properties.assign(keys.size(), {});
        if (names.empty()) {
            return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
        }
        if (const auto error = impl_->WaitForPendingWrites(); error != EC_OK) {
            return std::vector<ErrorCode>(keys.size(), error);
        }
        std::vector<ErrorCode> results(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            FieldMap fields;
            results[i] = impl_->Read(DiskKey(keys[i]), fields);
            if (results[i] == EC_OK) {
                for (const auto &name : names) {
                    const auto field = fields.find(name);
                    if (field != fields.end() && !field->second.empty()) {
                        properties[i].insert(*field);
                    }
                }
                // Match Redis HMGET. Full Get still preserves empty values.
                if (properties[i].empty()) {
                    results[i] = EC_NOENT;
                }
            }
        }
        return results;
    } catch (...) {
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
}
std::vector<ErrorCode>
MetaRocksBackend::Exists(RequestContext *, const KeyVector &keys, std::vector<bool> &exists) noexcept {
    try {
        exists.assign(keys.size(), false);
        if (const auto error = impl_->WaitForPendingWrites(); error != EC_OK) {
            return std::vector<ErrorCode>(keys.size(), error);
        }
        std::vector<ErrorCode> results(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            FieldMap fields;
            const auto status = impl_->Read(DiskKey(keys[i]), fields);
            exists[i] = status == EC_OK;
            results[i] = status == EC_NOENT ? EC_OK : status;
        }
        return results;
    } catch (...) {
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
}
std::vector<ErrorCode>
MetaRocksBackend::ExistsLocation(RequestContext *, const KeyVector &keys, std::vector<bool> &exists) noexcept {
    try {
        exists.assign(keys.size(), false);
        if (const auto error = impl_->WaitForPendingWrites(); error != EC_OK) {
            return std::vector<ErrorCode>(keys.size(), error);
        }
        std::vector<ErrorCode> results(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            FieldMap fields;
            results[i] = impl_->Read(DiskKey(keys[i]), fields);
            if (results[i] == EC_OK) {
                for (const auto &[name, value] : fields) {
                    (void)value;
                    if (name.compare(0, PROPERTY_LOCATION_PREFIX.size(), PROPERTY_LOCATION_PREFIX) == 0) {
                        exists[i] = true;
                        break;
                    }
                }
            }
        }
        return results;
    } catch (...) {
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
}

ErrorCode MetaRocksBackend::ListKeys(
    RequestContext *, const std::string &cursor, int64_t limit, std::string &next, KeyVector &keys) noexcept {
    try {
        keys.clear();
        next = SCAN_BASE_CURSOR;
        std::string start;
        if (limit <= 0 || (cursor != SCAN_BASE_CURSOR && !Unhex(cursor, start))) {
            return EC_BADARGS;
        }
        if (const auto error = impl_->WaitForPendingWrites(); error != EC_OK) {
            return error;
        }
        std::shared_lock<std::shared_mutex> lifecycle_lock(impl_->lifecycle_mutex);
        rocksdb::DB *database = nullptr;
        {
            std::lock_guard<std::mutex> lock(impl_->state->mutex);
            const auto health = impl_->state->Health();
            if (health != EC_OK) {
                return health;
            }
            database = impl_->state->database.get();
        }
        std::unique_ptr<rocksdb::Iterator> iterator(database->NewIterator(rocksdb::ReadOptions{}));
        iterator->Seek(start.empty() ? rocksdb::Slice("K") : rocksdb::Slice(start));
        if (!start.empty() && iterator->Valid() && iterator->key().ToStringView() == start) {
            iterator->Next();
        }
        std::string last;
        while (iterator->Valid() && iterator->key().starts_with("K")) {
            KeyType key = 0;
            FieldMap fields;
            if (!DecodeKey(iterator->key().ToStringView(), key) ||
                !rocks_meta_detail::DecodeFields(iterator->value().ToStringView(), &fields)) {
                impl_->ReportReadError(EC_CORRUPTION);
                keys.clear();
                return EC_CORRUPTION;
            }
            last = iterator->key().ToString();
            iterator->Next();
            if (!fields.empty()) {
                keys.push_back(key);
                if (keys.size() == static_cast<uint64_t>(limit)) {
                    break;
                }
            }
        }
        if (!iterator->status().ok()) {
            keys.clear();
            const auto error = StatusCode(iterator->status());
            impl_->ReportReadError(error);
            return error;
        }
        if (iterator->Valid() && iterator->key().starts_with("K")) {
            next = Hex(last);
        }
        return EC_OK;
    } catch (...) {
        keys.clear();
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::ScanLocationsForMaintenance(RequestContext *context,
                                                        const std::string &cursor,
                                                        int64_t limit,
                                                        MaintenanceScanBatch &out) noexcept {
    try {
        MaintenanceScanBatch batch;
        const auto error = ListKeys(context, cursor, limit, batch.next_cursor, batch.keys);
        if (error != EC_OK) {
            out.Clear();
            return error;
        }
        batch.location_results = GetLocations(context, batch.keys, batch.locations);
        if (batch.location_results.size() != batch.keys.size() || batch.locations.size() != batch.keys.size()) {
            out.Clear();
            return EC_ERROR;
        }
        out = std::move(batch);
        return EC_OK;
    } catch (...) {
        out.Clear();
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::RandomSample(RequestContext *context, int64_t count, KeyVector &keys) noexcept {
    try {
        keys.clear();
        if (count < 0) {
            return EC_BADARGS;
        }
        if (!count) {
            return EC_OK;
        }
        std::mt19937_64 random(std::random_device{}());
        uint64_t seen = 0;
        std::string cursor = SCAN_BASE_CURSOR;
        do {
            KeyVector batch;
            std::string next;
            const auto error = ListKeys(context, cursor, 1024, next, batch);
            if (error != EC_OK) {
                keys.clear();
                return error;
            }
            for (const auto key : batch) {
                ++seen;
                if (keys.size() < static_cast<uint64_t>(count)) {
                    keys.push_back(key);
                } else {
                    const auto index = std::uniform_int_distribution<uint64_t>(0, seen - 1)(random);
                    if (index < keys.size()) {
                        keys[index] = key;
                    }
                }
            }
            cursor = std::move(next);
        } while (cursor != SCAN_BASE_CURSOR);
        return EC_OK;
    } catch (...) {
        keys.clear();
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::SampleReclaimKeys(RequestContext *context, int64_t count, KeyVector &keys) noexcept {
    return RandomSample(context, count, keys);
}

ErrorCode MetaRocksBackend::SampleReclaimCandidates(RequestContext *context,
                                                    int64_t count,
                                                    ReclaimCandidateVector &candidates,
                                                    bool strict) noexcept {
    try {
        candidates.clear();
        KeyVector keys;
        const auto error = RandomSample(context, count, keys);
        if (error != EC_OK) {
            return error;
        }
        PropertyMapVector properties;
        const auto results = GetProperties(context, keys, {PROPERTY_LRU_TIME}, properties);
        if (results.size() != keys.size() || properties.size() != keys.size()) {
            return EC_ERROR;
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            if (results[i] != EC_OK && results[i] != EC_NOENT && strict) {
                candidates.clear();
                return results[i];
            }
            int64_t timestamp = 0;
            const auto field = properties[i].find(PROPERTY_LRU_TIME);
            if (field != properties[i].end()) {
                const auto &text = field->second;
                const auto parsed = std::from_chars(text.data(), text.data() + text.size(), timestamp);
                if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
                    timestamp = 0;
                }
            }
            candidates.push_back({keys[i], timestamp});
        }
        return EC_OK;
    } catch (...) {
        candidates.clear();
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::SubmitMetadata(const FieldMap *fields) noexcept {
    if (impl_->state->pid != getpid()) {
        return EC_ERROR;
    }
    try {
        auto job = std::make_shared<Impl::Job>();
        job->kind = fields && !fields->empty() ? MetaWriteKind::kPut : MetaWriteKind::kDelete;
        job->entries.resize(1);
        job->entries[0].key = kMetadataKey;
        if (fields && !fields->empty() && !rocks_meta_detail::EncodeFields(*fields, &job->entries[0].payload)) {
            return EC_ERROR;
        }
        job->enabled.assign(1, false);
        job->results.assign(1, EC_ERROR);
        job->bytes = sizeof(Impl::Job) + sizeof(Impl::Entry) + 256 + job->entries[0].payload.capacity();
        std::unique_ptr<MetaWriteReservation> reservation;
        const auto error = impl_->ReserveJob(job, reservation);
        if (error != EC_OK) {
            return error;
        }
        const auto result = reservation->Publish({EC_OK});
        return result.size() == 1 ? result[0] : EC_ERROR;
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::PutMetaData(const FieldMap &fields) noexcept { return SubmitMetadata(&fields); }

ErrorCode MetaRocksBackend::DeleteMetaData() noexcept { return SubmitMetadata(nullptr); }

ErrorCode MetaRocksBackend::GetMetaData(FieldMap &fields) noexcept {
    try {
        fields.clear();
        if (const auto error = impl_->WaitForPendingWrites(); error != EC_OK) {
            return error;
        }
        return impl_->Read(kMetadataKey, fields);
    } catch (...) {
        fields.clear();
        return EC_ERROR;
    }
}
} // namespace kv_cache_manager
