#include "src/master/meta/meta_rocks_backend.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <mutex>
#include <openssl/sha.h>
#include <random>
#include <rocksdb/db.h>
#include <rocksdb/env.h>
#include <rocksdb/options.h>
#include <rocksdb/perf_context.h>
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
constexpr char kMultiQueueFormatVersion[] = "kvcm-fieldmap-v2";
constexpr char kQueueCountKey[] = "Q";
constexpr uint64_t kMaxQueueCount = 2048;
constexpr uint64_t kDefaultQueueKeys = 102400;
constexpr uint64_t kDefaultSyncTimeoutMs = 30000;
constexpr uint64_t kMaxBatchJobs = 64;
constexpr uint64_t kDefaultMaxBatchKeys = 204800;
constexpr uint64_t kMaxBatchBytes = 16u << 20;
constexpr auto kDropWarningInterval = std::chrono::seconds(30);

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
std::string InstanceDirectory(std::string_view instance) {
    // Preserve existing names that fit a 255-byte filesystem component.
    if (instance.size() <= 123) {
        return "instance-" + Hex(instance);
    }
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char *>(instance.data()), instance.size(), digest);
    return "instance-sha256-" + Hex(std::string_view(reinterpret_cast<const char *>(digest), sizeof(digest)));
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
    struct State;
    struct Runtime {
        std::unique_ptr<rocksdb::DB> database;
        std::shared_mutex lifecycle_mutex;
        std::vector<std::weak_ptr<State>> lanes;
        std::string instance;
        std::atomic<ErrorCode> failure{EC_OK};
        std::atomic<bool> opened{false};
        std::atomic<bool> closing{false};
        std::atomic<int64_t> dropped_keys_sample{0};
        std::mutex drop_mutex;
        uint64_t dropped_keys_total = 0;
        Clock::time_point last_drop_warning;
        uint64_t timeout_ms = kDefaultSyncTimeoutMs;
        uint64_t max_batch_keys = kDefaultMaxBatchKeys;
        bool asynchronous = true;
        bool memory_primary = false;
        const pid_t pid = getpid();

        ErrorCode Health() const {
            if (pid != getpid() || !opened.load() || closing.load()) {
                return EC_ERROR;
            }
            return failure.load();
        }
        void Fail(ErrorCode error) {
            auto expected = EC_OK;
            failure.compare_exchange_strong(expected, error == EC_OK ? EC_IO_ERROR : error);
        }
        void NotifyAll();
    };
    struct Entry {
        std::string key;
        std::string payload;
    };
    struct Job {
        WriteKind kind = WriteKind::kPut;
        std::vector<Entry> entries;
        uint64_t sequence = 0;
        uint64_t bytes = 0;
        bool completed = false;
        ErrorCode result = EC_OK;
        uint64_t KeyCount() const { return std::max<uint64_t>(entries.size(), 1); }
    };
    struct State {
        explicit State(std::shared_ptr<Runtime> shared) : runtime(std::move(shared)) {}
        std::shared_ptr<Runtime> runtime;
        mutable std::mutex mutex;
        std::condition_variable changed;
        std::deque<std::shared_ptr<Job>> queue;
        std::vector<std::shared_ptr<Job>> batch_jobs;
        std::thread writer;
        size_t queue_index = 0;
        std::string sequence_key;
        uint64_t accepted = 0;
        uint64_t durable = 0;
        uint64_t queued_bytes = 0;
        uint64_t queued_keys = 0;
        uint64_t queue_keys = kDefaultQueueKeys;
        AsyncWriteStats stats;
        uint64_t flush_count = 0;
        uint64_t flush_time_us = 0;
        std::function<ErrorCode()> before_write;

        ErrorCode WaitForSequence(uint64_t target,
                                  std::unique_lock<std::mutex> &lock,
                                  Clock::time_point deadline = Clock::time_point::max()) {
            const auto completed = [&] {
                return durable >= target || runtime->failure.load() != EC_OK || !runtime->opened.load();
            };
            if (deadline == Clock::time_point::max()) {
                changed.wait(lock, completed);
            } else if (!changed.wait_until(lock, deadline, completed)) {
                return EC_TIMEOUT;
            }
            const auto failure = runtime->failure.load();
            if (failure != EC_OK) {
                return failure;
            }
            return durable >= target ? EC_OK : EC_ERROR;
        }
        ErrorCode WaitForJob(const std::shared_ptr<Job> &job, std::unique_lock<std::mutex> &lock) {
            changed.wait(lock, [&] { return job->completed || !runtime->opened.load(); });
            return job->completed ? job->result : EC_ERROR;
        }
        ErrorCode WriteBatch(const std::function<ErrorCode()> &hook) {
            rocksdb::WriteBatch batch;
            for (const auto &job : batch_jobs) {
                for (const auto &entry : job->entries) {
                    rocksdb::Status status;
                    switch (job->kind) {
                    case WriteKind::kPut:
                        status = batch.Put(entry.key, entry.payload);
                        break;
                    case WriteKind::kDelete:
                        status = batch.Delete(entry.key);
                        break;
                    case WriteKind::kUpsert:
                    case WriteKind::kDeleteLocations:
                        status = batch.Merge(entry.key, entry.payload);
                        break;
                    }
                    if (!status.ok()) {
                        return StatusCode(status);
                    }
                }
            }
            const auto status = batch.Put(sequence_key, std::to_string(batch_jobs.back()->sequence));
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
            return StatusCode(runtime->database->Write(options, &batch));
        }
        void Run() noexcept {
            for (;;) {
                batch_jobs.clear();
                std::function<ErrorCode()> hook;
                ErrorCode error = EC_OK;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    changed.wait(lock, [&] { return runtime->closing.load() || !queue.empty(); });
                    if (queue.empty()) {
                        break;
                    }
                    uint64_t keys = 0, bytes = 0;
                    for (const auto &job : queue) {
                        if (batch_jobs.size() == kMaxBatchJobs) {
                            break;
                        }
                        // An admitted job progresses even if it exceeds a batch limit alone.
                        if (!batch_jobs.empty() &&
                            (keys >= runtime->max_batch_keys || job->entries.size() > runtime->max_batch_keys - keys ||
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
                        runtime->Fail(EC_ERROR);
                    }
                    error = runtime->failure.load();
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
                        runtime->Fail(error);
                        ++stats.pipeline_error_count;
                    } else {
                        durable = batch_jobs.back()->sequence;
                        for (const auto &job : batch_jobs) {
                            stats.flush_key_count += job->entries.size();
                        }
                    }
                    for (const auto &job : batch_jobs) {
                        job->result = error;
                        job->completed = true;
                        queued_bytes -= job->bytes;
                        queued_keys -= job->KeyCount();
                        queue.pop_front();
                    }
                    ++flush_count;
                    flush_time_us +=
                        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - begin).count();
                    changed.notify_all();
                }
                if (error != EC_OK) {
                    runtime->NotifyAll();
                }
            }
        }
    };
    explicit Impl(RedisLocationCodec value) : codec(std::move(value)), state(std::make_shared<Runtime>()) {}
    RedisLocationCodec codec;
    LocationIdInterner ids;
    LocationSpecNameInterner names;
    std::shared_ptr<Runtime> state;
    std::vector<std::shared_ptr<State>> lanes;
    std::string path;
    bool initialized = false;

    size_t QueueIndex(KeyType key) const { return HashKey(key) % lanes.size(); }
    static std::string SequenceKey(size_t queue) { return "S/" + std::to_string(queue); }
    static bool DecodeSequence(std::string_view text, uint64_t &sequence) {
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), sequence);
        return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
    }
    ErrorCode OpenDatabase(std::unique_ptr<rocksdb::DB> &database, std::vector<uint64_t> &sequences) {
        if (std::filesystem::is_symlink(path)) {
            return EC_BADARGS;
        }
        std::filesystem::create_directories(std::filesystem::path(path).parent_path());
        // Complete both default Env and thread-pool joiner initialization before
        // another instance constructs Options. Concurrent first use in RocksDB
        // 9.10 can register their destructors in the wrong order under ASAN.
        static std::once_flag initialize_environment;
        std::call_once(initialize_environment, [] {
            // Older C++ runtimes must retain their TLS cleanup key until the
            // shared background pools have joined during process shutdown.
            (void)rocksdb::get_perf_context();
            (void)rocksdb::Env::Default();
        });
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
        sequences.assign(lanes.size(), 0);
        std::string format, stored_instance, text;
        status = database->Get(rocksdb::ReadOptions{}, kFormatKey, &format);
        const bool fresh = status.IsNotFound();
        bool legacy = false;
        uint64_t stored_count = 0;
        if (fresh) {
            std::unique_ptr<rocksdb::Iterator> iterator(database->NewIterator(rocksdb::ReadOptions{}));
            iterator->SeekToFirst();
            if (!iterator->status().ok()) {
                return StatusCode(iterator->status());
            }
            if (iterator->Valid()) {
                return EC_CORRUPTION;
            }
        } else {
            if (!status.ok()) {
                return StatusCode(status);
            }
            legacy = format == kFormatVersion;
            if (!legacy && format != kMultiQueueFormatVersion) {
                return EC_CORRUPTION;
            }
            status = database->Get(rocksdb::ReadOptions{}, kInstanceKey, &stored_instance);
            if (!status.ok()) {
                return status.IsNotFound() ? EC_CORRUPTION : StatusCode(status);
            }
            if (stored_instance != state->instance) {
                return EC_BADARGS;
            }
            if (legacy) {
                status = database->Get(rocksdb::ReadOptions{}, kSequenceKey, &text);
                uint64_t sequence = 0;
                if (!status.ok() || !DecodeSequence(text, sequence)) {
                    return status.ok() || status.IsNotFound() ? EC_CORRUPTION : StatusCode(status);
                }
                if (lanes.size() == 1) {
                    lanes[0]->sequence_key = kSequenceKey;
                    sequences[0] = sequence;
                    return EC_OK;
                }
            } else {
                status = database->Get(rocksdb::ReadOptions{}, kQueueCountKey, &text);
                if (!status.ok() || !DecodeSequence(text, stored_count) || stored_count == 0 ||
                    stored_count > kMaxQueueCount) {
                    return status.ok() || status.IsNotFound() ? EC_CORRUPTION : StatusCode(status);
                }
                for (size_t i = 0; i < stored_count; ++i) {
                    status = database->Get(rocksdb::ReadOptions{}, SequenceKey(i), &text);
                    uint64_t sequence = 0;
                    if (!status.ok() || !DecodeSequence(text, sequence)) {
                        return status.ok() || status.IsNotFound() ? EC_CORRUPTION : StatusCode(status);
                    }
                    if (i < sequences.size()) {
                        sequences[i] = sequence;
                    }
                }
                if (stored_count == lanes.size()) {
                    for (size_t i = 0; i < lanes.size(); ++i) {
                        lanes[i]->sequence_key = SequenceKey(i);
                    }
                    return EC_OK;
                }
            }
        }
        const bool single = fresh && lanes.size() == 1;
        rocksdb::WriteBatch header;
        status = header.Put(kFormatKey, single ? kFormatVersion : kMultiQueueFormatVersion);
        if (status.ok()) {
            status = header.Put(kInstanceKey, state->instance);
        }
        if (status.ok() && single) {
            status = header.Put(kSequenceKey, "0");
            lanes[0]->sequence_key = kSequenceKey;
        } else if (status.ok()) {
            status = header.Put(kQueueCountKey, std::to_string(lanes.size()));
            if (status.ok() && legacy) {
                status = header.Delete(kSequenceKey);
            }
            for (size_t i = 0; status.ok() && i < stored_count; ++i) {
                status = header.Delete(SequenceKey(i));
            }
            for (size_t i = 0; status.ok() && i < lanes.size(); ++i) {
                lanes[i]->sequence_key = SequenceKey(i);
                sequences[i] = 0;
                status = header.Put(lanes[i]->sequence_key, "0");
            }
        }
        if (!status.ok()) {
            return StatusCode(status);
        }
        // Open holds the DB lock, and all previous WAL writes have recovered.
        // Queue counters can be reset atomically without repartitioning records.
        rocksdb::WriteOptions write;
        write.sync = true;
        return StatusCode(database->Write(write, &header));
    }
    ErrorCode Enqueue(const std::shared_ptr<State> &lane, const std::shared_ptr<Job> &job, bool force) {
        std::lock_guard<std::mutex> lock(lane->mutex);
        if (const auto health = state->Health(); health != EC_OK) {
            return health;
        }
        if (!force && (job->KeyCount() > lane->queue_keys || lane->queued_keys > lane->queue_keys - job->KeyCount())) {
            return EC_OUT_OF_LIMIT;
        }
        if (lane->accepted == std::numeric_limits<uint64_t>::max()) {
            return EC_OUT_OF_RANGE;
        }
        lane->queue.push_back(job);
        job->sequence = lane->accepted + 1;
        lane->accepted = job->sequence;
        lane->queued_bytes += job->bytes;
        lane->queued_keys += job->KeyCount();
        lane->changed.notify_all();
        return EC_OK;
    }
    void RecordDropped(const std::shared_ptr<State> &lane, WriteKind kind, size_t count, uint64_t incoming_bytes) {
        state->dropped_keys_sample.fetch_add(count);
        size_t jobs;
        uint64_t queued_keys, queued_bytes;
        {
            std::lock_guard<std::mutex> lock(lane->mutex);
            jobs = lane->queue.size();
            queued_keys = lane->queued_keys;
            queued_bytes = lane->queued_bytes;
        }
        uint64_t total;
        {
            std::lock_guard<std::mutex> lock(state->drop_mutex);
            state->dropped_keys_total += count;
            const auto now = Clock::now();
            if (state->last_drop_warning != Clock::time_point{} &&
                now - state->last_drop_warning < kDropWarningInterval) {
                return;
            }
            state->last_drop_warning = now;
            total = state->dropped_keys_total;
        }
        const char *operation = kind == WriteKind::kPut      ? "put"
                                : kind == WriteKind::kUpsert ? "upsert"
                                : kind == WriteKind::kDelete ? "delete"
                                                             : "delete_locations";
        KVCM_LOG_WARN("rocksdb persistence backup dropped, instance[%s] op[%s] dropped_keys[%zu] "
                      "dropped_keys_total[%llu] queue_index[%zu] queue_jobs[%zu] queue_keys[%llu/%llu] "
                      "queue_bytes[%llu] incoming_bytes[%llu] warn_interval_s[30]",
                      state->instance.c_str(),
                      operation,
                      count,
                      static_cast<unsigned long long>(total),
                      lane->queue_index,
                      jobs,
                      static_cast<unsigned long long>(queued_keys),
                      static_cast<unsigned long long>(lane->queue_keys),
                      static_cast<unsigned long long>(queued_bytes),
                      static_cast<unsigned long long>(incoming_bytes));
    }
    ErrorCode WaitForPendingWrites(bool timed = false) {
        if (state->pid != getpid()) {
            return EC_ERROR;
        }
        const auto deadline =
            timed ? Clock::now() + std::chrono::milliseconds(state->timeout_ms) : Clock::time_point::max();
        std::vector<uint64_t> targets;
        targets.reserve(lanes.size());
        for (const auto &lane : lanes) {
            std::lock_guard<std::mutex> lock(lane->mutex);
            targets.push_back(lane->accepted);
        }
        if (const auto health = state->Health(); health != EC_OK) {
            return health;
        }
        for (size_t i = 0; i < lanes.size(); ++i) {
            std::unique_lock<std::mutex> lock(lanes[i]->mutex);
            const auto error = lanes[i]->WaitForSequence(targets[i], lock, deadline);
            if (error != EC_OK) {
                return error;
            }
        }
        return state->Health();
    }
    void ReportReadError(ErrorCode error) {
        if (error == EC_CORRUPTION || error == EC_IO_ERROR) {
            state->Fail(error);
            state->NotifyAll();
        }
    }
    ErrorCode Read(std::string_view key, FieldMap &fields) {
        fields.clear();
        std::shared_lock<std::shared_mutex> lifecycle_lock(state->lifecycle_mutex);
        if (const auto health = state->Health(); health != EC_OK) {
            return health;
        }
        std::string encoded;
        const auto status =
            state->database->Get(rocksdb::ReadOptions{}, rocksdb::Slice(key.data(), key.size()), &encoded);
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

void MetaRocksBackend::Impl::Runtime::NotifyAll() {
    // Serialize with each waiter's predicate check. An atomic error plus a
    // notification alone can race the transition into condition_variable::wait.
    for (const auto &weak : lanes) {
        if (auto lane = weak.lock()) {
            std::lock_guard<std::mutex> lock(lane->mutex);
            lane->changed.notify_all();
        }
    }
}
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

size_t MetaRocksBackend::GetMemUsage() const noexcept {
    if (impl_->state->pid != getpid()) {
        return 0;
    }
    std::shared_lock<std::shared_mutex> lifecycle_lock(impl_->state->lifecycle_mutex);
    uint64_t bytes = 0;
    for (const auto &lane : impl_->lanes) {
        std::lock_guard<std::mutex> lock(lane->mutex);
        bytes += lane->queued_bytes;
    }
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
        const auto root = uri.GetPath();
        if (root.empty() || root.find('\0') != std::string::npos || !std::filesystem::path(root).is_absolute()) {
            return EC_BADARGS;
        }
        auto &runtime = *impl_->state;
        uint64_t queue_count = 1;
        uint64_t queue_keys = kDefaultQueueKeys;
        if (!PositiveParameter(uri, "async_queue_count", 1, queue_count) ||
            !PositiveParameter(uri, "async_max_size", kDefaultQueueKeys, queue_keys) ||
            !PositiveParameter(uri, "async_sync_timeout_ms", kDefaultSyncTimeoutMs, runtime.timeout_ms) ||
            !PositiveParameter(uri, "async_max_batch", kDefaultMaxBatchKeys, runtime.max_batch_keys) ||
            queue_count > kMaxQueueCount || runtime.timeout_ms > 3600000 || queue_keys > (uint64_t{1} << 32) ||
            runtime.max_batch_keys > (uint64_t{1} << 32)) {
            return EC_BADARGS;
        }
        if (!BooleanParameter(uri, "rocksdb_async", true, runtime.asynchronous)) {
            return EC_BADARGS;
        }
        runtime.memory_primary = config->GetMemoryPrimary();
        std::vector<std::shared_ptr<Impl::State>> lanes;
        std::vector<std::weak_ptr<Impl::State>> weak_lanes;
        lanes.reserve(queue_count);
        weak_lanes.reserve(queue_count);
        for (size_t i = 0; i < queue_count; ++i) {
            auto lane = std::make_shared<Impl::State>(impl_->state);
            lane->queue_index = i;
            lane->queue_keys = queue_keys;
            weak_lanes.emplace_back(lane);
            lanes.push_back(std::move(lane));
        }
        runtime.instance = instance;
        impl_->path = (std::filesystem::path(root).lexically_normal() / InstanceDirectory(instance)).string();
        runtime.lanes = std::move(weak_lanes);
        impl_->lanes = std::move(lanes);
        impl_->initialized = true;
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::Open() noexcept {
    auto &runtime = *impl_->state;
    if (runtime.pid != getpid()) {
        return EC_ERROR;
    }
    try {
        std::unique_lock<std::shared_mutex> lifecycle_lock(runtime.lifecycle_mutex);
        if (!impl_->initialized || runtime.opened.load() || runtime.failure.load() != EC_OK) {
            return EC_ERROR;
        }
        std::unique_ptr<rocksdb::DB> database;
        std::vector<uint64_t> sequences;
        const auto error = impl_->OpenDatabase(database, sequences);
        if (error != EC_OK) {
            return error;
        }
        runtime.database = std::move(database);
        runtime.closing.store(false);
        try {
            for (size_t i = 0; i < impl_->lanes.size(); ++i) {
                auto &lane = impl_->lanes[i];
                {
                    std::lock_guard<std::mutex> lock(lane->mutex);
                    lane->accepted = sequences[i];
                    lane->durable = sequences[i];
                    lane->batch_jobs.reserve(kMaxBatchJobs);
                }
                lane->writer = std::thread([lane] { lane->Run(); });
            }
        } catch (...) {
            runtime.closing.store(true);
            runtime.NotifyAll();
            for (const auto &lane : impl_->lanes) {
                if (lane->writer.joinable()) {
                    lane->writer.join();
                }
            }
            runtime.database.reset();
            return EC_ERROR;
        }
        runtime.opened.store(true);
        return EC_OK;
    } catch (...) {
        return EC_IO_ERROR;
    }
}

ErrorCode MetaRocksBackend::Close() noexcept {
    auto &runtime = *impl_->state;
    if (runtime.pid != getpid()) {
        return EC_ERROR;
    }
    std::unique_lock<std::shared_mutex> lifecycle_lock(runtime.lifecycle_mutex);
    if (!runtime.opened.load()) {
        return runtime.failure.load();
    }
    // Each admission rechecks closing while holding its target lane locks.
    runtime.closing.store(true);
    runtime.NotifyAll();
    for (const auto &lane : impl_->lanes) {
        if (lane->writer.joinable()) {
            lane->writer.join();
        }
    }
    runtime.opened.store(false);
    runtime.database.reset();
    runtime.NotifyAll();
    return runtime.failure.load();
}

std::vector<ErrorCode> MetaRocksBackend::Submit(WriteKind kind,
                                                RequestContext *,
                                                const KeyVector &keys,
                                                const CacheLocationMapVector *locations,
                                                const PropertyMapVector *properties,
                                                const LocationIdsPerKey *ids,
                                                const std::vector<ErrorCode> *previous,
                                                bool force_enqueue) noexcept {
    try {
        const bool fields = kind == WriteKind::kPut || kind == WriteKind::kUpsert;
        const bool deleting = kind == WriteKind::kDelete || kind == WriteKind::kDeleteLocations;
        if ((previous && previous->size() != keys.size()) ||
            (fields &&
             (!locations || !properties || locations->size() != keys.size() || properties->size() != keys.size())) ||
            (kind == WriteKind::kDeleteLocations && (!ids || ids->size() != keys.size()))) {
            return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
        }
        auto results = previous ? *previous : std::vector<ErrorCode>(keys.size(), EC_OK);
        if (keys.empty()) {
            return results;
        }
        auto &runtime = *impl_->state;
        if (runtime.pid != getpid()) {
            return std::vector<ErrorCode>(keys.size(), EC_ERROR);
        }
        std::shared_lock<std::shared_mutex> lifecycle_lock(runtime.lifecycle_mutex);
        std::vector<std::vector<size_t>> queue_indices(impl_->lanes.size());
        const auto health = runtime.Health();
        for (size_t i = 0; i < keys.size(); ++i) {
            if (results[i] != EC_OK && !(deleting && results[i] == EC_NOENT)) {
                continue;
            }
            if (kind == WriteKind::kDeleteLocations && (*ids)[i].empty()) {
                continue;
            }
            if (health != EC_OK || impl_->lanes.empty()) {
                results[i] = health == EC_OK ? EC_ERROR : health;
            } else {
                queue_indices[impl_->QueueIndex(keys[i])].push_back(i);
            }
        }
        std::vector<std::shared_ptr<Impl::Job>> jobs(impl_->lanes.size());
        // Queue capacity is checked at enqueue time.
        for (size_t qi = 0; qi < queue_indices.size(); ++qi) {
            const auto &indices = queue_indices[qi];
            if (indices.empty()) {
                continue;
            }
            auto job = std::make_shared<Impl::Job>();
            job->kind = kind;
            job->entries.reserve(indices.size());
            job->bytes = sizeof(Impl::Job) + 128 + indices.size() * sizeof(Impl::Entry);
            ErrorCode error = EC_OK;
            for (const auto i : indices) {
                auto &entry = job->entries.emplace_back();
                entry.key = DiskKey(keys[i]);
                if (fields) {
                    const auto encoded = impl_->codec.SerializeToFieldMap((*locations)[i], (*properties)[i]);
                    const bool valid = kind == WriteKind::kPut
                                           ? rocks_meta_detail::EncodeFields(encoded, &entry.payload)
                                           : rocks_meta_detail::EncodeDelta(encoded, {}, &entry.payload);
                    if (!valid) {
                        error = EC_ERROR;
                        break;
                    }
                } else if (kind == WriteKind::kDeleteLocations) {
                    std::vector<std::string> erased;
                    erased.reserve((*ids)[i].size());
                    for (const auto &id : (*ids)[i]) {
                        erased.push_back(PROPERTY_LOCATION_PREFIX + id);
                    }
                    if (!rocks_meta_detail::EncodeDelta({}, erased, &entry.payload)) {
                        error = EC_ERROR;
                        break;
                    }
                }
                if (entry.key.size() > std::numeric_limits<uint32_t>::max() ||
                    entry.payload.size() > std::numeric_limits<uint32_t>::max()) {
                    error = EC_OUT_OF_RANGE;
                    break;
                }
                job->bytes += entry.key.capacity() + entry.payload.capacity() + 2;
            }
            if (error == EC_OK) {
                jobs[qi] = std::move(job);
            } else {
                for (const auto i : indices) {
                    results[i] = error;
                }
            }
        }
        const bool best_effort_backup = runtime.memory_primary && previous && !force_enqueue;
        for (size_t qi = 0; qi < jobs.size(); ++qi) {
            const auto &job = jobs[qi];
            if (!job) {
                continue;
            }
            ErrorCode error;
            try {
                error = impl_->Enqueue(impl_->lanes[qi], job, force_enqueue);
            } catch (...) {
                error = EC_ERROR;
            }
            if (error == EC_OUT_OF_LIMIT && best_effort_backup) {
                impl_->RecordDropped(impl_->lanes[qi], kind, job->entries.size(), job->bytes);
                error = EC_TIMEOUT;
            }
            for (const auto i : queue_indices[qi]) {
                results[i] = error;
            }
        }
        if (!runtime.asynchronous) {
            for (size_t qi = 0; qi < jobs.size(); ++qi) {
                const auto &job = jobs[qi];
                if (!job || job->sequence == 0) {
                    continue;
                }
                auto &lane = *impl_->lanes[qi];
                std::unique_lock<std::mutex> lock(lane.mutex);
                // A normal synchronous write must not return while its WAL can
                // still complete later. Only explicit Sync has a wait timeout.
                const auto error = lane.WaitForJob(job, lock);
                if (error != EC_OK) {
                    for (const auto i : queue_indices[qi]) {
                        results[i] = error;
                    }
                }
            }
        }
        return results;
    } catch (...) {
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
}

std::vector<ErrorCode> MetaRocksBackend::Put(RequestContext *request_context,
                                             const KeyVector &keys,
                                             const CacheLocationMapVector &locations,
                                             const PropertyMapVector &properties) noexcept {
    return Submit(WriteKind::kPut, request_context, keys, &locations, &properties, nullptr, nullptr);
}

std::vector<ErrorCode> MetaRocksBackend::Put(RequestContext *request_context,
                                             const KeyVector &keys,
                                             const CacheLocationMapVector &locations,
                                             const PropertyMapVector &properties,
                                             const std::vector<ErrorCode> &previous_error_codes) noexcept {
    return Submit(WriteKind::kPut, request_context, keys, &locations, &properties, nullptr, &previous_error_codes);
}

std::vector<ErrorCode> MetaRocksBackend::Upsert(RequestContext *request_context,
                                                const KeyVector &keys,
                                                const CacheLocationMapVector &locations,
                                                const PropertyMapVector &properties) noexcept {
    return Submit(WriteKind::kUpsert, request_context, keys, &locations, &properties, nullptr, nullptr);
}

std::vector<ErrorCode> MetaRocksBackend::Upsert(RequestContext *request_context,
                                                const KeyVector &keys,
                                                const CacheLocationMapVector &locations,
                                                const PropertyMapVector &properties,
                                                const std::vector<ErrorCode> &previous_error_codes) noexcept {
    return Submit(WriteKind::kUpsert, request_context, keys, &locations, &properties, nullptr, &previous_error_codes);
}

std::vector<ErrorCode> MetaRocksBackend::ForceUpsert(RequestContext *request_context,
                                                     const KeyVector &keys,
                                                     const CacheLocationMapVector &locations,
                                                     const PropertyMapVector &properties) noexcept {
    return Submit(WriteKind::kUpsert, request_context, keys, &locations, &properties, nullptr, nullptr, true);
}

std::vector<ErrorCode> MetaRocksBackend::Delete(RequestContext *request_context, const KeyVector &keys) noexcept {
    return Submit(WriteKind::kDelete, request_context, keys, nullptr, nullptr, nullptr, nullptr);
}

std::vector<ErrorCode> MetaRocksBackend::Delete(RequestContext *request_context,
                                                const KeyVector &keys,
                                                const std::vector<ErrorCode> &previous_error_codes) noexcept {
    return Submit(WriteKind::kDelete, request_context, keys, nullptr, nullptr, nullptr, &previous_error_codes);
}

std::vector<ErrorCode> MetaRocksBackend::ForceDelete(RequestContext *request_context, const KeyVector &keys) noexcept {
    return Submit(WriteKind::kDelete, request_context, keys, nullptr, nullptr, nullptr, nullptr, true);
}

std::vector<ErrorCode> MetaRocksBackend::DeleteLocations(RequestContext *request_context,
                                                         const KeyVector &keys,
                                                         const LocationIdsPerKey &location_ids) noexcept {
    return Submit(WriteKind::kDeleteLocations, request_context, keys, nullptr, nullptr, &location_ids, nullptr);
}

std::vector<ErrorCode> MetaRocksBackend::DeleteLocations(RequestContext *request_context,
                                                         const KeyVector &keys,
                                                         const LocationIdsPerKey &location_ids,
                                                         const std::vector<ErrorCode> &previous_error_codes) noexcept {
    return Submit(
        WriteKind::kDeleteLocations, request_context, keys, nullptr, nullptr, &location_ids, &previous_error_codes);
}

bool MetaRocksBackend::HasSyncPersistentWrites() const noexcept { return !impl_->state->asynchronous; }

bool MetaRocksBackend::Sync(const KeyVector &) noexcept { return SyncAll(); }

bool MetaRocksBackend::SyncAll() noexcept {
    try {
        return impl_->WaitForPendingWrites(true) == EC_OK;
    } catch (...) {
        return false;
    }
}

void MetaRocksBackend::SetBeforeWriteHookForTesting(std::function<ErrorCode()> hook) {
    if (impl_->state->pid != getpid()) {
        return;
    }
    for (const auto &lane : impl_->lanes) {
        std::lock_guard<std::mutex> lock(lane->mutex);
        lane->before_write = hook;
    }
}

void MetaRocksBackend::SetBeforeWriteHookForTesting(size_t queue_index, std::function<ErrorCode()> hook) {
    if (impl_->state->pid != getpid() || queue_index >= impl_->lanes.size()) {
        return;
    }
    const auto &lane = impl_->lanes[queue_index];
    std::lock_guard<std::mutex> lock(lane->mutex);
    lane->before_write = std::move(hook);
}

MetaStorageBackend::AsyncWriteStats MetaRocksBackend::GetAsyncWriteStats() noexcept {
    if (impl_->state->pid != getpid()) {
        return {};
    }
    AsyncWriteStats stats;
    uint64_t queued_keys = 0;
    uint64_t flush_count = 0;
    uint64_t flush_time_us = 0;
    for (const auto &lane : impl_->lanes) {
        std::lock_guard<std::mutex> lock(lane->mutex);
        stats.max_async_queue_size = std::max<int64_t>(stats.max_async_queue_size, lane->queued_keys);
        queued_keys += lane->queued_keys;
        stats.flush_key_count += lane->stats.flush_key_count;
        stats.pipeline_error_count += lane->stats.pipeline_error_count;
        flush_count += lane->flush_count;
        flush_time_us += lane->flush_time_us;
        lane->stats = {};
        lane->flush_count = 0;
        lane->flush_time_us = 0;
    }
    stats.avg_async_queue_size = impl_->lanes.empty() ? 0 : queued_keys / impl_->lanes.size();
    stats.batch_flush_time_us = flush_count ? flush_time_us / flush_count : 0;
    stats.dropped_key_count = impl_->state->dropped_keys_sample.exchange(0);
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
        std::shared_lock<std::shared_mutex> lifecycle_lock(impl_->state->lifecycle_mutex);
        if (const auto health = impl_->state->Health(); health != EC_OK) {
            return health;
        }
        auto *database = impl_->state->database.get();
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
    auto &runtime = *impl_->state;
    if (runtime.pid != getpid()) {
        return EC_ERROR;
    }
    try {
        std::shared_lock<std::shared_mutex> lifecycle_lock(runtime.lifecycle_mutex);
        if (const auto health = runtime.Health(); health != EC_OK) {
            return health;
        }
        if (impl_->lanes.empty()) {
            return EC_ERROR;
        }
        if (impl_->lanes.size() > 1) {
            if (const auto error = impl_->WaitForPendingWrites(); error != EC_OK) {
                return error;
            }
        }
        auto job = std::make_shared<Impl::Job>();
        job->kind = fields && !fields->empty() ? WriteKind::kPut : WriteKind::kDelete;
        job->entries.resize(1);
        job->entries[0].key = kMetadataKey;
        if (fields && !fields->empty() && !rocks_meta_detail::EncodeFields(*fields, &job->entries[0].payload)) {
            return EC_ERROR;
        }
        job->bytes = sizeof(Impl::Job) + sizeof(Impl::Entry) + 128 + job->entries[0].payload.capacity();
        const auto &lane = impl_->lanes[0];
        // Deleting auxiliary metadata is the existing retirement boundary.
        // Like Redis's direct DEL, it must finish before returning success.
        const auto error = impl_->Enqueue(lane, job, fields == nullptr);
        if (error != EC_OK) {
            return error;
        }
        if (!fields || !runtime.memory_primary || !runtime.asynchronous) {
            std::unique_lock<std::mutex> lock(lane->mutex);
            return lane->WaitForJob(job, lock);
        }
        return EC_OK;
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
