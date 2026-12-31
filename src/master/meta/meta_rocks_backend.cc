#include "src/master/meta/meta_rocks_backend.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <openssl/sha.h>
#include <optional>
#include <random>
#include <rocksdb/db.h>
#include <rocksdb/env.h>
#include <rocksdb/options.h>
#include <rocksdb/table.h>
#include <rocksdb/perf_context.h>
#include <rocksdb/utilities/checkpoint.h>
#include <rocksdb/write_batch.h>
#include <set>
#include <sys/stat.h>
#if defined(__linux__)
#include <linux/fs.h>
#include <sys/syscall.h>
#endif
#include <shared_mutex>
#include <thread>
#include <unistd.h>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/common/standard_uri.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_rocks_codec.h"
#include "src/master/meta/query_executor.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
// Keep an open reference to the validated directory so a different inode at the
// same path cannot inherit ownership. Copies of a checkpoint share one claim.
struct MetadataDownloadLease {
    MetadataDownloadLease(const MetadataCheckpoint &checkpoint, uint64_t reserve)
        : directory(checkpoint.directory), files(checkpoint.files), min_free_bytes(reserve),
          fd(::open(directory.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW)) {}
    ~MetadataDownloadLease() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    MetadataDownloadLease(const MetadataDownloadLease &) = delete;
    MetadataDownloadLease &operator=(const MetadataDownloadLease &) = delete;

    bool Owns(const std::string &path) const {
        struct stat held {}, current {};
        return fd >= 0 && ::fstat(fd, &held) == 0 && ::lstat(path.c_str(), &current) == 0 &&
               S_ISDIR(current.st_mode) && current.st_dev == held.st_dev && current.st_ino == held.st_ino &&
               current.st_uid == geteuid() && !(current.st_mode & (S_IRWXG | S_IRWXO));
    }
    bool Claim(const MetadataCheckpoint &checkpoint) {
        return directory == checkpoint.directory && Owns(directory) &&
               std::equal(files.begin(), files.end(), checkpoint.files.begin(), checkpoint.files.end(),
                          [](const auto &a, const auto &b) {
                              return a.name == b.name && a.size == b.size && a.sha256 == b.sha256;
                          }) &&
               !claimed.exchange(true);
    }

    const std::string directory;
    const std::vector<MetadataCheckpointFile> files;
    const uint64_t min_free_bytes;
    const int fd;
    std::atomic<bool> claimed{false};
};

namespace {
using Clock = std::chrono::steady_clock;
constexpr char kFormatKey[] = "F";
constexpr char kInstanceKey[] = "I";
constexpr char kSequenceKey[] = "S";
constexpr char kMetadataKey[] = "M";
constexpr char kFormatVersion[] = "kvcm-fieldmap-v1";
constexpr char kMultiQueueFormatVersion[] = "kvcm-fieldmap-v2";
constexpr char kQueueCountKey[] = "Q";
constexpr char kReplicationHistoryKey[] = "R";
constexpr char kRecoveryOriginKey[] = "O";
constexpr char kCheckpointGapKey[] = "G";
constexpr size_t kMaxCheckpointReadBytes = 4u << 20;
constexpr size_t kMaxCheckpointFiles = 100000;
constexpr uint64_t kMaxQueueCount = 2048;
constexpr uint64_t kDefaultBackgroundJobs = 16;
constexpr uint64_t kDefaultSubcompactions = 4;
constexpr uint64_t kMaxBackgroundJobs = 64;
constexpr uint64_t kMaxSubcompactions = 8;
constexpr uint64_t kDefaultQueueKeys = 102400;
constexpr uint64_t kDefaultSyncTimeoutMs = 30000;
constexpr uint64_t kDefaultMaxBatchJobs = 64;
constexpr uint64_t kMaxBatchJobs = 1024;
constexpr uint64_t kDefaultMaxBatchKeys = 204800;
constexpr uint64_t kMaxBatchBytes = 16u << 20;
constexpr auto kDropWarningInterval = std::chrono::seconds(30);

uint64_t AvailableCPUs() {
    uint64_t cpus = std::thread::hardware_concurrency();
#if defined(__linux__)
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        cpus = CPU_COUNT(&mask);
    }
    // A container can see the entire host CPU mask but have a smaller CPU budget.
    int64_t quota = 0, period = 0;
    if (std::ifstream limit("/sys/fs/cgroup/cpu.max"); limit.is_open()) {
        limit >> quota >> period;
    } else {
        std::ifstream("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") >> quota;
        std::ifstream("/sys/fs/cgroup/cpu/cpu.cfs_period_us") >> period;
    }
    if (quota > 0 && period > 0) {
        cpus = std::min<uint64_t>(cpus, quota / period);
    }
#endif
    return std::max<uint64_t>(1, cpus);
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
ErrorCode CheckCheckpointBaseline(rocksdb::DB &database, const rocksdb::ReadOptions &read = {}) {
    std::string marker;
    const auto status = database.Get(read, kCheckpointGapKey, &marker);
    return status.IsNotFound() ? EC_OK : status.ok() ? EC_MISMATCH : StatusCode(status);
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

bool CheckpointName(const std::string &name) {
    return !name.empty() && name != "." && name != ".." && name.size() <= 255 &&
           name.find_first_of("/\\") == std::string::npos && name.find('\0') == std::string::npos;
}

class CheckpointDescriptor {
public:
    explicit CheckpointDescriptor(const std::filesystem::path &path)
        : fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW)) {}
    ~CheckpointDescriptor() {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }
    int Get() const { return fd_; }
    bool Size(uint64_t &size) const {
        struct stat status {};
        if (fd_ < 0 || ::fstat(fd_, &status) != 0 || !S_ISREG(status.st_mode) || status.st_size < 0) {
            return false;
        }
        size = static_cast<uint64_t>(status.st_size);
        return true;
    }

private:
    int fd_;
};

ErrorCode CheckpointDigest(const std::filesystem::path &path,
                           uint64_t &size,
                           std::string &digest,
                           std::optional<uint64_t> expected_size = std::nullopt,
                           const std::filesystem::path *staging = nullptr) {
    CheckpointDescriptor file(path);
    if (!file.Size(size)) {
        return EC_IO_ERROR;
    }
    if (expected_size && size != *expected_size) {
        return EC_CORRUPTION;
    }
    std::ofstream output;
    if (staging) {
        output.open(*staging / path.filename(), std::ios::binary | std::ios::trunc);
        if (!output) {
            return EC_IO_ERROR;
        }
    }
    SHA256_CTX context;
    if (!SHA256_Init(&context)) {
        return EC_ERROR;
    }
    std::array<unsigned char, 65536> buffer;
    uint64_t read = 0;
    for (;;) {
        const auto count = ::read(file.Get(), buffer.data(), buffer.size());
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            return EC_IO_ERROR;
        }
        if (count == 0) {
            break;
        }
        read += count;
        if (read > size || !SHA256_Update(&context, buffer.data(), static_cast<size_t>(count))) {
            return EC_CORRUPTION;
        }
        if (staging && !output.write(reinterpret_cast<const char *>(buffer.data()), count)) {
            return EC_IO_ERROR;
        }
    }
    if (staging) {
        output.close();
        if (!output) {
            return EC_IO_ERROR;
        }
    }
    unsigned char bytes[SHA256_DIGEST_LENGTH];
    if (read != size || !SHA256_Final(bytes, &context)) {
        return EC_CORRUPTION;
    }
    digest = Hex(std::string_view(reinterpret_cast<const char *>(bytes), sizeof(bytes)));
    return EC_OK;
}

// Hash different immutable files concurrently, never segments of the same SHA-256
// stream. Leave at least half the CPU budget for foreground traffic and cap
// each pass at eight files (8 x 64 KiB of read buffers, at most 16 open FDs).
template <typename Process>
ErrorCode ProcessCheckpointFiles(size_t count, const Process &process) {
    const size_t workers = std::min<size_t>(count, std::clamp<uint64_t>(AvailableCPUs() / 2, 1, 8));
    if (count == 0) {
        return EC_CORRUPTION;
    }
    QueryExecutor executor(workers, 1, 1, workers);
    std::atomic<ErrorCode> error{EC_OK};
    const bool ran = executor.ParallelFor(count, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end && error.load(std::memory_order_relaxed) == EC_OK; ++i) {
            const auto ec = process(i);
            if (ec != EC_OK) {
                auto expected = EC_OK;
                error.compare_exchange_strong(expected, ec);
                return;
            }
        }
    });
    return ran ? error.load() : EC_IO_ERROR;
}

ErrorCode ValidateAndStageCheckpoint(const std::string &directory,
                                     const std::vector<MetadataCheckpointFile> &files,
                                     const std::filesystem::path *staging,
                                     bool require_private_files = false) {
    if (files.empty() || files.size() > kMaxCheckpointFiles || !std::filesystem::path(directory).is_absolute() ||
        directory.find('\0') != std::string::npos || std::filesystem::is_symlink(directory)) {
        return EC_BADARGS;
    }
    std::set<std::string> names;
    for (const auto &file : files) {
        if (!CheckpointName(file.name) || !names.insert(file.name).second || file.sha256.size() != 64 ||
            file.sha256.find_first_not_of("0123456789abcdef") != std::string::npos) {
            return EC_BADARGS;
        }
    }
    for (const auto &entry : std::filesystem::directory_iterator(directory)) {
        if (!names.count(entry.path().filename().string())) {
            return EC_CORRUPTION;
        }
        if (require_private_files) {
            struct stat info {};
            if (::lstat(entry.path().c_str(), &info) != 0 || !S_ISREG(info.st_mode) || info.st_nlink != 1 ||
                info.st_uid != geteuid()) {
                return EC_CORRUPTION;
            }
        }
    }
    if (!names.count("CURRENT")) {
        return EC_CORRUPTION;
    }
    // Finish validating names before creating any output. No two workers
    // can write the same file. ParallelFor waits for all in-flight copies.
    return ProcessCheckpointFiles(files.size(), [&](size_t index) {
        const auto &file = files[index];
        uint64_t size = 0;
        std::string digest;
        const auto ec = CheckpointDigest(std::filesystem::path(directory) / file.name, size, digest, file.size, staging);
        return ec == EC_OK && digest != file.sha256 ? EC_CORRUPTION : ec;
    });
}

bool ValidRecoveryOrigin(const MetadataReplicationOrigin &origin, const std::string &instance, size_t lanes) {
    return origin.instance_id == instance && !origin.group_id.empty() && !origin.source_id.empty() &&
           !origin.history_id.empty() && !origin.instance_generation.empty() && !origin.baseline_id.empty() &&
           origin.leader_epoch > 0 && origin.lane_count == lanes && origin.hash_version == 1 &&
           !origin.registration_fingerprint.empty();
}

FieldMap RecoveryOriginFields(const MetadataReplicationOrigin &origin) {
    FieldMap fields = {{"group", origin.group_id},
                       {"source", origin.source_id},
                       {"history", origin.history_id},
                       {"instance", origin.instance_id},
                       {"generation", origin.instance_generation},
                       {"baseline", origin.baseline_id},
                       {"epoch", std::to_string(origin.leader_epoch)},
                       {"lanes", std::to_string(origin.lane_count)},
                       {"hash", std::to_string(origin.hash_version)},
                       {"registration", origin.registration_fingerprint}};
    if (!origin.local_copy_id.empty()) {
        fields.emplace("local_copy", origin.local_copy_id);
    }
    return fields;
}

bool RecoveryOriginFromFields(const FieldMap &fields, MetadataReplicationOrigin &out) {
    const bool has_copy_id = fields.find("local_copy") != fields.end();
    if (fields.size() != (has_copy_id ? 11 : 10)) {
        return false;
    }
    auto text = [&](const char *name, std::string &value) {
        const auto found = fields.find(name);
        if (found == fields.end() || found->second.empty() || found->second.size() > 65536) {
            return false;
        }
        value = found->second;
        return true;
    };
    auto number = [&](const char *name, auto &value) {
        std::string encoded;
        if (!text(name, encoded)) {
            return false;
        }
        const auto decoded = std::from_chars(encoded.data(), encoded.data() + encoded.size(), value);
        return decoded.ec == std::errc{} && decoded.ptr == encoded.data() + encoded.size();
    };
    out.local_copy_id.clear();
    return (!has_copy_id || text("local_copy", out.local_copy_id)) && text("group", out.group_id) &&
           text("source", out.source_id) && text("history", out.history_id) && text("instance", out.instance_id) &&
           text("generation", out.instance_generation) && text("baseline", out.baseline_id) &&
           text("registration", out.registration_fingerprint) && number("epoch", out.leader_epoch) &&
           number("lanes", out.lane_count) && number("hash", out.hash_version);
}

ErrorCode PrepareReplicationRebase(const MetadataReplicationOrigin &origin, rocksdb::WriteBatch &batch) {
    std::string encoded;
    if (!rocks_meta_detail::EncodeFields(RecoveryOriginFields(origin), &encoded)) {
        return EC_BADARGS;
    }
    auto status = batch.Put(kRecoveryOriginKey, encoded);
    if (status.ok()) {
        status = batch.Put(kReplicationHistoryKey, origin.history_id);
    }
    for (size_t lane = 0; status.ok() && lane < origin.lane_count; ++lane) {
        status = batch.Put("R/" + std::to_string(lane), "0");
    }
    return StatusCode(status);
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
        std::atomic<bool> checkpoint_incomplete{false};
        std::atomic<bool> checkpoint_gap_persisted{false};
        std::atomic<int64_t> dropped_keys_sample{0};
        std::mutex drop_mutex;
        uint64_t dropped_keys_total = 0;
        Clock::time_point last_drop_warning;
        uint64_t timeout_ms = kDefaultSyncTimeoutMs;
        uint64_t max_batch_keys = kDefaultMaxBatchKeys;
        uint64_t max_background_jobs = kDefaultBackgroundJobs;
        uint64_t max_subcompactions = kDefaultSubcompactions;
        uint64_t max_batch_jobs = kDefaultMaxBatchJobs;
        bool compress_sst = false;
        bool compress_wal = false;
        uint64_t write_buffer_mib = 0;
        bool asynchronous = true;
        bool memory_primary = false;
        const pid_t pid = getpid();
        std::string replication_history;
        bool replication_sealed = false;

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
    struct Rebase {
        std::vector<uint64_t> markers;
        rocksdb::WriteBatch batch;
    };
    struct Job {
        std::shared_ptr<Rebase> rebase;
        WriteKind kind = WriteKind::kPut;
        std::vector<Entry> entries;
        std::shared_ptr<const std::vector<MetadataMutation>> replication_mutations;
        ReplicationCompletion replication_completion;
        uint64_t replication_first = 0;
        uint64_t replication_durable = 0;
        uint64_t sequence = 0;
        uint64_t bytes = 0;
        bool completed = false;
        ErrorCode result = EC_OK;
        uint64_t KeyCount() const {
            if (rebase) {
                return 0;
            }
            return std::max<uint64_t>(replication_mutations ? replication_mutations->size() : entries.size(), 1);
        }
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
        uint64_t replication_durable = 0;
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
        // Only the writers wait. Lane zero drains the old prefixes and commits all new
        // cursors together. Every other lane waits for that commit before writing new data.
        ErrorCode WriteRebase(Rebase &rebase, size_t &bytes, int64_t &write_us) {
            const auto wait = [&](size_t index, uint64_t sequence) {
                auto lane = runtime->lanes[index].lock();
                if (!lane) {
                    return EC_ERROR;
                }
                std::unique_lock lock(lane->mutex);
                return lane->WaitForSequence(sequence, lock);
            };
            if (queue_index != 0) {
                return wait(0, rebase.markers.front());
            }
            for (size_t i = 1; i < rebase.markers.size(); ++i) {
                if (auto ec = wait(i, rebase.markers[i] - 1); ec != EC_OK) {
                    return ec;
                }
            }
            return Commit(rebase.batch, bytes, write_us);
        }
        ErrorCode WriteBatch(const std::function<ErrorCode()> &hook, size_t &bytes, int64_t &write_us) {
            if (auto &rebase = batch_jobs.front()->rebase) {
                return WriteRebase(*rebase, bytes, write_us);
            }
            rocksdb::WriteBatch batch;
            uint64_t next_replication_durable = replication_durable;
            for (const auto &job : batch_jobs) {
                if (job->replication_mutations) {
                    for (const auto &mutation : *job->replication_mutations) {
                        const auto key = DiskKey(mutation.key);
                        std::string payload;
                        rocksdb::Status status;
                        switch (mutation.kind) {
                        case MetadataMutationKind::kPut:
                            if (!rocks_meta_detail::EncodeFields(mutation.Fields(), &payload)) {
                                return EC_BADARGS;
                            }
                            status = batch.Put(key, payload);
                            break;
                        case MetadataMutationKind::kUpsert:
                        case MetadataMutationKind::kDeleteLocations:
                            if (!rocks_meta_detail::EncodeDelta(mutation.Fields(), mutation.EraseFields(), &payload)) {
                                return EC_BADARGS;
                            }
                            status = batch.Merge(key, payload);
                            break;
                        case MetadataMutationKind::kDelete:
                            status = batch.Delete(key);
                            break;
                        }
                        if (!status.ok()) {
                            return StatusCode(status);
                        }
                    }
                    if (next_replication_durable != std::numeric_limits<uint64_t>::max() &&
                        job->replication_first == next_replication_durable + 1) {
                        next_replication_durable = job->replication_first + job->replication_mutations->size() - 1;
                    }
                    job->replication_durable = next_replication_durable;
                    const auto status =
                        batch.Put("R/" + std::to_string(queue_index), std::to_string(next_replication_durable));
                    if (!status.ok()) {
                        return StatusCode(status);
                    }
                    continue;
                }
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
            return Commit(batch, bytes, write_us);
        }
        ErrorCode Commit(rocksdb::WriteBatch &batch, size_t &bytes, int64_t &write_us) {
            rocksdb::WriteOptions options;
            options.sync = true;
            bytes = batch.GetDataSize();
            const auto start = Clock::now();
            const auto result = runtime->database->Write(options, &batch);
            write_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
            return StatusCode(result);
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
                        if (batch_jobs.size() == runtime->max_batch_jobs ||
                            (!batch_jobs.empty() && (job->rebase || batch_jobs.front()->rebase))) {
                            break;
                        }
                        // An admitted job progresses even if it exceeds a batch limit alone.
                        if (!batch_jobs.empty() &&
                            (keys >= runtime->max_batch_keys || job->KeyCount() > runtime->max_batch_keys - keys ||
                             bytes >= kMaxBatchBytes || job->bytes > kMaxBatchBytes - bytes)) {
                            break;
                        }
                        batch_jobs.push_back(job);
                        keys += job->KeyCount();
                        bytes += job->bytes;
                    }
                    try {
                        hook = before_write;
                    } catch (...) {
                        runtime->Fail(EC_ERROR);
                    }
                    error = runtime->failure.load();
                }
                size_t batch_bytes = 0;
                int64_t write_us = 0;
                const auto begin = Clock::now();
                try {
                    if (error == EC_OK) {
                        error = WriteBatch(hook, batch_bytes, write_us);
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
                        ++stats.flush_batch_count;
                        stats.flush_batch_bytes += batch_bytes;
                        stats.db_write_time_us += write_us;
                        durable = batch_jobs.back()->sequence;
                        for (const auto &job : batch_jobs) {
                            stats.flush_key_count += job->KeyCount();
                            if (job->replication_mutations || job->rebase) {
                                replication_durable = job->replication_durable;
                            }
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
                for (const auto &job : batch_jobs) {
                    if (job->replication_completion) {
                        try {
                            job->replication_completion(
                                error, error == EC_OK ? job->replication_durable : replication_durable);
                        } catch (...) {
                            KVCM_LOG_WARN("rocksdb replication completion failed, instance[%s] lane[%zu]",
                                          runtime->instance.c_str(),
                                          queue_index);
                        }
                    }
                }
                if (error != EC_OK) {
                    runtime->NotifyAll();
                }
            }
        }
    };
    RedisLocationCodec codec;
    std::shared_ptr<Runtime> state = std::make_shared<Runtime>();
    std::vector<std::shared_ptr<State>> lanes;
    std::string path;
    bool initialized = false;

    size_t QueueIndex(KeyType key) const { return HashKey(key) % lanes.size(); }
    static std::string SequenceKey(size_t queue) { return "S/" + std::to_string(queue); }
    static bool DecodeUnsigned(std::string_view text, uint64_t &value) {
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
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
        if (state->compress_wal) {
            options.wal_compression = rocksdb::kZSTD;
        }
        if (state->write_buffer_mib) {
            options.write_buffer_size = state->write_buffer_mib << 20;
            options.max_write_buffer_number = 4;
        }
        options.compression = state->compress_sst ? rocksdb::kZSTD : rocksdb::kNoCompression;
        if (state->compress_sst) {
            options.compression_opts.level = 1;
            options.table_factory.reset(rocksdb::NewBlockBasedTableFactory([] {
                rocksdb::BlockBasedTableOptions table;
                table.block_size = 16u << 10;
                return table;
            }()));
        }
        options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
        options.max_successive_merges = 16;
        options.max_background_jobs = static_cast<int>(state->max_background_jobs);
        options.max_subcompactions = static_cast<uint32_t>(state->max_subcompactions);
        rocksdb::DB *raw = nullptr;
        auto status = rocksdb::DB::Open(options, path, &raw);
        database.reset(raw);
        if (!status.ok()) {
            return StatusCode(status);
        }
        const auto db_options = database->GetDBOptions();
        if (state->compress_wal && db_options.wal_compression != rocksdb::kZSTD) {
            return EC_ERROR;
        }
        state->max_background_jobs = db_options.max_background_jobs;
        state->max_subcompactions = db_options.max_subcompactions;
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
                if (!status.ok() || !DecodeUnsigned(text, sequence)) {
                    return status.ok() || status.IsNotFound() ? EC_CORRUPTION : StatusCode(status);
                }
                if (lanes.size() == 1) {
                    lanes[0]->sequence_key = kSequenceKey;
                    sequences[0] = sequence;
                    return EC_OK;
                }
            } else {
                status = database->Get(rocksdb::ReadOptions{}, kQueueCountKey, &text);
                if (!status.ok() || !DecodeUnsigned(text, stored_count) || stored_count == 0 ||
                    stored_count > kMaxQueueCount) {
                    return status.ok() || status.IsNotFound() ? EC_CORRUPTION : StatusCode(status);
                }
                for (size_t i = 0; i < stored_count; ++i) {
                    status = database->Get(rocksdb::ReadOptions{}, SequenceKey(i), &text);
                    uint64_t sequence = 0;
                    if (!status.ok() || !DecodeUnsigned(text, sequence)) {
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
    ErrorCode WaitForPendingWrites(const KeyVector &keys = {}, bool timed = false) {
        if (const auto health = state->Health(); health != EC_OK) {
            return health;
        }
        const auto deadline =
            timed ? Clock::now() + std::chrono::milliseconds(state->timeout_ms) : Clock::time_point::max();
        std::vector<std::pair<size_t, uint64_t>> targets;
        targets.reserve(keys.empty() ? lanes.size() : std::min(keys.size(), lanes.size()));
        const auto capture = [&](size_t index) {
            const auto &lane = lanes[index];
            std::lock_guard<std::mutex> lock(lane->mutex);
            targets.emplace_back(index, lane->accepted);
        };
        if (keys.empty()) {
            for (size_t i = 0; i < lanes.size(); ++i) {
                capture(i);
            }
        } else {
            std::bitset<kMaxQueueCount> selected;
            for (auto key : keys) {
                const auto index = QueueIndex(key);
                if (!selected.test(index)) {
                    selected.set(index);
                    capture(index);
                    if (targets.size() == lanes.size()) {
                        break;
                    }
                }
            }
        }
        for (const auto &[index, sequence] : targets) {
            const auto &lane = lanes[index];
            std::unique_lock<std::mutex> lock(lane->mutex);
            if (const auto error = lane->WaitForSequence(sequence, lock, deadline); error != EC_OK) {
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
MetaRocksBackend::MetaRocksBackend() : impl_(std::make_unique<Impl>()) {}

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

bool MetaRocksBackend::GetStorageStats(StorageStats &out) const noexcept {
    out = {};
    auto &runtime = *impl_->state;
    if (runtime.pid != getpid()) {
        return false;
    }
    try {
        out.persistent_failure = HasPersistentFailure();
        std::shared_lock lock(runtime.lifecycle_mutex, std::try_to_lock);
        if (!lock.owns_lock() || !runtime.database) {
            return false;
        }
        out.directory = impl_->path;
        // Writer failures must not hide the engine's background error and stall counters.
        auto &db = *runtime.database;
        using Properties = rocksdb::DB::Properties;
        StorageStats stats;
        std::string level0;
        if (!db.GetIntProperty(Properties::kTotalSstFilesSize, &stats.total_sst_bytes) ||
            !db.GetIntProperty(Properties::kLiveSstFilesSize, &stats.live_sst_bytes) ||
            !db.GetIntProperty(Properties::kEstimateLiveDataSize, &stats.estimate_live_data_bytes) ||
            !db.GetIntProperty(Properties::kEstimatePendingCompactionBytes, &stats.pending_compaction_bytes) ||
            !db.GetProperty("rocksdb.num-files-at-level0", &level0) ||
            !Impl::DecodeUnsigned(level0, stats.level0_files) ||
            !db.GetIntProperty(Properties::kNumRunningCompactions, &stats.running_compactions) ||
            !db.GetIntProperty(Properties::kCompactionPending, &stats.compaction_pending) ||
            !db.GetIntProperty(Properties::kIsWriteStopped, &stats.write_stopped) ||
            !db.GetIntProperty(Properties::kActualDelayedWriteRate, &stats.delayed_write_rate) ||
            !db.GetIntProperty(Properties::kBackgroundErrors, &stats.background_errors)) {
            return false;
        }
        stats.available = true;
        stats.persistent_failure = out.persistent_failure;
        stats.directory = std::move(out.directory);
        stats.max_background_jobs = runtime.max_background_jobs;
        stats.max_subcompactions = runtime.max_subcompactions;
        out = std::move(stats);
        return true;
    } catch (...) {
        return false;
    }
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
            !PositiveParameter(uri, "async_max_batch_jobs", kDefaultMaxBatchJobs, runtime.max_batch_jobs) ||
            runtime.max_batch_jobs > kMaxBatchJobs ||
            queue_count > kMaxQueueCount || runtime.timeout_ms > 3600000 || queue_keys > (uint64_t{1} << 32) ||
            runtime.max_batch_keys > (uint64_t{1} << 32)) {
            return EC_BADARGS;
        }
        // RocksDB reserves at least one flush job and one compaction job.
        if (!PositiveParameter(uri, "rocksdb_max_background_jobs", kDefaultBackgroundJobs, runtime.max_background_jobs) ||
            runtime.max_background_jobs < 2 || runtime.max_background_jobs > kMaxBackgroundJobs ||
            !PositiveParameter(uri, "rocksdb_max_subcompactions", kDefaultSubcompactions, runtime.max_subcompactions) ||
            runtime.max_subcompactions > kMaxSubcompactions ||
            !BooleanParameter(uri, "rocksdb_zstd", false, runtime.compress_sst) ||
            !BooleanParameter(uri, "rocksdb_wal_zstd", false, runtime.compress_wal) ||
            !PositiveParameter(uri, "rocksdb_write_buffer_mib", 0, runtime.write_buffer_mib) ||
            runtime.write_buffer_mib > 512 ||
            !BooleanParameter(uri, "rocksdb_async", true, runtime.asynchronous)) {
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
        const auto baseline = CheckCheckpointBaseline(*database);
        if (baseline != EC_OK && baseline != EC_MISMATCH) {
            return baseline;
        }
        runtime.checkpoint_incomplete.store(baseline == EC_MISMATCH);
        runtime.checkpoint_gap_persisted.store(baseline == EC_MISMATCH);
        runtime.database = std::move(database);
        runtime.closing.store(false);
        try {
            for (size_t i = 0; i < impl_->lanes.size(); ++i) {
                auto &lane = impl_->lanes[i];
                {
                    std::lock_guard<std::mutex> lock(lane->mutex);
                    lane->accepted = sequences[i];
                    lane->durable = sequences[i];
                    // Allocate once before the noexcept writer loop. Larger groups
                    // only coalesce work already queued, never wait for more jobs.
                    lane->batch_jobs.reserve(runtime.max_batch_jobs);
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

ErrorCode MetaRocksBackend::ClearRetiredInstance(const std::string &instance_id,
                                                 const std::shared_ptr<MetaStorageBackendConfig> &config) noexcept {
    try {
        MetaRocksBackend probe;
        if (const auto ec = probe.Init(instance_id, config); ec != EC_OK) {
            return ec;
        }
        const auto path = probe.GetDatabasePath();
        const auto type = std::filesystem::symlink_status(path);
        if (!std::filesystem::exists(type)) {
            return EC_OK;
        }
        if (!std::filesystem::is_directory(type)) {
            return EC_BADARGS;
        }
        // Open exclusively after the old writer has drained. Never create a missing
        // database or clear a directory belonging to another instance.
        rocksdb::Options options;
        options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
        rocksdb::DB *raw = nullptr;
        auto status = rocksdb::DB::Open(options, path, &raw);
        std::unique_ptr<rocksdb::DB> database(raw);
        if (!status.ok()) {
            return StatusCode(status);
        }
        std::string format, stored;
        status = database->Get(rocksdb::ReadOptions{}, kFormatKey, &format);
        if (!status.ok() || (format != kFormatVersion && format != kMultiQueueFormatVersion)) {
            return EC_CORRUPTION;
        }
        status = database->Get(rocksdb::ReadOptions{}, kInstanceKey, &stored);
        if (!status.ok() || stored != instance_id) {
            return EC_MISMATCH;
        }
        // Standbys persist the replication history. A former primary may have
        // only the recovery origin recorded after publishing Ready.
        std::string history;
        status = database->Get(rocksdb::ReadOptions{}, kReplicationHistoryKey, &history);
        if (status.IsNotFound()) {
            std::string encoded;
            status = database->Get(rocksdb::ReadOptions{}, kRecoveryOriginKey, &encoded);
            if (status.ok()) {
                FieldMap fields;
                MetadataReplicationOrigin origin;
                if (!rocks_meta_detail::DecodeFields(encoded, &fields) || !RecoveryOriginFromFields(fields, origin) ||
                    origin.lane_count == 0 || origin.lane_count > kMaxQueueCount ||
                    !ValidRecoveryOrigin(origin, instance_id, origin.lane_count)) {
                    return EC_CORRUPTION;
                }
                history = std::move(origin.history_id);
            }
        }
        if (status.IsNotFound()) {
            // A matching name alone does not authorize erasing an unrelated index.
            // An empty database may retain the queue count and local WAL counters.
            std::unique_ptr<rocksdb::Iterator> it(database->NewIterator(rocksdb::ReadOptions{}));
            it->Seek("K");
            if (it->Valid() && it->key() == kQueueCountKey) {
                it->Next();
            }
            if (it->Valid() && it->key().compare(kSequenceKey) < 0) {
                return EC_MISMATCH;
            }
            return StatusCode(it->status());
        }
        if (!status.ok() || history.empty()) {
            return status.ok() ? EC_CORRUPTION : StatusCode(status);
        }
        // One durable batch removes block keys, counters, the recovery identity
        // and all source cursors. Preserve the format and local WAL counters.
        rocksdb::WriteBatch batch;
        status = batch.DeleteRange("K", "L");
        if (status.ok()) {
            status = batch.Delete(kMetadataKey);
        }
        if (status.ok()) {
            status = batch.Delete(kRecoveryOriginKey);
        }
        if (status.ok()) {
            status = batch.Delete(kCheckpointGapKey);
        }
        if (status.ok()) {
            status = batch.DeleteRange(kReplicationHistoryKey, kSequenceKey);
        }
        if (!status.ok()) {
            return StatusCode(status);
        }
        rocksdb::WriteOptions write;
        write.sync = true;
        return StatusCode(database->Write(write, &batch));
    } catch (...) {
        return EC_IO_ERROR;
    }
}

std::vector<ErrorCode> MetaRocksBackend::Submit(WriteKind kind,
                                                RequestContext *,
                                                const KeyVector &keys,
                                                const CacheLocationMapVector *locations,
                                                const PropertyMapVector *properties,
                                                const LocationIdsPerKey *ids,
                                                const std::vector<ErrorCode> *previous,
                                                bool force_enqueue,
                                                const PreparedMetadataMutations *prepared) noexcept {
    try {
        const bool fields = kind == WriteKind::kPut || kind == WriteKind::kUpsert;
        const bool deleting = kind == WriteKind::kDelete || kind == WriteKind::kDeleteLocations;
        if ((previous && previous->size() != keys.size()) || (prepared && prepared->size() != keys.size()) ||
            (!prepared && fields &&
             (!locations || !properties || locations->size() != keys.size() || properties->size() != keys.size())) ||
            (!prepared && kind == WriteKind::kDeleteLocations && (!ids || ids->size() != keys.size()))) {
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
            if (prepared && !(*prepared)[i]) {
                continue;
            }
            if (kind == WriteKind::kDeleteLocations &&
                (prepared ? (*prepared)[i]->mutation.EraseFields().empty() : (*ids)[i].empty())) {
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
                    FieldMap encoded;
                    if (!prepared) {
                        encoded = impl_->codec.SerializeToFieldMap((*locations)[i], (*properties)[i]);
                    }
                    const auto &value = prepared ? (*prepared)[i]->mutation.Fields() : encoded;
                    const bool valid = kind == WriteKind::kPut
                                           ? rocks_meta_detail::EncodeFields(value, &entry.payload)
                                           : rocks_meta_detail::EncodeDelta(value, {}, &entry.payload);
                    if (!valid) {
                        error = EC_ERROR;
                        break;
                    }
                } else if (kind == WriteKind::kDeleteLocations) {
                    std::vector<std::string> erased;
                    if (!prepared) {
                        erased.reserve((*ids)[i].size());
                        for (const auto &id : (*ids)[i]) {
                            erased.push_back(PROPERTY_LOCATION_PREFIX + id);
                        }
                    }
                    const auto &value = prepared ? (*prepared)[i]->mutation.EraseFields() : erased;
                    if (!rocks_meta_detail::EncodeDelta({}, value, &entry.payload)) {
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

std::vector<ErrorCode> MetaRocksBackend::SubmitPrepared(RequestContext *request_context,
                                                        const KeyVector &keys,
                                                        const PreparedMetadataMutations &mutations,
                                                        const std::vector<ErrorCode> &previous,
                                                        bool force_enqueue) noexcept {
    try {
        if (mutations.size() != previous.size() || mutations.size() != keys.size()) {
            return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
        }
        const auto first =
            std::find_if(mutations.begin(), mutations.end(), [](const auto &record) { return record != nullptr; });
        if (first == mutations.end()) {
            return previous;
        }
        const auto mutation_kind = (*first)->mutation.kind;
        WriteKind kind;
        switch (mutation_kind) {
        case MetadataMutationKind::kPut:
            kind = WriteKind::kPut;
            break;
        case MetadataMutationKind::kUpsert:
            kind = WriteKind::kUpsert;
            break;
        case MetadataMutationKind::kDelete:
            kind = WriteKind::kDelete;
            break;
        case MetadataMutationKind::kDeleteLocations:
            kind = WriteKind::kDeleteLocations;
            break;
        default:
            return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
        }
        const bool deleting = kind == WriteKind::kDelete || kind == WriteKind::kDeleteLocations;
        for (size_t i = 0; i < mutations.size(); ++i) {
            if (previous[i] != EC_OK && !(deleting && previous[i] == EC_NOENT)) {
                continue;
            }
            if (!mutations[i]) {
                if (kind == WriteKind::kDeleteLocations) {
                    continue;
                }
                return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
            }
            const auto &mutation = mutations[i]->mutation;
            if (mutation.key != keys[i] || mutation.kind != mutation_kind ||
                ((kind == WriteKind::kPut || kind == WriteKind::kUpsert) && !mutation.EraseFields().empty()) ||
                (deleting && !mutation.Fields().empty()) ||
                (kind == WriteKind::kDelete && !mutation.EraseFields().empty())) {
                return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
            }
        }
        return Submit(kind, request_context, keys, nullptr, nullptr, nullptr, &previous, force_enqueue, &mutations);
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

bool MetaRocksBackend::SyncAll() noexcept { return Sync({}); }

bool MetaRocksBackend::Sync(const KeyVector &keys) noexcept {
    try {
        return impl_->WaitForPendingWrites(keys, true) == EC_OK;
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
        stats.flush_batch_count += lane->stats.flush_batch_count;
        stats.flush_batch_bytes += lane->stats.flush_batch_bytes;
        stats.db_write_time_us += lane->stats.db_write_time_us;
        stats.pipeline_error_count += lane->stats.pipeline_error_count;
        flush_count += lane->flush_count;
        flush_time_us += lane->flush_time_us;
        lane->stats = {};
        lane->flush_count = 0;
        lane->flush_time_us = 0;
    }
    stats.avg_async_queue_size = impl_->lanes.empty() ? 0 : queued_keys / impl_->lanes.size();
    stats.batch_flush_time_us = flush_count ? flush_time_us / flush_count : 0;
    if (stats.flush_batch_count > 0) {
        stats.db_write_time_us /= stats.flush_batch_count;
    }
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
        if (const auto error = impl_->WaitForPendingWrites(keys); error != EC_OK) {
            return std::vector<ErrorCode>(keys.size(), error);
        }
        std::vector<ErrorCode> results(keys.size(), EC_OK);
        for (size_t i = 0; i < keys.size(); ++i) {
            FieldMap fields;
            results[i] = impl_->Read(DiskKey(keys[i]), fields);
            if (results[i] == EC_OK) {
                results[i] = impl_->codec.DeserializeFieldMap(fields, locations[i], &properties[i]);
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
    return ReadLocations(keys, ids, locations, /*timed=*/false);
}
std::vector<std::vector<ErrorCode>> MetaRocksBackend::GetLocationsForMaintenance(RequestContext *,
                                                                                 const KeyVector &keys,
                                                                                 const LocationIdsPerKey &ids,
                                                                                 LocationsPerKey &locations) noexcept {
    // A write admitted after the deletion barrier must not strand the cleanup worker.
    return ReadLocations(keys, ids, locations, /*timed=*/true);
}
std::vector<std::vector<ErrorCode>> MetaRocksBackend::ReadLocations(const KeyVector &keys,
                                                                    const LocationIdsPerKey &ids,
                                                                    LocationsPerKey &locations,
                                                                    bool timed) noexcept {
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
        const auto failure = impl_->WaitForPendingWrites(keys, timed);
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
                if (!impl_->codec.DeserializeLocation(ids[i][j], field->second, *location)) {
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
        if (const auto error = impl_->WaitForPendingWrites(keys); error != EC_OK) {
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
        if (const auto error = impl_->WaitForPendingWrites(keys); error != EC_OK) {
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
        if (const auto error = impl_->WaitForPendingWrites(keys); error != EC_OK) {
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
        if (const auto error = impl_->WaitForPendingWrites(keys); error != EC_OK) {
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

ErrorCode MetaRocksBackend::InitializeReplication(const std::string &history_id) noexcept {
    try {
        if (history_id.empty()) {
            return EC_BADARGS;
        }
        auto &runtime = *impl_->state;
        std::unique_lock lock(runtime.lifecycle_mutex);
        if (const auto ec = runtime.Health(); ec != EC_OK) {
            return ec;
        }
        if (!runtime.replication_history.empty()) {
            return runtime.replication_history == history_id ? EC_OK : EC_MISMATCH;
        }
        std::string previous;
        const auto found = runtime.database->Get(rocksdb::ReadOptions{}, kReplicationHistoryKey, &previous);
        if (!found.IsNotFound()) {
            return found.ok() ? EC_MISMATCH : StatusCode(found);
        }
        std::unique_ptr<rocksdb::Iterator> iterator(runtime.database->NewIterator(rocksdb::ReadOptions{}));
        iterator->Seek("K");
        if (iterator->Valid() && iterator->key().starts_with("K")) {
            return EC_MISMATCH;
        }
        if (!iterator->status().ok()) {
            return StatusCode(iterator->status());
        }
        rocksdb::WriteOptions options;
        options.sync = true;
        const auto status = runtime.database->Put(options, kReplicationHistoryKey, history_id);
        if (!status.ok()) {
            return StatusCode(status);
        }
        runtime.replication_history = history_id;
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::SubmitReplicationBatch(const std::string &history_id,
                                                   uint32_t lane_id,
                                                   uint64_t first_sequence,
                                                   std::shared_ptr<const std::vector<MetadataMutation>> mutations,
                                                   ReplicationCompletion completion) noexcept {
    try {
        auto &runtime = *impl_->state;
        if (runtime.pid != getpid()) {
            return EC_ERROR;
        }
        std::shared_lock lock(runtime.lifecycle_mutex);
        if (const auto ec = runtime.Health(); ec != EC_OK) {
            return ec;
        }
        if (history_id.empty() || history_id != runtime.replication_history || lane_id >= impl_->lanes.size() ||
            !mutations || mutations->empty() || first_sequence == 0 ||
            mutations->size() - 1 > std::numeric_limits<uint64_t>::max() - first_sequence) {
            return EC_BADARGS;
        }
        if (runtime.replication_sealed) {
            return EC_MISMATCH;
        }
        auto job = std::make_shared<Impl::Job>();
        job->bytes = sizeof(Impl::Job) + 128 + mutations->capacity() * sizeof(MetadataMutation);
        for (const auto &mutation : *mutations) {
            if (HashKey(mutation.key) % impl_->lanes.size() != lane_id) {
                return EC_BADARGS;
            }
            switch (mutation.kind) {
            case MetadataMutationKind::kPut:
                if (!mutation.EraseFields().empty()) {
                    return EC_BADARGS;
                }
                break;
            case MetadataMutationKind::kUpsert:
            case MetadataMutationKind::kDeleteLocations:
                break;
            case MetadataMutationKind::kDelete:
                if (!mutation.Fields().empty() || !mutation.EraseFields().empty()) {
                    return EC_BADARGS;
                }
                break;
            default:
                return EC_BADARGS;
            }
            for (const auto &[name, value] : mutation.Fields()) {
                job->bytes += sizeof(FieldMap::value_type) + name.capacity() + value.capacity() + 64;
            }
            job->bytes += mutation.EraseFields().capacity() * sizeof(std::string);
            for (const auto &name : mutation.EraseFields()) {
                job->bytes += name.capacity();
            }
        }
        job->replication_first = first_sequence;
        job->replication_mutations = std::move(mutations);
        job->replication_completion = std::move(completion);
        return impl_->Enqueue(impl_->lanes[lane_id], job, false);
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::WaitForReplicationCapacity(uint32_t lane_id,
                                                       size_t keys,
                                                       uint32_t timeout_ms,
                                                       const std::atomic<bool> &admission_closed) noexcept {
    try {
        auto &runtime = *impl_->state;
        if (runtime.pid != getpid() || !keys || !timeout_ms || timeout_ms > kMaxReplicaQueueWaitMs) {
            return EC_BADARGS;
        }
        // Init fixes the lane array before Open publishes opened. Close keeps
        // the lanes alive and must be able to notify us while joining writers.
        if (const auto ec = runtime.Health(); ec != EC_OK) {
            return ec;
        }
        if (lane_id >= impl_->lanes.size()) {
            return EC_BADARGS;
        }
        const auto lane = impl_->lanes[lane_id];
        if (keys > lane->queue_keys) {
            return EC_OUT_OF_LIMIT;
        }
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        std::unique_lock lock(lane->mutex);
        for (;;) {
            if (admission_closed.load()) {
                return EC_MISMATCH;
            }
            if (const auto ec = runtime.Health(); ec != EC_OK) {
                return ec;
            }
            if (lane->queued_keys <= lane->queue_keys - keys) {
                return EC_OK;
            }
            const auto now = Clock::now();
            if (now >= deadline) {
                return EC_TIMEOUT;
            }
            // Writers notify on drain or failure. Role changes only close the store's
            // admission flag, so also check it without waiting for disk progress.
            lane->changed.wait_until(lock, std::min(deadline, now + std::chrono::milliseconds(10)));
        }
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::SealReplication(const std::string &history_id) noexcept {
    try {
        auto &runtime = *impl_->state;
        if (runtime.pid != getpid()) {
            return EC_ERROR;
        }
        std::unique_lock lock(runtime.lifecycle_mutex);
        if (history_id.empty() || history_id != runtime.replication_history) {
            return EC_MISMATCH;
        }
        runtime.replication_sealed = true;
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

bool MetaRocksBackend::IsMemoryPrimaryBackup() const noexcept {
    return impl_->state->memory_primary && impl_->state->asynchronous;
}

bool MetaRocksBackend::HasPersistentFailure() const noexcept { return impl_->state->failure.load() != EC_OK; }

ErrorCode
MetaRocksBackend::GetReplicationProgress(uint32_t lane_id, std::string &history_id, uint64_t &sequence) noexcept {
    try {
        auto &runtime = *impl_->state;
        std::shared_lock lock(runtime.lifecycle_mutex);
        if (const auto ec = runtime.Health(); ec != EC_OK) {
            return ec;
        }
        if (lane_id >= impl_->lanes.size()) {
            return EC_BADARGS;
        }
        // A writer can change the epoch between two independent reads.
        const auto key = "R/" + std::to_string(lane_id);
        std::vector<std::string> values;
        const auto status = runtime.database->MultiGet(
            rocksdb::ReadOptions{}, std::vector<rocksdb::Slice>{kReplicationHistoryKey, key}, &values);
        if (!status[0].ok()) {
            return StatusCode(status[0]);
        }
        history_id = std::move(values[0]);
        sequence = 0;
        if (status[1].IsNotFound()) {
            return EC_OK;
        }
        if (!status[1].ok()) {
            return StatusCode(status[1]);
        }
        return Impl::DecodeUnsigned(values[1], sequence) ? EC_OK : EC_CORRUPTION;
    } catch (...) {
        return EC_ERROR;
    }
}

std::string MetaRocksBackend::GetDatabasePath() const { return impl_->path; }

void MetaRocksBackend::InvalidateCheckpoint() noexcept { impl_->state->checkpoint_incomplete.store(true); }

ErrorCode MetaRocksBackend::PersistCheckpointGap() noexcept {
    auto &runtime = *impl_->state;
    InvalidateCheckpoint();
    if (runtime.checkpoint_gap_persisted.load()) {
        return EC_OK;
    }
    try {
        std::shared_lock lock(runtime.lifecycle_mutex);
        if (!runtime.opened.load() || runtime.pid != getpid()) {
            return EC_ERROR;
        }
        rocksdb::WriteOptions write;
        write.sync = true;
        const auto status = runtime.database->Put(write, kCheckpointGapKey, "1");
        if (!status.ok()) {
            return StatusCode(status);
        }
        runtime.checkpoint_gap_persisted.store(true);
        return EC_OK;
    } catch (...) {
        return EC_IO_ERROR;
    }
}

ErrorCode MetaRocksBackend::CreateCheckpoint(const std::string &directory, MetadataCheckpoint &out) noexcept {
    out = {};
    try {
        const auto destination = std::filesystem::path(directory);
        if (!destination.is_absolute() || directory.find('\0') != std::string::npos ||
            std::filesystem::exists(destination) || std::filesystem::is_symlink(destination)) {
            return EC_BADARGS;
        }
        std::filesystem::create_directories(destination.parent_path());
        {
            auto &runtime = *impl_->state;
            std::shared_lock lock(runtime.lifecycle_mutex);
            if (const auto error = runtime.Health(); error != EC_OK) {
                return error;
            }
            if (runtime.checkpoint_incomplete.load()) {
                return EC_MISMATCH;
            }
            rocksdb::Checkpoint *raw = nullptr;
            auto status = rocksdb::Checkpoint::Create(runtime.database.get(), &raw);
            std::unique_ptr<rocksdb::Checkpoint> checkpoint(raw);
            if (!status.ok()) {
                return StatusCode(status);
            }
            status = checkpoint->CreateCheckpoint(directory, std::numeric_limits<uint64_t>::max());
            if (!status.ok()) {
                return StatusCode(status);
            }
        }
        struct Cleanup {
            std::filesystem::path path;
            bool keep = false;
            ~Cleanup() {
                if (!keep) {
                    std::error_code ignored;
                    std::filesystem::remove_all(path, ignored);
                }
            }
        } cleanup{destination};
        MetadataCheckpoint result;
        result.directory = directory;
        for (const auto &entry : std::filesystem::directory_iterator(destination)) {
            MetadataCheckpointFile file;
            file.name = entry.path().filename().string();
            if (!CheckpointName(file.name) || result.files.size() >= kMaxCheckpointFiles) {
                return EC_OUT_OF_LIMIT;
            }
            result.files.push_back(std::move(file));
        }
        const auto error = ProcessCheckpointFiles(result.files.size(), [&](size_t index) {
            auto &file = result.files[index];
            return CheckpointDigest(destination / file.name, file.size, file.sha256);
        });
        if (error != EC_OK) {
            return error;
        }
        std::sort(result.files.begin(), result.files.end(), [](const auto &left, const auto &right) {
            return left.name < right.name;
        });
        // A rejection may have raced file creation or hashing.
        if (impl_->state->checkpoint_incomplete.load()) {
            return EC_MISMATCH;
        }
        out = std::move(result);
        cleanup.keep = true;
        return EC_OK;
    } catch (...) {
        return EC_IO_ERROR;
    }
}

ErrorCode MetaRocksBackend::ReadCheckpointFile(const MetadataCheckpoint &checkpoint,
                                               const std::string &name,
                                               uint64_t offset,
                                               size_t max_bytes,
                                               std::string &out) noexcept {
    out.clear();
    try {
        if (!CheckpointName(name) || checkpoint.files.size() > kMaxCheckpointFiles || max_bytes == 0 ||
            max_bytes > kMaxCheckpointReadBytes || !std::filesystem::path(checkpoint.directory).is_absolute() ||
            checkpoint.directory.find('\0') != std::string::npos || std::filesystem::is_symlink(checkpoint.directory)) {
            return EC_BADARGS;
        }
        const auto found = std::find_if(
            checkpoint.files.begin(), checkpoint.files.end(), [&](const auto &file) { return file.name == name; });
        if (found == checkpoint.files.end() || offset > found->size ||
            offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
            return EC_BADARGS;
        }
        CheckpointDescriptor file(std::filesystem::path(checkpoint.directory) / name);
        uint64_t size = 0;
        if (!file.Size(size) || size != found->size) {
            return EC_CORRUPTION;
        }
        const auto count = static_cast<size_t>(std::min<uint64_t>(max_bytes, size - offset));
        out.resize(count);
        size_t received = 0;
        while (received < count) {
            const auto amount = ::pread(file.Get(), out.data() + received, count - received, offset + received);
            if (amount < 0 && errno == EINTR) {
                continue;
            }
            if (amount <= 0) {
                out.clear();
                return EC_IO_ERROR;
            }
            received += amount;
        }
        return EC_OK;
    } catch (...) {
        out.clear();
        return EC_IO_ERROR;
    }
}

ErrorCode MetaRocksBackend::ValidateCheckpoint(const MetadataCheckpoint &checkpoint) noexcept {
    try {
        return ValidateAndStageCheckpoint(checkpoint.directory, checkpoint.files, nullptr);
    } catch (...) {
        return EC_IO_ERROR;
    }
}

ErrorCode MetaRocksBackend::ValidateDownloadedCheckpoint(MetadataCheckpoint &checkpoint,
                                                        uint64_t min_free_bytes) noexcept {
    try {
        if (checkpoint.download_lease || checkpoint.files.empty() || checkpoint.files.size() > kMaxCheckpointFiles ||
            checkpoint.directory.find('\0') != std::string::npos) {
            return EC_BADARGS;
        }
        auto lease = std::make_shared<MetadataDownloadLease>(checkpoint, min_free_bytes);
        if (!lease->Owns(checkpoint.directory)) {
            return EC_BADARGS;
        }
        const auto ec = ValidateAndStageCheckpoint(checkpoint.directory, checkpoint.files, nullptr, true);
        if (ec != EC_OK || !lease->Owns(checkpoint.directory)) {
            return ec == EC_OK ? EC_MISMATCH : ec;
        }
        checkpoint.download_lease = std::move(lease);
        return EC_OK;
    } catch (...) {
        return EC_IO_ERROR;
    }
}

ErrorCode MetaRocksBackend::RestoreCheckpoint(const MetadataCheckpoint &checkpoint,
                                              bool clear_source_identity) noexcept {
    try {
        auto &runtime = *impl_->state;
        std::unique_lock lock(runtime.lifecycle_mutex);
        if (!impl_->initialized || runtime.pid != getpid() || runtime.opened.load() || runtime.database ||
            std::filesystem::is_symlink(impl_->path)) {
            return EC_BADARGS;
        }
        struct DatasetLock {
            rocksdb::FileLock *value = nullptr;
            ~DatasetLock() {
                if (value) {
                    (void)rocksdb::Env::Default()->UnlockFile(value);
                }
            }
        } dataset_lock;
        if (std::filesystem::exists(impl_->path)) {
            if (!std::filesystem::is_directory(impl_->path)) {
                return EC_BADARGS;
            }
            const auto locked = rocksdb::Env::Default()->LockFile(impl_->path + "/LOCK", &dataset_lock.value);
            if (!locked.ok()) {
                return StatusCode(locked);
            }
        }
        std::random_device random;
        const auto staging = impl_->path + ".restore-" + std::to_string(getpid()) + "-" + std::to_string(random());
        std::filesystem::create_directories(std::filesystem::path(impl_->path).parent_path());
        if (!std::filesystem::create_directory(staging)) {
            return EC_EXIST;
        }
        struct Cleanup {
            std::string path;
            ~Cleanup() {
                std::error_code ignored;
                std::filesystem::remove_all(path, ignored);
            }
        } cleanup{staging};
        // Only a private bootstrap download may be consumed. A regular RocksDB
        // checkpoint can share files with a running writer and must remain intact.
        const auto &lease = checkpoint.download_lease;
        bool moved = false;
        if (lease) {
            if (!clear_source_identity || !lease->Claim(checkpoint) ||
                (dataset_lock.value && lease->Owns(impl_->path))) {
                return EC_MISMATCH;
            }
            // Rename onto our freshly created empty directory. EXDEV also
            // handles separate bind mounts whose st_dev happens to be equal.
            if (::rename(checkpoint.directory.c_str(), staging.c_str()) == 0) {
                moved = true;
                if (!lease->Owns(staging)) {
                    return EC_MISMATCH;
                }
            } else if (errno != EXDEV) {
                return EC_IO_ERROR;
            }
            const auto available = std::filesystem::space(staging).available;
            if (available == std::numeric_limits<uintmax_t>::max() || available < lease->min_free_bytes) {
                return EC_NOSPC;
            }
            if (!moved) {
                auto remaining = available - lease->min_free_bytes;
                for (const auto &file : checkpoint.files) {
                    if (file.size > remaining) {
                        return EC_NOSPC;
                    }
                    remaining -= file.size;
                }
            }
        }
        // Cross-volume and caller-owned images still hash the bytes they copy.
        // Independently reread the installed candidate before opening RocksDB.
        const std::filesystem::path staging_path(staging);
        if (!moved) {
            if (const auto error = ValidateAndStageCheckpoint(checkpoint.directory, checkpoint.files, &staging_path);
                error != EC_OK) {
                return error;
            }
        }
        if (const auto error = ValidateAndStageCheckpoint(staging, checkpoint.files, nullptr, moved); error != EC_OK) {
            return error;
        }
        rocksdb::Options options;
        options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
        rocksdb::DB *raw = nullptr;
        const auto opened = clear_source_identity ? rocksdb::DB::Open(options, staging, &raw)
                                                  : rocksdb::DB::OpenForReadOnly(options, staging, &raw);
        std::unique_ptr<rocksdb::DB> database(raw);
        if (!opened.ok()) {
            return StatusCode(opened);
        }
        std::string format, instance;
        auto status = database->Get(rocksdb::ReadOptions{}, kFormatKey, &format);
        if (!status.ok() || (format != kFormatVersion && format != kMultiQueueFormatVersion)) {
            return EC_CORRUPTION;
        }
        status = database->Get(rocksdb::ReadOptions{}, kInstanceKey, &instance);
        if (!status.ok() || instance != runtime.instance) {
            return EC_MISMATCH;
        }
        if (const auto error = CheckCheckpointBaseline(*database); error != EC_OK) {
            return error;
        }
        if (clear_source_identity) {
            // A crash after the directory swap must leave an ineligible copy until it has its own identity.
            rocksdb::WriteOptions write;
            write.sync = true;
            status = database->Delete(write, kRecoveryOriginKey);
            if (!status.ok()) {
                return StatusCode(status);
            }
        }
        database.reset();
        if (!std::filesystem::exists(impl_->path)) {
            std::filesystem::rename(staging, impl_->path);
            return EC_OK;
        }
#if defined(__linux__) && defined(SYS_renameat2)
        if (::syscall(SYS_renameat2, AT_FDCWD, staging.c_str(), AT_FDCWD, impl_->path.c_str(), RENAME_EXCHANGE) == 0) {
            return EC_OK;
        }
#endif
        return EC_IO_ERROR;
    } catch (...) {
        return EC_IO_ERROR;
    }
}

ErrorCode MetaRocksBackend::ProbeRecoveryOrigin(const std::string &instance_id,
                                                const std::shared_ptr<MetaStorageBackendConfig> &config,
                                                MetadataReplicationOrigin &out) noexcept {
    out = {};
    try {
        MetaRocksBackend probe;
        if (const auto error = probe.Init(instance_id, config); error != EC_OK) {
            return error;
        }
        const auto path = probe.GetDatabasePath();
        if (std::filesystem::is_symlink(path)) {
            return EC_BADARGS;
        }
        if (!std::filesystem::exists(path)) {
            return EC_NOENT;
        }
        if (!std::filesystem::is_directory(path)) {
            return EC_BADARGS;
        }
        rocksdb::Options options;
        options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
        rocksdb::DB *raw = nullptr;
        const auto opened = rocksdb::DB::OpenForReadOnly(options, path, &raw);
        std::unique_ptr<rocksdb::DB> database(raw);
        if (!opened.ok()) {
            return StatusCode(opened);
        }
        struct Snapshot {
            rocksdb::DB *database;
            const rocksdb::Snapshot *value;
            ~Snapshot() {
                if (value)
                    database->ReleaseSnapshot(value);
            }
        } snapshot{database.get(), database->GetSnapshot()};
        rocksdb::ReadOptions read;
        read.snapshot = snapshot.value;
        read.fill_cache = false;
        std::string format, instance, encoded, count;
        auto status = database->Get(read, kFormatKey, &format);
        if (!status.ok() || (format != kFormatVersion && format != kMultiQueueFormatVersion)) {
            return EC_CORRUPTION;
        }
        status = database->Get(read, kInstanceKey, &instance);
        if (!status.ok() || instance != instance_id) {
            return EC_MISMATCH;
        }
        if (const auto error = CheckCheckpointBaseline(*database, read); error != EC_OK) {
            return error;
        }
        status = database->Get(read, kRecoveryOriginKey, &encoded);
        if (!status.ok()) {
            return StatusCode(status);
        }
        FieldMap fields;
        MetadataReplicationOrigin origin;
        if (!rocks_meta_detail::DecodeFields(encoded, &fields) || !RecoveryOriginFromFields(fields, origin) ||
            origin.lane_count == 0 || origin.lane_count > kMaxQueueCount ||
            !ValidRecoveryOrigin(origin, instance_id, origin.lane_count)) {
            return EC_CORRUPTION;
        }
        uint64_t stored_lanes = 1;
        if (format == kMultiQueueFormatVersion) {
            status = database->Get(read, kQueueCountKey, &count);
            if (!status.ok() || !Impl::DecodeUnsigned(count, stored_lanes)) {
                return EC_CORRUPTION;
            }
        }
        if (stored_lanes != origin.lane_count) {
            return EC_CORRUPTION;
        }
        out = std::move(origin);
        return EC_OK;
    } catch (...) {
        return EC_IO_ERROR;
    }
}

ErrorCode MetaRocksBackend::ReadRecoveryOrigin(MetadataReplicationOrigin &out) noexcept {
    out = {};
    if (impl_->state->checkpoint_incomplete.load()) {
        return EC_MISMATCH;
    }
    try {
        FieldMap fields;
        const auto error = impl_->Read(kRecoveryOriginKey, fields);
        if (error != EC_OK) {
            return error;
        }
        MetadataReplicationOrigin decoded;
        if (!RecoveryOriginFromFields(fields, decoded) ||
            !ValidRecoveryOrigin(decoded, impl_->state->instance, impl_->lanes.size())) {
            return EC_CORRUPTION;
        }
        out = std::move(decoded);
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::SubmitRecoveryOrigin(const MetadataReplicationOrigin &origin) noexcept {
    try {
        auto &runtime = *impl_->state;
        std::shared_lock lock(runtime.lifecycle_mutex);
        if (runtime.pid != getpid() || !ValidRecoveryOrigin(origin, runtime.instance, impl_->lanes.size())) {
            return EC_BADARGS;
        }
        if (const auto error = runtime.Health(); error != EC_OK) {
            return error;
        }
        auto job = std::make_shared<Impl::Job>();
        job->entries.resize(1);
        job->entries.front().key = kRecoveryOriginKey;
        if (!rocks_meta_detail::EncodeFields(RecoveryOriginFields(origin), &job->entries.front().payload)) {
            return EC_BADARGS;
        }
        job->bytes = sizeof(Impl::Job) + sizeof(Impl::Entry) + job->entries.front().payload.capacity() + 128;
        // One identity marker per transition must not be dropped behind a full backup queue.
        return impl_->Enqueue(impl_->lanes.front(), job, true);
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::SubmitReplicationRebase(const MetadataReplicationOrigin &origin) noexcept {
    auto &runtime = *impl_->state;
    const auto fail = [&](ErrorCode ec) {
        // A partial submission must also wake writers already waiting on lane zero.
        runtime.Fail(ec);
        runtime.NotifyAll();
        return ec;
    };
    try {
        std::unique_lock lock(runtime.lifecycle_mutex);
        if (const auto ec = runtime.Health(); ec != EC_OK) {
            return ec;
        }
        if (runtime.replication_sealed || !ValidRecoveryOrigin(origin, runtime.instance, impl_->lanes.size())) {
            return fail(EC_BADARGS);
        }
        auto rebase = std::make_shared<Impl::Rebase>();
        if (auto ec = PrepareReplicationRebase(origin, rebase->batch); ec != EC_OK) {
            return fail(ec);
        }
        // Exclusive admission keeps these positions stable without waiting for disk I/O.
        for (const auto &lane : impl_->lanes) {
            if (lane->accepted == std::numeric_limits<uint64_t>::max()) {
                return fail(EC_OUT_OF_RANGE);
            }
            rebase->markers.push_back(lane->accepted + 1);
            auto status = rebase->batch.Put(lane->sequence_key, std::to_string(rebase->markers.back()));
            if (!status.ok()) {
                return fail(StatusCode(status));
            }
        }
        runtime.replication_history = origin.history_id;
        for (auto it = impl_->lanes.rbegin(); it != impl_->lanes.rend(); ++it) {
            auto job = std::make_shared<Impl::Job>();
            job->rebase = rebase;
            if (auto ec = impl_->Enqueue(*it, job, true); ec != EC_OK) {
                return fail(ec);
            }
        }
        return EC_OK;
    } catch (...) {
        return fail(EC_ERROR);
    }
}

ErrorCode MetaRocksBackend::RebaseReplication(const MetadataReplicationOrigin &origin,
                                              const std::vector<uint64_t> &memory_start) noexcept {
    try {
        auto &runtime = *impl_->state;
        std::unique_lock lock(runtime.lifecycle_mutex);
        if (runtime.pid != getpid() || memory_start.size() != impl_->lanes.size() ||
            !ValidRecoveryOrigin(origin, runtime.instance, impl_->lanes.size())) {
            return EC_BADARGS;
        }
        if (const auto error = runtime.Health(); error != EC_OK) {
            return error;
        }
        for (const auto &lane : impl_->lanes) {
            std::lock_guard queue_lock(lane->mutex);
            if (!lane->queue.empty() || lane->accepted != lane->durable) {
                return EC_MISMATCH;
            }
        }
        rocksdb::WriteBatch batch;
        if (auto ec = PrepareReplicationRebase(origin, batch); ec != EC_OK) {
            return ec;
        }
        rocksdb::WriteOptions options;
        options.sync = true;
        const auto error = StatusCode(runtime.database->Write(options, &batch));
        if (error != EC_OK) {
            return error;
        }
        runtime.replication_history = origin.history_id;
        runtime.replication_sealed = false;
        for (const auto &lane : impl_->lanes) {
            lane->replication_durable = 0;
        }
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::ScanRecoveryRecords(size_t batch_size, const RecoveryBatch &callback) noexcept {
    try {
        if (!callback) {
            return EC_BADARGS;
        }
        return ScanRecoveryRecords(batch_size, {}, [&](size_t, const auto &keys, const auto &locations, const auto &properties) {
            return callback(keys, locations, properties);
        });
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaRocksBackend::ScanRecoveryRecords(size_t batch_size,
                                               const RecoveryScanOptions &scan,
                                               const PartitionedRecoveryBatch &callback) noexcept {
    try {
        if (batch_size == 0 || batch_size > 65536 || !callback || scan.workers == 0 ||
            scan.workers > kMaxRecoveryScanWorkers || (scan.workers > 1 && !scan.partition)) {
            return EC_BADARGS;
        }
        auto &runtime = *impl_->state;
        std::shared_lock lock(runtime.lifecycle_mutex);
        if (const auto error = runtime.Health(); error != EC_OK) {
            return error;
        }
        if (runtime.checkpoint_incomplete.load()) {
            return EC_MISMATCH;
        }
        struct Snapshot {
            rocksdb::DB *database;
            const rocksdb::Snapshot *value;
            ~Snapshot() {
                if (value)
                    database->ReleaseSnapshot(value);
            }
        } snapshot{runtime.database.get(), runtime.database->GetSnapshot()};
        if (!snapshot.value) {
            return EC_IO_ERROR;
        }
        rocksdb::ReadOptions options;
        options.snapshot = snapshot.value;
        options.fill_cache = false;
        std::unique_ptr<rocksdb::Iterator> iterator(runtime.database->NewIterator(options));
        struct Decoded {
            explicit Decoded(size_t count) {
                keys.reserve(count);
                locations.reserve(count);
                properties.reserve(count);
            }
            KeyVector keys;
            CacheLocationMapVector locations;
            PropertyMapVector properties;
        };
        auto decode = [&](Decoded &batch, KeyType key, std::string_view value) {
            FieldMap fields;
            if (!rocks_meta_detail::DecodeFields(value, &fields)) {
                return EC_CORRUPTION;
            }
            if (fields.empty()) {
                return EC_OK;
            }
            batch.keys.push_back(key);
            batch.locations.emplace_back();
            batch.properties.emplace_back();
            return impl_->codec.DeserializeFieldMap(fields, batch.locations.back(), &batch.properties.back());
        };
        auto emit = [&](size_t id, const Decoded &batch) {
            return batch.keys.empty() ? EC_OK : callback(id, batch.keys, batch.locations, batch.properties);
        };
        // Keep the serial path zero-copy. A single value larger than the staging
        // budget also uses this path, with no other partitions outstanding.
        Decoded direct(scan.workers == 1 ? batch_size : 1);
        size_t direct_records = 0;
        auto emit_direct = [&](size_t id) {
            if (scan.cancelled && scan.cancelled()) {
                return EC_MISMATCH;
            }
            const auto result = emit(id, direct);
            direct_records = 0;
            direct.keys.clear();
            direct.locations.clear();
            direct.properties.clear();
            return result;
        };

        iterator->Seek("K");
        if (scan.workers == 1) {
            for (; iterator->Valid() && iterator->key().starts_with("K"); iterator->Next()) {
                KeyType key = 0;
                if (!DecodeKey(iterator->key().ToStringView(), key)) {
                    return EC_CORRUPTION;
                }
                if (const auto ec = decode(direct, key, iterator->value().ToStringView()); ec != EC_OK) {
                    return ec;
                }
                // Empty FieldMaps still count toward the cancellation interval.
                if (++direct_records == batch_size) {
                    if (const auto ec = emit_direct(0); ec != EC_OK) {
                        return ec;
                    }
                }
            }
            if (!iterator->status().ok()) {
                return StatusCode(iterator->status());
            }
            return direct_records == 0 ? EC_OK : emit_direct(0);
        }

        // One iterator and two bounded arenas. While N partitions decode and
        // install the current wave, a single task reads the next wave. Only one
        // wave can reach callbacks at a time. Total staged payload <= 2 x 8 MiB.
        constexpr size_t kWaveBytes = 8u << 20;
        struct Record {
            KeyType key;
            size_t offset;
            size_t size;
        };
        struct Wave {
            std::vector<Record> records;
            std::string arena;
            bool oversized = false;
            bool last = false;
        } current, next;
        const auto read_wave = [&](Wave &wave) -> ErrorCode {
            wave.records.clear();
            wave.arena.clear();
            wave.oversized = false;
            wave.last = false;
            while (iterator->Valid() && iterator->key().starts_with("K") && wave.records.size() < batch_size) {
                const auto value = iterator->value().ToStringView();
                if (!wave.records.empty() && value.size() > kWaveBytes - wave.arena.size()) {
                    break;
                }
                KeyType key = 0;
                if (!DecodeKey(iterator->key().ToStringView(), key)) {
                    return EC_CORRUPTION;
                }
                wave.records.push_back({key, wave.arena.size(), value.size()});
                if (value.size() > kWaveBytes) {
                    // Leave the iterator on this record. After the barrier the
                    // caller decodes its borrowed slice before advancing.
                    wave.oversized = true;
                    return EC_OK;
                }
                wave.arena.append(value.data(), value.size());
                iterator->Next();
            }
            wave.last = !iterator->Valid() || !iterator->key().starts_with("K");
            return iterator->status().ok() ? EC_OK : StatusCode(iterator->status());
        };
        if (const auto ec = read_wave(current); ec != EC_OK) {
            return ec;
        }
        std::vector<std::vector<Record>> partitions(scan.workers);
        const size_t tasks = scan.workers + 1;
        QueryExecutor executor(tasks, /*parallel_threshold=*/2, /*chunk_size=*/1, tasks);
        while (!current.records.empty()) {
            if (current.oversized) {
                const auto key = current.records.front().key;
                const size_t id = scan.partition(key);
                if (id >= scan.workers) {
                    return EC_BADARGS;
                }
                if (const auto ec = decode(direct, key, iterator->value().ToStringView()); ec != EC_OK) {
                    return ec;
                }
                if (const auto ec = emit_direct(id); ec != EC_OK) {
                    return ec;
                }
                iterator->Next();
                if (const auto ec = read_wave(current); ec != EC_OK) {
                    return ec;
                }
                continue;
            }
            if (scan.cancelled && scan.cancelled()) {
                return EC_MISMATCH;
            }
            for (auto &partition : partitions) {
                partition.clear();
            }
            for (const auto &record : current.records) {
                const auto id = scan.partition(record.key);
                if (id >= scan.workers) {
                    return EC_BADARGS;
                }
                partitions[id].push_back(record);
            }
            std::atomic<ErrorCode> failure{EC_OK};
            ErrorCode next_error = EC_OK;
            const auto process = [&](size_t task) -> ErrorCode {
                if (task == 0) {
                    if (!current.last) {
                        next_error = read_wave(next);
                    }
                    return EC_OK;
                }
                const auto id = task - 1;
                const auto &records = partitions[id];
                Decoded batch(records.size());
                for (const auto &record : records) {
                    if (failure.load(std::memory_order_relaxed) != EC_OK) {
                        return EC_OK;
                    }
                    const std::string_view value(current.arena.data() + record.offset, record.size);
                    if (const auto ec = decode(batch, record.key, value); ec != EC_OK) {
                        return ec;
                    }
                }
                return failure.load(std::memory_order_relaxed) == EC_OK ? emit(id, batch) : EC_OK;
            };
            const bool done = executor.ParallelFor(tasks, [&](size_t begin, size_t end) {
                for (size_t task = begin; task < end && failure.load(std::memory_order_relaxed) == EC_OK; ++task) {
                    ErrorCode result = EC_ERROR;
                    try {
                        result = process(task);
                    } catch (...) {
                        result = EC_ERROR;
                    }
                    if (result != EC_OK) {
                        auto expected = EC_OK;
                        failure.compare_exchange_strong(expected, result);
                        return;
                    }
                }
            });
            // ParallelFor drains the reader and all active callbacks even on
            // failure. A prefetched batch is never dispatched after an error.
            if (!done || failure.load() != EC_OK) {
                return done ? failure.load() : EC_ERROR;
            }
            if (current.last || next_error != EC_OK) {
                return next_error;
            }
            std::swap(current, next);
        }
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

} // namespace kv_cache_manager
