#include "src/master/service/replication/metadata_bootstrap.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <grpcpp/grpcpp.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/common/string_util.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/query_executor.h"
#include "src/master/meta/utils.h"
#include "src/master/protocol/protobuf/metadata_replication.grpc.pb.h"
#include "src/master/service/replication/metadata_replication_codec.h"
#include "src/master/service/replication/metadata_volume.h"

namespace kv_cache_manager {
namespace {
namespace wire = proto::replication;
using Clock = std::chrono::steady_clock;
using Controller = MetadataReplicationController;
using Failure = MetadataRecoveryFailure;
using namespace metadata_replication_detail;

void Status(wire::Status &out, wire::ReplicationStatus code, const std::string &error = {}) {
    out.set_code(code);
    out.set_message(error);
}

class ScopeExit {
public:
    explicit ScopeExit(std::function<void()> rollback) : rollback_(std::move(rollback)) {}
    ~ScopeExit() {
        if (rollback_) {
            try {
                rollback_();
            } catch (...) {}
        }
    }
    void Commit() { rollback_ = {}; }

private:
    std::function<void()> rollback_;
};

class StagingDirectory {
public:
    StagingDirectory(const Controller::Options &options, const std::string &process_id)
        : base_(options.recovery_work_directory.empty() ? std::filesystem::temp_directory_path()
                                                        : std::filesystem::path(options.recovery_work_directory)) {
        const auto &group = options.group_id;
        const auto &baseline = options.baseline_id;
        prefix_ = "metadata-bootstrap-v1-" + StringUtil::Uint64ToHex(Hash64(group.data(), group.size(), 0)) + "-" +
                  StringUtil::Uint64ToHex(Hash64(baseline.data(), baseline.size(), 0)) + "-";
        if (!std::filesystem::is_directory(base_))
            std::filesystem::create_directories(base_);
        // Keep cleanup on the original volume even if the TMPDIR symlink changes.
        base_ = std::filesystem::canonical(base_);
        const auto suffix = std::to_string(getpid()) + "-" + process_id;
        const auto pending = base_ / ("metadata-bootstrap-" + suffix);
        if (mkdir(pending.c_str(), 0700) != 0)
            throw std::system_error(errno, std::generic_category(), "create metadata staging directory");
        ScopeExit rollback([&] { rmdir(pending.c_str()); });
        // Only publish a reclaimable name after locking the directory. Legacy
        // processes also use the unversioned form and must never be swept.
        root = base_ / (prefix_ + suffix);
        const int fd = Lock(pending);
        if (fd < 0) {
            KVCM_LOG_WARN("metadata staging locks unavailable, disabling crash cleanup for this directory");
            root = pending;
        } else {
            ScopeExit release([fd] { close(fd); });
            if (std::filesystem::exists(root))
                throw std::runtime_error("metadata staging directory already exists");
            std::filesystem::rename(pending, root);
            lock_ = fd;
            release.Commit();
        }
        rollback.Commit();
    }

    ~StagingDirectory() { Close(); }
    StagingDirectory(const StagingDirectory &) = delete;
    StagingDirectory &operator=(const StagingDirectory &) = delete;

    void Close() noexcept {
        if (closed_)
            return;
        closed_ = true;
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
        if (lock_ >= 0)
            close(lock_);
    }

    void ReclaimAbandoned() const {
        std::error_code ec;
        for (std::filesystem::directory_iterator it(base_, ec), end; !ec && it != end; it.increment(ec)) {
            const auto &path = it->path();
            const auto name = path.filename().string();
            if (path == root || name.compare(0, prefix_.size(), prefix_) != 0)
                continue;
            const auto separator = name.find_first_not_of("0123456789", prefix_.size());
            if (separator == std::string::npos || separator == prefix_.size() || name[separator] != '-' ||
                name.size() - separator != 33 ||
                name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789", separator + 1) != std::string::npos)
                continue;
            const int fd = Lock(path);
            if (fd < 0)
                continue;
            ScopeExit release([fd] { close(fd); });
            std::error_code error;
            std::filesystem::remove_all(path, error);
            if (error)
                KVCM_LOG_WARN("failed to clean abandoned metadata staging directory, error=%d", error.value());
        }
    }

    std::filesystem::path root;

private:
    static int Lock(const std::filesystem::path &path) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW);
        if (fd < 0)
            return -1;
        struct stat info {};
        if (fstat(fd, &info) == 0 && info.st_uid == geteuid() && !(info.st_mode & (S_IRWXG | S_IRWXO)) &&
            flock(fd, LOCK_EX | LOCK_NB) == 0)
            return fd;
        close(fd);
        return -1;
    }

    std::filesystem::path base_;
    std::string prefix_;
    int lock_ = -1;
    bool closed_ = false;
};

bool SafeName(const std::string &name) {
    return !name.empty() && name != "." && name != ".." && name.size() <= 255 && name.find('/') == std::string::npos &&
           name.find('\\') == std::string::npos && name.find('\0') == std::string::npos;
}

bool ValidEndpoint(const std::string &endpoint) {
    return !endpoint.empty() && endpoint.size() <= 1024 && endpoint.find(':') != std::string::npos &&
           endpoint.find_first_of("/\\\r\n\t ") == std::string::npos && endpoint.find('\0') == std::string::npos;
}

bool HasSnapshotSpace(const Controller::Options &options,
                      uint64_t bytes,
                      const std::string &download = {},
                      bool downloaded = false) {
    MetadataVolume work;
    const uint64_t reserve = options.recovery_min_free_bytes;
    if (!download.empty() &&
        (!work.Read(download) || work.available < reserve || (!downloaded && work.available - reserve < bytes)))
        return false;
    if (options.recovery_target_directory.empty())
        return true;
    MetadataVolume target;
    if (!target.Read(options.recovery_target_directory) || target.available < reserve)
        return false;
    // A private download can be moved on the same filesystem. Restore checks
    // the actual target again before making a copy on EXDEV (e.g. bind mounts).
    const bool shared = !download.empty() && work.device == target.device;
    return (shared && downloaded) || target.available - reserve >= bytes;
}

bool CanResume(const MetadataReplicationWindowStats &stats, const std::vector<uint64_t> &memory) {
    if (memory.empty() || memory.size() != stats.lanes.size())
        return false;
    return std::all_of(stats.lanes.begin(), stats.lanes.end(), [&](const auto &lane) {
        // Temporary inbox receipts from an abandoned recovery must never substitute for M.
        return lane.lane_id < memory.size() && memory[lane.lane_id] == lane.acknowledged_sequence &&
               lane.acknowledged_sequence <= lane.published_sequence &&
               lane.first_available_sequence <= lane.acknowledged_sequence + 1;
    });
}

std::vector<uint64_t> Published(const MetadataReplicationStreamSpec &spec,
                                const MetadataReplicationWindowStats &stats) {
    if (!stats.active || stats.capture_failed || stats.lanes.size() != spec.origin.lane_count)
        return {};
    std::vector<uint64_t> result(stats.lanes.size());
    for (const auto &lane : stats.lanes) {
        if (lane.lane_id >= result.size())
            return {};
        result[lane.lane_id] = lane.published_sequence;
    }
    return result;
}

std::vector<uint64_t> Published(const MetadataReplicationStreamSpec &spec) {
    return Published(spec, spec.buffer->Stats(spec.origin.instance_id));
}
} // namespace

struct MetadataBootstrap::Impl {
    enum class ExportState {
        kNone,
        kPending,
        kRunning,
        kReady,
        kFailed
    };
    struct LoadProgress {
        uint64_t scanned = 0;
        std::vector<uint64_t> applied;

        bool Advance(uint32_t lane, uint64_t keys, uint64_t sequence) {
            if (keys <= scanned && sequence <= applied[lane])
                return false;
            scanned = std::max(scanned, keys);
            applied[lane] = std::max(applied[lane], sequence);
            return true;
        }
    };
    struct Export {
        MetadataReplicationStreamSpec spec;
        std::string previous_copy_id;
        std::vector<uint64_t> start;
        std::vector<uint64_t> offered;
        std::optional<uint32_t> consumer_slot;
        std::vector<MetadataReplicationBuffer::ConsumerGeneration> cursors;
        std::vector<uint64_t> received;
        std::vector<uint64_t> target;
        ExportState state = ExportState::kNone;
        std::shared_ptr<const MetadataCheckpoint> checkpoint;
        std::unordered_map<std::string, uint64_t> file_offsets;
        uint64_t sent_bytes = 0;
        LoadProgress load;
    };
    struct Source {
        std::string token;
        uint64_t transport_token = 0;
        std::string request_id;
        std::string endpoint;
        std::string process_id;
        std::string directory;
        std::atomic<Clock::time_point> deadline{};
        std::atomic<int64_t> last_activity_us{0};
        std::atomic<bool> revoked{false};
        std::vector<Export> instances;
    };
    struct Client {
        enum class Terminal {
            kRunning,
            kSucceeded,
            kCancelled
        };
        std::atomic<Terminal> terminal{Terminal::kRunning};
        std::string token;
        std::string endpoint;
        std::string directory;
        std::atomic<Clock::time_point> deadline{};
        std::vector<MetadataReplicationOrigin> origins;
        std::shared_ptr<const std::vector<std::pair<std::string, std::string>>> cancellable;
        std::atomic<bool> cancelled{false};
        std::atomic<Failure> pull_failure{Failure::kNone};
        std::atomic<bool> pull_stopped{false};
        std::mutex mutex;
        std::unordered_set<grpc::ClientContext *> calls;
        std::unique_ptr<wire::MetadataReplicationService::Stub> stub;
    };

    Controller::Options options;
    Controller::RecoveryCallbacks callbacks;
    Hooks hooks;
    std::string process_id = hooks.receiver_process_id.empty() ? StringUtil::GenerateRandomString(32)
                                                              : hooks.receiver_process_id;
    StagingDirectory staging;
    mutable std::mutex source_mutex;
    std::condition_variable source_wake;
    std::shared_ptr<Source> source;
    std::shared_ptr<Source> completed_source;
    std::unordered_map<std::string, std::shared_ptr<Source>> completed_peers;
    std::vector<std::shared_ptr<Source>> retired;
    std::thread exporter;
    mutable std::mutex client_mutex;
    std::mutex client_lifecycle;
    std::mutex completion_hook_mutex;
    std::function<void(bool)> completion_hook;
    std::shared_ptr<Client> client;
    std::thread client_worker;
    Controller::RecoverySnapshot snapshot;
    Clock::time_point attempt_started;
    std::atomic<uint64_t> downloaded_bytes{0};
    std::shared_ptr<const std::vector<MetadataReplicationOrigin>> admitted;
    std::atomic<bool> stopped{false};

    Impl(Controller::Options opts, Controller::RecoveryCallbacks cb, Hooks value)
        : options(std::move(opts)), callbacks(std::move(cb)), hooks(std::move(value)), staging(options, process_id) {
        exporter = std::thread([this] { ExportLoop(); });
    }

    static int64_t NowUs() {
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
    }

    // Concurrent files and the replay monitor can make progress together. A late completion must
    // neither shorten another worker's deadline nor revive an expired attempt.
    void Advance(std::atomic<Clock::time_point> &deadline) const {
        auto previous = deadline.load();
        const auto now = Clock::now();
        const auto next = now + std::chrono::milliseconds(options.recovery_timeout_ms);
        while (now < previous && previous < next && !deadline.compare_exchange_weak(previous, next)) {}
    }

    bool Current(const std::shared_ptr<Source> &session) const {
        const auto idle_limit_us = std::max<int64_t>(5000, options.rpc_timeout_ms * 4) * 1000;
        if (!session || session->revoked.load() || stopped.load() || Clock::now() >= session->deadline.load() ||
            !callbacks.validate_primary || NowUs() - session->last_activity_us.load() >= idle_limit_us)
            return false;
        for (const auto &entry : session->instances) {
            if (!callbacks.validate_primary(entry.spec.origin))
                return false;
        }
        return true;
    }

    std::shared_ptr<Source> Find(const std::string &token) const {
        auto session = std::atomic_load(&source);
        if (!session || session->token != token || !Current(session))
            return nullptr;
        session->last_activity_us.store(NowUs());
        return session;
    }

    Export *FindExport(Source &session, const std::string &id) {
        const auto it = std::find_if(session.instances.begin(), session.instances.end(), [&](const auto &entry) {
            return entry.spec.origin.instance_id == id;
        });
        return it == session.instances.end() ? nullptr : &*it;
    }

    void ExportLoop() {
        staging.ReclaimAbandoned();
        while (!stopped.load()) {
            std::shared_ptr<Source> session;
            size_t index = 0;
            bool found = false;
            std::vector<std::shared_ptr<Source>> cleanup;
            {
                std::unique_lock lock(source_mutex);
                source_wake.wait_for(lock, std::chrono::milliseconds(100), [&] {
                    const auto value = std::atomic_load(&source);
                    return stopped.load() || !retired.empty() ||
                           (value && std::any_of(value->instances.begin(), value->instances.end(), [](const auto &e) {
                                return e.state == ExportState::kPending;
                            }));
                });
                cleanup.swap(retired);
                session = std::atomic_load(&source);
                if (session && !Current(session)) {
                    session->revoked.store(true);
                    std::atomic_store(&source, std::shared_ptr<Source>{});
                    cleanup.push_back(session);
                    if (hooks.abandon_source)
                        hooks.abandon_source(session->transport_token);
                    session.reset();
                }
                if (session) {
                    for (index = 0; index < session->instances.size(); ++index) {
                        if (session->instances[index].state == ExportState::kPending) {
                            session->instances[index].state = ExportState::kRunning;
                            found = true;
                            break;
                        }
                    }
                }
            }
            for (const auto &old : cleanup) {
                std::error_code ignored;
                std::filesystem::remove_all(old->directory, ignored);
            }
            if (!found || !session)
                continue;
            MetadataCheckpoint checkpoint;
            ErrorCode ec = EC_ERROR;
            try {
                const auto path = (std::filesystem::path(session->directory) / std::to_string(index)).string();
                if (callbacks.create_checkpoint)
                    ec = callbacks.create_checkpoint(session->instances[index].spec.origin, path, checkpoint);
            } catch (...) {}
            auto target = Published(session->instances[index].spec);
            std::lock_guard lock(source_mutex);
            auto &entry = session->instances[index];
            if (ec == EC_OK && Current(session) && target.size() == entry.spec.origin.lane_count) {
                entry.checkpoint = std::make_shared<const MetadataCheckpoint>(std::move(checkpoint));
                entry.target = std::move(target);
                entry.state = ExportState::kReady;
                Advance(session->deadline);
            } else {
                entry.state = ExportState::kFailed;
            }
        }
    }

    bool Live(const std::shared_ptr<Client> &work) const {
        return !stopped.load() && !work->cancelled.load() && work->pull_failure.load() == Failure::kNone &&
               Clock::now() < work->deadline.load();
    }

    void WaitForRetry(const std::shared_ptr<Client> &work) const {
        const auto until =
            std::min(work->deadline.load(), Clock::now() + std::chrono::milliseconds(options.retry_interval_ms));
        while (Live(work) && Clock::now() < until) {
            std::this_thread::sleep_until(std::min(until, Clock::now() + std::chrono::milliseconds(100)));
        }
    }

    template <typename Call>
    bool Rpc(const std::shared_ptr<Client> &work, Call call, bool finishing = false) {
        grpc::ClientContext context;
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(work->deadline.load() - Clock::now()).count();
        const auto timeout = finishing ? std::min<int64_t>(1000, options.rpc_timeout_ms)
                                       : std::min<int64_t>(options.rpc_timeout_ms, std::max<int64_t>(1, remaining));
        context.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout));
        {
            std::lock_guard lock(work->mutex);
            if (!finishing && !Live(work))
                return false;
            work->calls.insert(&context);
        }
        grpc::Status result;
        try {
            result = call(context);
        } catch (...) {
            std::lock_guard lock(work->mutex);
            work->calls.erase(&context);
            throw;
        }
        std::lock_guard lock(work->mutex);
        work->calls.erase(&context);
        return result.ok();
    }

    void CancelClient(const std::shared_ptr<Client> &work) {
        if (!work)
            return;
        auto expected = Client::Terminal::kRunning;
        const bool cancel_store = work->terminal.compare_exchange_strong(expected, Client::Terminal::kCancelled);
        if (!cancel_store && expected != Client::Terminal::kSucceeded)
            return;
        work->cancelled.store(true);
        {
            std::lock_guard lock(work->mutex);
            for (auto *call : work->calls)
                call->TryCancel();
        }
        const auto cancellable = std::atomic_load(&work->cancellable);
        if (cancel_store && cancellable) {
            for (const auto &[id, token] : *cancellable) {
                try {
                    callbacks.cancel(id, token);
                } catch (...) {}
            }
        }
    }

    void FailPull(const std::shared_ptr<Client> &work, Failure failure = Failure::kReplay) {
        if (work->cancelled.load())
            return;
        work->pull_failure.store(failure);
        CancelClient(work);
    }

    void PullLoop(const std::shared_ptr<Client> &work) {
        ScopeExit cancelled([this, work] {
            if (!work->pull_stopped.load())
                FailPull(work);
        });
        try {
            std::vector<LoadProgress> progress(work->origins.size());
            for (size_t i = 0; i < progress.size(); ++i)
                progress[i].applied.resize(work->origins[i].lane_count);
            while (Live(work) && !work->pull_stopped.load()) {
                bool advanced = false;
                for (size_t i = 0; i < work->origins.size(); ++i) {
                    const auto &origin = work->origins[i];
                    if (!Live(work))
                        return;
                    if (!callbacks.validate_recovery_source(origin)) {
                        FailPull(work, Failure::kSource);
                        return;
                    }
                    const auto local = callbacks.progress(origin.instance_id, work->token);
                    if (local.failed || local.received.size() != origin.lane_count ||
                        local.memory.size() != origin.lane_count) {
                        FailPull(work, Failure::kInbox);
                        return;
                    }
                    for (uint32_t lane = 0; lane < origin.lane_count && Live(work); ++lane) {
                        wire::PullRecoveryRequest request;
                        request.set_recovery_token(work->token);
                        request.set_instance_id(origin.instance_id);
                        request.set_lane_id(lane);
                        const auto received = local.received[lane];
                        request.set_received_sequence(received);
                        // Inbox receipt can advance while the baseline is stuck. Only scan and replay
                        // of the unfinished instance count as progress in the local store.
                        if (!local.complete) {
                            request.set_scanned_keys(local.scanned_keys);
                            request.set_applied_sequence(local.memory[lane]);
                            if (progress[i].Advance(lane, local.scanned_keys, local.memory[lane]))
                                Advance(work->deadline);
                        }
                        wire::PullRecoveryResponse response;
                        if (!Rpc(work,
                                 [&](auto &context) { return work->stub->PullRecovery(&context, request, &response); }))
                            continue;
                        if (response.status().code() != wire::OK) {
                            KVCM_LOG_WARN("recovery pull rejected lane[%u] code[%d] received[%llu]",
                                          lane, static_cast<int>(response.status().code()),
                                          static_cast<unsigned long long>(received));
                            FailPull(work);
                            return;
                        }
                        if (response.mutations_size() == 0)
                            continue;
                        if (response.first_sequence() != received + 1 ||
                            static_cast<size_t>(response.mutations_size()) > options.max_batch_records ||
                            response.ByteSizeLong() > options.max_batch_bytes) {
                            FailPull(work);
                            return;
                        }
                        std::vector<MetadataMutation> mutations;
                        mutations.reserve(response.mutations_size());
                        for (const auto &value : response.mutations()) {
                            MetadataMutation mutation;
                            if (!DecodeMutation(value, mutation) || HashKey(mutation.key) % origin.lane_count != lane) {
                                FailPull(work);
                                return;
                            }
                            mutations.push_back(std::move(mutation));
                        }
                        if (callbacks.receive(origin.instance_id,
                                              work->token,
                                              lane,
                                              response.first_sequence(),
                                              std::move(mutations)) != EC_OK) {
                            FailPull(work, Failure::kInbox);
                            return;
                        }
                        advanced = true;
                    }
                }
                if (!advanced)
                    std::this_thread::sleep_for(std::chrono::milliseconds(options.retry_interval_ms));
            }
        } catch (...) {
            FailPull(work);
        }
    }

    Failure Download(const std::shared_ptr<Client> &work,
                     const MetadataReplicationOrigin &origin,
                     const wire::RecoveryManifestResponse &manifest,
                     MetadataCheckpoint &checkpoint) {
        checkpoint.directory = (std::filesystem::path(work->directory) / StringUtil::GenerateRandomString(16)).string();
        if (manifest.files_size() == 0 || manifest.files_size() > 100000 ||
            manifest.ByteSizeLong() > kRecoveryMessageBytes)
            return Failure::kInvalidCheckpoint;
        if (::mkdir(checkpoint.directory.c_str(), 0700) != 0)
            return errno == ENOSPC ? Failure::kDiskSpace : Failure::kCheckpoint;
        uint64_t total = 0;
        std::unordered_set<std::string> names;
        for (const auto &file : manifest.files()) {
            if (!SafeName(file.name()) || !names.insert(file.name()).second || file.sha256().size() != 64 ||
                file.size() > options.recovery_max_snapshot_bytes - total)
                return Failure::kInvalidCheckpoint;
            total += file.size();
            checkpoint.files.push_back({file.name(), file.size(), file.sha256()});
        }
        {
            std::lock_guard lock(client_mutex);
            if (total > std::numeric_limits<uint64_t>::max() - snapshot.total_bytes)
                return Failure::kInvalidCheckpoint;
            snapshot.total_bytes += total;
        }
        if (!HasSnapshotSpace(options, total, checkpoint.directory))
            return Failure::kDiskSpace;
        // Up to four independent sequential files (4 x 4 MiB payloads), never
        // concurrent writes to a file. Charge the configured bandwidth once
        // across all workers, including the calling thread.
        const auto workers = std::min<size_t>(4, checkpoint.files.size());
        QueryExecutor executor(workers, 2, 1, workers);
        std::atomic<Failure> failure{Failure::kNone};
        std::mutex rate_mutex;
        auto next_allowed = Clock::now();
        const auto download_file = [&](const auto &file) {
            std::ofstream output(std::filesystem::path(checkpoint.directory) / file.name(), std::ios::binary);
            if (!output)
                return Failure::kCheckpoint;
            uint64_t offset = 0;
            while (offset < file.size()) {
                if (failure.load() != Failure::kNone || !Live(work) || !callbacks.validate_recovery_source(origin))
                    return Failure::kSource;
                wire::RecoveryFileRequest request;
                request.set_recovery_token(work->token);
                request.set_instance_id(origin.instance_id);
                request.set_name(file.name());
                request.set_offset(offset);
                request.set_max_bytes(std::min<uint64_t>(options.recovery_chunk_bytes, file.size() - offset));
                wire::RecoveryFileResponse response;
                const auto begin = Clock::now();
                if (!Rpc(work,
                         [&](auto &context) { return work->stub->ReadRecoveryFile(&context, request, &response); })) {
                    WaitForRetry(work);
                    continue;
                }
                if (response.status().code() != wire::OK || response.data().empty() ||
                    response.data().size() > request.max_bytes())
                    return Failure::kCheckpoint;
                output.write(response.data().data(), response.data().size());
                if (!output)
                    return Failure::kCheckpoint;
                offset += response.data().size();
                downloaded_bytes.fetch_add(response.data().size(), std::memory_order_relaxed);
                Advance(work->deadline);
                if (options.recovery_bytes_per_second != 0) {
                    const auto expected = std::chrono::nanoseconds(response.data().size() * 1000000000ULL /
                                                                   options.recovery_bytes_per_second);
                    Clock::time_point until;
                    {
                        std::lock_guard lock(rate_mutex);
                        next_allowed = std::max(next_allowed, begin) + std::chrono::duration_cast<Clock::duration>(expected);
                        until = next_allowed;
                    }
                    while (failure.load() == Failure::kNone && Live(work) && Clock::now() < until) {
                        const auto remaining = until - Clock::now();
                        if (remaining > Clock::duration::zero())
                            std::this_thread::sleep_for(
                                std::min<Clock::duration>(remaining, std::chrono::milliseconds(100)));
                    }
                }
            }
            output.close();
            if (!output)
                return Failure::kCheckpoint;
            return Failure::kNone;
        };
        const bool done = executor.ParallelFor(checkpoint.files.size(), [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end && failure.load() == Failure::kNone; ++i) {
                Failure result;
                try {
                    result = download_file(manifest.files(static_cast<int>(i)));
                } catch (...) {
                    result = Failure::kCheckpoint;
                }
                if (result != Failure::kNone) {
                    auto expected = Failure::kNone;
                    failure.compare_exchange_strong(expected, result);
                    return;
                }
            }
        });
        if (!done || failure.load() != Failure::kNone)
            return done ? failure.load() : Failure::kCheckpoint;
        if (!Live(work) || !callbacks.validate_recovery_source(origin))
            return Failure::kSource;
        if (MetaRocksBackend::ValidateDownloadedCheckpoint(checkpoint, options.recovery_min_free_bytes) != EC_OK)
            return Failure::kInvalidCheckpoint;
        return HasSnapshotSpace(options, total, checkpoint.directory, true) ? Failure::kNone : Failure::kDiskSpace;
    }

    void RunCompletionHook(bool claimed) {
        std::function<void(bool)> hook;
        {
            std::lock_guard lock(completion_hook_mutex);
            hook = completion_hook;
        }
        if (hook)
            hook(claimed);
    }

    // The client mutex protects attempt boundaries for both local and remote recovery.
    void BeginAttempt() {
        attempt_started = Clock::now();
        ++snapshot.attempts;
        snapshot.state = Controller::RecoveryState::kRunning;
        snapshot.error.clear();
        snapshot.finishing = false;
        snapshot.total_bytes = 0;
        downloaded_bytes.store(0, std::memory_order_relaxed);
    }

    void EndAttempt(Failure failure) {
        snapshot.duration_seconds = std::chrono::duration<double>(Clock::now() - attempt_started).count();
        snapshot.last_failure = failure;
        if (failure == Failure::kNone) {
            snapshot.state = Controller::RecoveryState::kComplete;
            snapshot.consecutive_failures = 0;
            const auto now = std::chrono::system_clock::now().time_since_epoch();
            snapshot.last_success_timestamp_seconds = std::chrono::duration_cast<std::chrono::seconds>(now).count();
        } else {
            snapshot.state = Controller::RecoveryState::kFailed;
            ++snapshot.failures;
            ++snapshot.consecutive_failures;
        }
    }

    void PublishClient(Failure failure, const std::string &error) {
        const bool success = failure == Failure::kNone;
        {
            std::lock_guard lock(client_mutex);
            EndAttempt(failure);
            snapshot.error = success ? std::string{} : error;
            snapshot.finishing = success;
        }
        if (callbacks.finished) {
            try {
                callbacks.finished(success, success ? std::string{} : error);
            } catch (...) {}
        }
    }

    bool FinishSource(const std::shared_ptr<Client> &work) {
        constexpr int64_t budget = 5000;
        work->deadline = Clock::now() + std::chrono::milliseconds(budget);
        try {
            wire::FinishRecoveryRequest request;
            request.set_recovery_token(work->token);
            while (Live(work)) {
                if (!std::all_of(work->origins.begin(), work->origins.end(), [&](const auto &origin) {
                        return callbacks.validate_recovery_source(origin);
                    }))
                    break;
                wire::FinishRecoveryResponse response;
                if (Rpc(work,
                        [&](auto &context) { return work->stub->FinishRecovery(&context, request, &response); }) &&
                    response.status().code() == wire::OK) {
                    return true;
                }
                if (response.status().code() == wire::STALE_SESSION)
                    break;
                const auto until =
                    std::min(work->deadline.load(), Clock::now() + std::chrono::milliseconds(options.retry_interval_ms));
                while (!work->cancelled.load() && !stopped.load() && Clock::now() < until)
                    std::this_thread::sleep_for(
                        std::min<Clock::duration>(until - Clock::now(), std::chrono::milliseconds(100)));
            }
        } catch (...) {}
        return false;
    }

    void ClientLoop(const std::shared_ptr<Client> &work,
                    const std::string &receiver_endpoint,
                    const std::function<void()> &before_begin) {
        bool success = false;
        Failure reason = Failure::kSource;
        std::string error = "recovery cancelled, expired, or source changed";
        std::thread puller;
        try {
            wire::PrepareRecoveryRequest request;
            request.set_group_id(options.group_id);
            request.set_baseline_id(options.baseline_id);
            request.set_receiver_endpoint(receiver_endpoint);
            request.set_receiver_process_id(process_id);
            request.set_request_id(StringUtil::GenerateRandomString(32));
            if (options.local_slot) {
                request.mutable_target()->set_slot(*options.local_slot);
                request.mutable_target()->set_topology_id(options.topology_id);
            }
            wire::PrepareRecoveryResponse prepared;
            while (Live(work)) {
                if (Rpc(work,
                        [&](auto &context) {
                            auto status = work->stub->PrepareRecoveryV2(&context, request, &prepared);
                            if (status.error_code() == grpc::StatusCode::UNIMPLEMENTED)
                                throw std::runtime_error(
                                    "incompatible metadata recovery protocol: upgrade both peers to v2");
                            return status;
                        }) &&
                    prepared.status().code() == wire::OK)
                    break;
                if (callbacks.can_retry_prepare && !callbacks.can_retry_prepare())
                    throw std::runtime_error("recovery source is no longer available");
                WaitForRetry(work);
            }
            if (!Live(work) || prepared.recovery_token().empty() || prepared.recovery_token().size() > 256 ||
                prepared.instances_size() == 0 || prepared.instances_size() > 1024)
                throw std::runtime_error(error);
            if (request.has_target() != prepared.has_target() ||
                (request.has_target() && (prepared.target().slot() != request.target().slot() ||
                                          prepared.target().topology_id() != request.target().topology_id()))) {
                throw std::runtime_error("recovery target was not confirmed");
            }
            work->token = prepared.recovery_token();
            std::unordered_set<std::string> ids;
            std::vector<MetadataReplicationOrigin> validated;
            validated.reserve(prepared.instances_size());
            for (const auto &entry : prepared.instances()) {
                auto origin = DecodeOrigin(entry.origin());
                origin.local_copy_id = request.request_id();
                if (entry.origin().protocol_version() != kReplicationProtocolVersion || !ValidOrigin(origin) ||
                    origin.group_id != options.group_id || origin.baseline_id != options.baseline_id ||
                    origin.registration_fingerprint.empty() ||
                    entry.start_sequences_size() != static_cast<int>(origin.lane_count) ||
                    !ids.insert(origin.instance_id).second || !callbacks.validate_recovery_source(origin))
                    throw std::runtime_error("recovery source identity was rejected");
                validated.push_back(std::move(origin));
            }
            Advance(work->deadline);
            work->origins.reserve(validated.size());
            if (!Live(work))
                throw std::runtime_error(error);
            if (before_begin)
                before_begin();
            for (int i = 0; i < prepared.instances_size(); ++i) {
                const auto &entry = prepared.instances(i);
                const auto &origin = work->origins.emplace_back(std::move(validated[i]));
                std::vector<uint64_t> start(entry.start_sequences().begin(), entry.start_sequences().end());
                if (callbacks.begin(origin, start, work->token) != EC_OK) {
                    reason = Failure::kInbox;
                    throw std::runtime_error("cannot prepare recovery inbox");
                }
                if (!Live(work)) {
                    callbacks.cancel(origin.instance_id, work->token);
                    throw std::runtime_error(error);
                }
            }
            auto cancellable = std::make_shared<std::vector<std::pair<std::string, std::string>>>();
            for (const auto &origin : work->origins)
                cancellable->emplace_back(origin.instance_id, work->token);
            std::atomic_store(
                &work->cancellable,
                std::shared_ptr<const std::vector<std::pair<std::string, std::string>>>(std::move(cancellable)));
            if (!Live(work)) {
                CancelClient(work);
                throw std::runtime_error(error);
            }
            reason = Failure::kInternal;
            puller = std::thread([this, work] { PullLoop(work); });
            for (int i = 0; i < prepared.instances_size(); ++i) {
                reason = Failure::kSource;
                const auto &origin = work->origins[i];
                const auto &entry = prepared.instances(i);
                if (!Live(work))
                    throw std::runtime_error(error);
                const bool use_local =
                    !entry.previous_copy_id().empty() &&
                    callbacks.load_baseline(origin.instance_id, work->token, nullptr, &entry.previous_copy_id()) ==
                        EC_OK;
                wire::RecoveryManifestRequest request;
                request.set_recovery_token(work->token);
                request.set_instance_id(origin.instance_id);
                request.set_use_local_baseline(use_local);
                wire::RecoveryManifestResponse manifest;
                while (Live(work)) {
                    if (!callbacks.validate_recovery_source(origin))
                        break;
                    if (!Rpc(work, [&](auto &context) {
                            return work->stub->GetRecoveryManifest(&context, request, &manifest);
                        })) {
                        WaitForRetry(work);
                        continue;
                    }
                    if (manifest.status().code() == wire::OK)
                        break;
                    if (manifest.status().code() != wire::NOT_READY) {
                        reason = Failure::kCheckpoint;
                        throw std::runtime_error("source cannot export recovery baseline");
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(options.retry_interval_ms));
                }
                if (!Live(work) || manifest.status().code() != wire::OK ||
                    manifest.target_sequences_size() != static_cast<int>(origin.lane_count))
                    throw std::runtime_error(error);
                Advance(work->deadline);
                if (!use_local) {
                    MetadataCheckpoint checkpoint;
                    reason = Download(work, origin, manifest, checkpoint);
                    if (reason == Failure::kDiskSpace)
                        throw std::runtime_error("insufficient or unavailable disk space for recovery");
                    if (reason != Failure::kNone)
                        throw std::runtime_error("cannot download or validate recovery checkpoint");
                    Advance(work->deadline);
                    reason = Failure::kLoad;
                    if (callbacks.load_baseline(origin.instance_id, work->token, &checkpoint, nullptr) != EC_OK)
                        throw std::runtime_error("cannot install or load recovery checkpoint");
                    std::error_code ignored;
                    std::filesystem::remove_all(checkpoint.directory, ignored);
                }
                Advance(work->deadline);
                const std::vector<uint64_t> target(manifest.target_sequences().begin(),
                                                   manifest.target_sequences().end());
                reason = Failure::kSource;
                for (;;) {
                    if (!Live(work) || !callbacks.validate_recovery_source(origin))
                        throw std::runtime_error(error);
                    const auto ec = callbacks.complete(origin.instance_id, work->token, target);
                    if (ec == EC_OK)
                        break;
                    if (ec != EC_TIMEOUT) {
                        reason = Failure::kReplay;
                        throw std::runtime_error("cannot replay recovery inbox");
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(options.retry_interval_ms));
                }
                Advance(work->deadline);
            }
            work->pull_stopped.store(true);
            if (puller.joinable())
                puller.join();
            if (!Live(work) ||
                !std::all_of(work->origins.begin(),
                             work->origins.end(),
                             [&](const auto &origin) { return callbacks.validate_recovery_source(origin); }) ||
                !hooks.admit_receiver || !hooks.admit_receiver(work->origins))
                throw std::runtime_error("recovered receiver role was revoked");
            std::atomic_store(&admitted, std::make_shared<const std::vector<MetadataReplicationOrigin>>(work->origins));
            success = true;
        } catch (const std::filesystem::filesystem_error &failure) {
            reason = failure.code() == std::errc::no_space_on_device ? Failure::kDiskSpace : Failure::kCheckpoint;
            error = failure.what();
        } catch (const std::exception &failure) {
            error = failure.what();
        } catch (...) {
            reason = Failure::kInternal;
            error = "metadata recovery failed";
        }
        if (success && !Live(work)) {
            success = false;
            error = "recovery was revoked during activation";
        }
        if (success) {
            try {
                RunCompletionHook(false);
            } catch (...) {
                success = false;
                reason = Failure::kInternal;
                error = "recovery completion hook failed";
            }
        }
        if (success) {
            auto expected = Client::Terminal::kRunning;
            success = work->terminal.compare_exchange_strong(expected, Client::Terminal::kSucceeded);
            if (success) {
                try {
                    RunCompletionHook(true);
                } catch (...) {}
            } else {
                reason = Failure::kCancelled;
                error = "recovery was cancelled before completion";
            }
        } else {
            if (Clock::now() >= work->deadline.load())
                reason = Failure::kTimeout;
            else if (const auto pull = work->pull_failure.load(); pull != Failure::kNone)
                reason = pull;
            else if (stopped.load() || work->cancelled.load())
                reason = Failure::kCancelled;
            CancelClient(work);
        }
        success = work->terminal.load() == Client::Terminal::kSucceeded;
        if (success) {
            PublishClient(Failure::kNone, {});
            const bool confirmed = FinishSource(work);
            {
                std::lock_guard lock(client_mutex);
                snapshot.finishing = false;
                snapshot.finish_unconfirmed = !confirmed;
            }
            work->cancelled.store(true);
        } else {
            work->cancelled.store(true);
        }
        if (puller.joinable())
            puller.join();
        if (!success) {
            std::atomic_store(&admitted, std::shared_ptr<const std::vector<MetadataReplicationOrigin>>{});
            for (const auto &origin : work->origins) {
                try {
                    callbacks.cancel(origin.instance_id, work->token);
                } catch (...) {}
            }
            if (!work->token.empty()) {
                wire::FinishRecoveryRequest cancel;
                cancel.set_recovery_token(work->token);
                cancel.set_cancel(true);
                wire::FinishRecoveryResponse ignored;
                Rpc(
                    work, [&](auto &context) { return work->stub->FinishRecovery(&context, cancel, &ignored); }, true);
            }
        }
        std::error_code ignored;
        std::filesystem::remove_all(work->directory, ignored);
        if (!success)
            PublishClient(reason, error);
    }
};

MetadataBootstrap::MetadataBootstrap(Controller::Options options, Controller::RecoveryCallbacks callbacks, Hooks hooks)
    : impl_(std::make_unique<Impl>(std::move(options), std::move(callbacks), std::move(hooks))) {}
MetadataBootstrap::~MetadataBootstrap() { Stop(); }

bool MetadataBootstrap::Start(const std::string &source_endpoint,
                              const std::string &receiver_endpoint,
                              std::function<void()> before_begin) {
    std::lock_guard lifecycle(impl_->client_lifecycle);
    std::unique_lock lock(impl_->client_mutex);
    if (impl_->stopped.load() || impl_->snapshot.state == Controller::RecoveryState::kRunning ||
        !ValidEndpoint(source_endpoint) || !ValidEndpoint(receiver_endpoint) ||
        impl_->options.recovery_timeout_ms <= 0 || impl_->options.recovery_chunk_bytes == 0 ||
        impl_->options.recovery_chunk_bytes > (4u << 20) || !impl_->callbacks.validate_recovery_source ||
        !impl_->callbacks.begin || !impl_->callbacks.receive || !impl_->callbacks.progress ||
        !impl_->callbacks.load_baseline || !impl_->callbacks.complete || !impl_->callbacks.cancel)
        return false;
    if (impl_->client_worker.joinable()) {
        if (impl_->client_worker.get_id() == std::this_thread::get_id())
            return false;
        const auto previous = impl_->client;
        lock.unlock();
        impl_->CancelClient(previous);
        impl_->client_worker.join();
        lock.lock();
        if (impl_->stopped.load() || impl_->snapshot.state == Controller::RecoveryState::kRunning)
            return false;
    }
    auto work = std::make_shared<Impl::Client>();
    work->endpoint = source_endpoint;
    work->deadline = Clock::now() + std::chrono::milliseconds(impl_->options.recovery_timeout_ms);
    work->directory = (impl_->staging.root / ("receive-" + StringUtil::GenerateRandomString(16))).string();
    impl_->BeginAttempt();
    impl_->snapshot.finish_unconfirmed = false;
    std::atomic_store(&impl_->admitted, std::shared_ptr<const std::vector<MetadataReplicationOrigin>>{});
    try {
        std::filesystem::create_directories(work->directory);
        work->stub =
            wire::MetadataReplicationService::NewStub(metadata_replication_detail::RecoveryChannel(source_endpoint));
        impl_->client = work;
        impl_->client_worker =
            std::thread(&Impl::ClientLoop, impl_.get(), work, receiver_endpoint, std::move(before_begin));
    } catch (const std::exception &error) {
        impl_->client.reset();
        const auto *fs_error = dynamic_cast<const std::filesystem::filesystem_error *>(&error);
        const bool full = fs_error && fs_error->code() == std::errc::no_space_on_device;
        impl_->EndAttempt(full ? Failure::kDiskSpace : Failure::kInternal);
        impl_->snapshot.error = error.what();
        std::error_code ignored;
        std::filesystem::remove_all(work->directory, ignored);
        return false;
    }
    return true;
}

bool MetadataBootstrap::RunLocal(const std::function<Failure()> &recover) {
    {
        std::lock_guard lock(impl_->client_mutex);
        if (impl_->stopped.load() || impl_->snapshot.state == Controller::RecoveryState::kRunning ||
            impl_->snapshot.finishing || !recover)
            return false;
        impl_->BeginAttempt();
    }
    try {
        const auto failure = recover();
        std::lock_guard lock(impl_->client_mutex);
        impl_->EndAttempt(failure);
        if (failure == Failure::kNone)
            impl_->snapshot.finish_unconfirmed = false;
        return failure == Failure::kNone;
    } catch (...) {
        std::lock_guard lock(impl_->client_mutex);
        impl_->EndAttempt(Failure::kInternal);
        throw;
    }
}

bool MetadataBootstrap::CanInstallCheckpoint(const MetadataCheckpoint &checkpoint) const {
    uint64_t total = 0;
    for (const auto &file : checkpoint.files) {
        if (file.size > std::numeric_limits<uint64_t>::max() - total)
            return false;
        total += file.size;
    }
    return HasSnapshotSpace(impl_->options, total);
}

void MetadataBootstrap::SetCompletionHookForTesting(std::function<void(bool)> hook) {
    std::lock_guard lock(impl_->completion_hook_mutex);
    impl_->completion_hook = std::move(hook);
}

void MetadataBootstrap::Cancel() noexcept {
    std::shared_ptr<Impl::Client> work;
    {
        std::lock_guard lock(impl_->client_mutex);
        work = impl_->client;
    }
    impl_->CancelClient(work);
}
void MetadataBootstrap::RevokeSource() noexcept {
    auto source = std::atomic_load(&impl_->source);
    if (source)
        source->revoked.store(true);
    impl_->source_wake.notify_all();
}
void MetadataBootstrap::Stop() noexcept {
    std::lock_guard lifecycle(impl_->client_lifecycle);
    if (impl_->stopped.exchange(true))
        return;
    Cancel();
    RevokeSource();
    impl_->source_wake.notify_all();
    if (impl_->client_worker.joinable())
        impl_->client_worker.join();
    if (impl_->exporter.joinable())
        impl_->exporter.join();
    impl_->staging.Close();
}
bool MetadataBootstrap::Running() const noexcept {
    std::lock_guard lock(impl_->client_mutex);
    return impl_->snapshot.state == Controller::RecoveryState::kRunning;
}
Controller::RecoverySnapshot MetadataBootstrap::Snapshot() const {
    std::lock_guard lock(impl_->client_mutex);
    auto snapshot = impl_->snapshot;
    snapshot.downloaded_bytes = impl_->downloaded_bytes.load(std::memory_order_relaxed);
    if (snapshot.state == Controller::RecoveryState::kRunning)
        snapshot.duration_seconds = std::chrono::duration<double>(Clock::now() - impl_->attempt_started).count();
    return snapshot;
}
bool MetadataBootstrap::Allows(const MetadataReplicationOrigin &origin) const {
    const auto admitted = std::atomic_load(&impl_->admitted);
    return admitted && impl_->callbacks.validate_recovery_source && impl_->callbacks.validate_recovery_source(origin) &&
           std::any_of(
               admitted->begin(), admitted->end(), [&](const auto &entry) { return SameOrigin(entry, origin); });
}

void MetadataBootstrap::Prepare(const wire::PrepareRecoveryRequest &request, wire::PrepareRecoveryResponse &response) {
    const auto &peers = impl_->options.source_peers;
    if (request.has_target() != !peers.empty() ||
        (request.has_target() && (request.target().topology_id() != impl_->options.topology_id ||
                                  std::none_of(peers.begin(), peers.end(), [&](const auto &peer) {
                                      return peer.endpoint == request.receiver_endpoint() &&
                                             peer.slot == request.target().slot();
                                  })))) {
        Status(*response.mutable_status(), wire::INVALID_ARGUMENT, "recovery target mismatch");
        return;
    }
    if (request.group_id() != impl_->options.group_id || request.baseline_id() != impl_->options.baseline_id ||
        !ValidEndpoint(request.receiver_endpoint()) || request.receiver_process_id().empty() ||
        request.receiver_process_id().size() > 128 || request.request_id().empty() ||
        request.request_id().size() > 128 || !impl_->hooks.prepare_source || !impl_->callbacks.validate_primary ||
        (impl_->callbacks.validate_target &&
         !impl_->callbacks.validate_target(request.receiver_endpoint(), request.receiver_process_id()))) {
        Status(*response.mutable_status(), wire::INVALID_ARGUMENT);
        return;
    }
    std::lock_guard lock(impl_->source_mutex);
    auto session = std::atomic_load(&impl_->source);
    if (session && impl_->Current(session) && session->endpoint == request.receiver_endpoint() &&
        session->process_id != request.receiver_process_id()) {
        session->revoked.store(true);
        impl_->retired.push_back(session);
        std::atomic_store(&impl_->source, std::shared_ptr<Impl::Source>{});
        if (impl_->hooks.abandon_source)
            impl_->hooks.abandon_source(session->transport_token);
        session.reset();
    }
    auto completed = impl_->completed_source;
    if (request.has_target()) {
        const auto it = impl_->completed_peers.find(request.receiver_endpoint());
        completed = it == impl_->completed_peers.end() ? nullptr : it->second;
    }
    if (completed && completed->request_id == request.request_id() &&
        completed->process_id == request.receiver_process_id() && completed->endpoint == request.receiver_endpoint()) {
        Status(*response.mutable_status(), wire::STALE_SESSION, "recovery request already completed");
        return;
    }
    if (session && impl_->Current(session)) {
        if (session->request_id != request.request_id() || session->process_id != request.receiver_process_id() ||
            session->endpoint != request.receiver_endpoint()) {
            Status(*response.mutable_status(), wire::NOT_READY, "another recovery is active");
            return;
        }
    } else {
        if (session) {
            session->revoked.store(true);
            impl_->retired.push_back(session);
            std::atomic_store(&impl_->source, std::shared_ptr<Impl::Source>{});
            if (impl_->hooks.abandon_source)
                impl_->hooks.abandon_source(session->transport_token);
        }
        auto prepared = std::make_shared<Impl::Source>();
        prepared->token = StringUtil::GenerateRandomString(32);
        prepared->request_id = request.request_id();
        prepared->endpoint = request.receiver_endpoint();
        prepared->process_id = request.receiver_process_id();
        prepared->directory = (impl_->staging.root / ("export-" + prepared->token)).string();
        prepared->deadline = Clock::now() + std::chrono::milliseconds(impl_->options.recovery_timeout_ms);
        prepared->last_activity_us.store(Impl::NowUs());
        std::filesystem::create_directories(prepared->directory);
        ScopeExit rollback([this, prepared, directory = prepared->directory] {
            if (impl_->hooks.abandon_source)
                impl_->hooks.abandon_source(prepared->transport_token);
            std::error_code ignored;
            std::filesystem::remove(directory, ignored);
        });
        std::vector<RecoveryStream> streams;
        if (impl_->hooks.prepare_source(prepared->endpoint, prepared->transport_token, streams) != EC_OK ||
            streams.empty()) {
            Status(*response.mutable_status(), wire::NOT_READY, "source is not ready");
            return;
        }
        for (auto &stream : streams) {
            const auto &spec = stream.spec;
            const auto stats = spec.buffer->Stats(spec.origin.instance_id);
            auto start = Published(spec, stats);
            if (start.size() != spec.origin.lane_count || !impl_->callbacks.validate_primary(spec.origin)) {
                Status(*response.mutable_status(), wire::NOT_READY, "source history changed");
                return;
            }
            Impl::Export entry;
            if (CanResume(stats, stream.memory)) {
                entry.previous_copy_id = std::move(stream.previous_copy_id);
                start = std::move(stream.memory);
            }
            entry.consumer_slot = stream.consumer_slot;
            for (uint32_t lane = 0; lane < start.size(); ++lane) {
                if (entry.consumer_slot) {
                    const auto cursor = impl_->hooks.reserve_recovery_cursor(
                        prepared->transport_token, spec.origin.instance_id, lane, start[lane]);
                    if (!cursor) {
                        Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "cannot retain recovery start");
                        return;
                    }
                    entry.cursors.push_back(cursor);
                } else if (!spec.buffer->Acknowledge(spec.origin.instance_id, lane, start[lane])) {
                    Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "cannot establish live start");
                    return;
                }
            }
            entry.spec = spec;
            entry.start = std::move(start);
            entry.offered = entry.start;
            entry.received = entry.start;
            entry.load.applied = entry.start;
            prepared->instances.push_back(std::move(entry));
        }
        session = prepared;
        std::atomic_store(&impl_->source, std::move(prepared));
        rollback.Commit();
    }
    session->last_activity_us.store(Impl::NowUs());
    response.set_recovery_token(session->token);
    if (request.has_target()) {
        *response.mutable_target() = request.target();
    }
    for (const auto &entry : session->instances) {
        auto *out = response.add_instances();
        EncodeOrigin(entry.spec.origin, *out->mutable_origin());
        out->set_previous_copy_id(entry.previous_copy_id);
        for (const auto sequence : entry.start)
            out->add_start_sequences(sequence);
    }
    Status(*response.mutable_status(), wire::OK);
    impl_->source_wake.notify_all();
}

void MetadataBootstrap::Manifest(const wire::RecoveryManifestRequest &request,
                                 wire::RecoveryManifestResponse &response) {
    std::lock_guard lock(impl_->source_mutex);
    auto session = impl_->Find(request.recovery_token());
    auto *entry = session ? impl_->FindExport(*session, request.instance_id()) : nullptr;
    if (!entry) {
        Status(*response.mutable_status(), wire::STALE_SESSION);
        return;
    }
    if (request.use_local_baseline()) {
        if (entry->previous_copy_id.empty()) {
            Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "remote checkpoint required");
            return;
        }
        auto target = Published(entry->spec);
        if (target.size() != entry->start.size()) {
            Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP);
            return;
        }
        for (const auto sequence : target)
            response.add_target_sequences(sequence);
        Status(*response.mutable_status(), wire::OK);
        return;
    }
    if (entry->state == Impl::ExportState::kNone) {
        entry->state = Impl::ExportState::kPending;
        impl_->Advance(session->deadline);
        impl_->source_wake.notify_all();
    }
    if (entry->state == Impl::ExportState::kFailed) {
        Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "checkpoint export failed");
        return;
    }
    if (entry->state != Impl::ExportState::kReady) {
        Status(*response.mutable_status(), wire::NOT_READY);
        return;
    }
    if (entry->checkpoint->files.empty() || entry->checkpoint->files.size() > 100000) {
        Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "checkpoint manifest exceeds file limit");
        return;
    }
    uint64_t bytes = 0, manifest_bytes = 0;
    for (const auto &file : entry->checkpoint->files) {
        manifest_bytes += file.name.size() + file.sha256.size() + 32;
        if (manifest_bytes > kRecoveryMessageBytes - (64u << 10)) {
            response.clear_files();
            Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "checkpoint manifest exceeds message limit");
            return;
        }
        if (file.size > impl_->options.recovery_max_snapshot_bytes - bytes) {
            Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "checkpoint exceeds recovery limit");
            return;
        }
        bytes += file.size;
        auto *out = response.add_files();
        out->set_name(file.name);
        out->set_size(file.size);
        out->set_sha256(file.sha256);
    }
    for (const auto sequence : entry->target)
        response.add_target_sequences(sequence);
    Status(*response.mutable_status(), wire::OK);
}

void MetadataBootstrap::ReadFile(const wire::RecoveryFileRequest &request, wire::RecoveryFileResponse &response) {
    auto session = impl_->Find(request.recovery_token());
    std::shared_ptr<const MetadataCheckpoint> checkpoint;
    {
        std::lock_guard lock(impl_->source_mutex);
        auto *entry = session ? impl_->FindExport(*session, request.instance_id()) : nullptr;
        if (!entry || entry->state != Impl::ExportState::kReady) {
            Status(*response.mutable_status(), wire::STALE_SESSION);
            return;
        }
        checkpoint = entry->checkpoint;
    }
    if (!SafeName(request.name()) || request.max_bytes() == 0 ||
        request.max_bytes() > impl_->options.recovery_chunk_bytes) {
        Status(*response.mutable_status(), wire::INVALID_ARGUMENT);
        return;
    }
    std::string data;
    const auto ec =
        MetaRocksBackend::ReadCheckpointFile(*checkpoint, request.name(), request.offset(), request.max_bytes(), data);
    if (ec != EC_OK || !impl_->Current(session)) {
        Status(*response.mutable_status(), wire::STALE_SESSION);
        return;
    }
    if (!data.empty()) {
        std::lock_guard lock(impl_->source_mutex);
        auto *entry = impl_->FindExport(*session, request.instance_id());
        if (!entry || !impl_->Current(session)) {
            Status(*response.mutable_status(), wire::STALE_SESSION);
            return;
        }
        auto &offset = entry->file_offsets[request.name()];
        const auto end = request.offset() + data.size();
        if (request.offset() <= offset && end > offset) {
            entry->sent_bytes += end - offset;
            offset = end;
            impl_->Advance(session->deadline);
        }
    }
    response.set_data(std::move(data));
    Status(*response.mutable_status(), wire::OK);
}

void MetadataBootstrap::Pull(const wire::PullRecoveryRequest &request, wire::PullRecoveryResponse &response) {
    auto session = impl_->Find(request.recovery_token());
    if (!session) {
        Status(*response.mutable_status(), wire::STALE_SESSION);
        return;
    }
    MetadataReplicationStreamSpec spec;
    std::optional<MetadataReplicationReadResult> retained;
    {
        std::lock_guard lock(impl_->source_mutex);
        if (!impl_->Current(session)) {
            Status(*response.mutable_status(), wire::STALE_SESSION);
            return;
        }
        auto *entry = impl_->FindExport(*session, request.instance_id());
        if (!entry || request.lane_id() >= entry->start.size()) {
            Status(*response.mutable_status(), wire::INVALID_ARGUMENT);
            return;
        }
        spec = entry->spec;
        const auto lane = request.lane_id();
        const auto received = request.received_sequence();
        if (received < entry->start[lane] || received > entry->offered[lane]) {
            Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP);
            return;
        }
        if (entry->consumer_slot) {
            const auto cursor = entry->cursors[lane];
            if (received < entry->received[lane] ||
                !spec.buffer->AcknowledgeConsumer(spec.origin.instance_id, lane, *entry->consumer_slot, cursor, received)) {
                Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP);
                return;
            }
            entry->received[lane] = received;
            retained = spec.buffer->ReadForConsumer(spec.origin.instance_id,
                                                    lane,
                                                    *entry->consumer_slot,
                                                    cursor,
                                                    impl_->options.max_batch_records,
                                                    impl_->options.max_batch_bytes);
        } else if (!spec.buffer->Acknowledge(spec.origin.instance_id, lane, received)) {
            Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP);
            return;
        }
        // Hints may only extend the idle timer. Ignore values outside the delivered image and Q.
        const auto limit = entry->previous_copy_id.empty() ? entry->sent_bytes
                                                           : impl_->options.recovery_max_snapshot_bytes;
        if (request.scanned_keys() <= limit && request.applied_sequence() <= received &&
            entry->load.Advance(lane, request.scanned_keys(), request.applied_sequence())) {
            impl_->Advance(session->deadline);
        }
    }
    const auto batch = retained ? std::move(*retained) : spec.buffer->ReadAfter(spec.origin.instance_id,
                                                                              request.lane_id(),
                                                                              request.received_sequence(),
                                                                              impl_->options.max_batch_records,
                                                                              impl_->options.max_batch_bytes);
    if (batch.status == MetadataReplicationReadStatus::kWait) {
        Status(*response.mutable_status(), wire::OK);
        return;
    }
    if (batch.status != MetadataReplicationReadStatus::kBatch) {
        session->revoked.store(true);
        Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "recovery live window gap");
        return;
    }
    response.set_first_sequence(batch.records.front()->sequence);
    Status(*response.mutable_status(), wire::OK);
    for (const auto &record : batch.records)
        EncodeMutation(record->mutation, *response.add_mutations());
    while (response.ByteSizeLong() > impl_->options.max_batch_bytes && response.mutations_size() > 1)
        response.mutable_mutations()->RemoveLast();
    if (response.ByteSizeLong() > impl_->options.max_batch_bytes || !impl_->Current(session)) {
        response.clear_mutations();
        Status(*response.mutable_status(), wire::NEEDS_BOOTSTRAP);
        return;
    }
    {
        std::lock_guard lock(impl_->source_mutex);
        auto *entry = impl_->FindExport(*session, request.instance_id());
        if (!entry || !impl_->Current(session)) {
            response.clear_mutations();
            Status(*response.mutable_status(), wire::STALE_SESSION);
            return;
        }
        entry->offered[request.lane_id()] =
            std::max(entry->offered[request.lane_id()],
                     response.first_sequence() + static_cast<uint64_t>(response.mutations_size()) - 1);
    }
}

void MetadataBootstrap::Finish(const wire::FinishRecoveryRequest &request, wire::FinishRecoveryResponse &response) {
    std::lock_guard lock(impl_->source_mutex);
    auto session = impl_->Find(request.recovery_token());
    if (!session) {
        auto completed = impl_->completed_source;
        if (!impl_->options.source_peers.empty()) {
            const auto it = std::find_if(impl_->completed_peers.begin(), impl_->completed_peers.end(),
                                         [&](const auto &entry) { return entry.second->token == request.recovery_token(); });
            completed = it == impl_->completed_peers.end() ? nullptr : it->second;
        }
        const bool current =
            completed && completed->token == request.recovery_token() && Clock::now() < completed->deadline.load() &&
            impl_->callbacks.validate_primary &&
            std::all_of(completed->instances.begin(), completed->instances.end(), [&](const auto &entry) {
                return impl_->callbacks.validate_primary(entry.spec.origin);
            });
        Status(*response.mutable_status(), current && !request.cancel() ? wire::OK : wire::STALE_SESSION);
        return;
    }
    if (request.cancel()) {
        if (impl_->hooks.abandon_source)
            impl_->hooks.abandon_source(session->transport_token);
    } else if (impl_->hooks.resume_peer) {
        std::vector<RecoveredProgress> progress;
        progress.reserve(session->instances.size());
        for (const auto &entry : session->instances) {
            if (entry.state != Impl::ExportState::kReady || entry.target.size() != entry.received.size()) {
                Status(*response.mutable_status(), wire::NOT_READY, "recovery checkpoint is not ready");
                return;
            }
            auto required = entry.received;
            for (size_t i = 0; i < required.size(); ++i) {
                required[i] = std::max(required[i], entry.target[i]);
                if (required[i] > entry.offered[i]) {
                    Status(*response.mutable_status(), wire::NOT_READY, "recovery target was not offered");
                    return;
                }
            }
            progress.push_back({entry.spec.origin.instance_id, entry.received, entry.offered, std::move(required)});
        }
        if (!impl_->hooks.resume_peer(session->transport_token, session->process_id, session->request_id, progress)) {
            Status(*response.mutable_status(), wire::NOT_READY);
            return;
        }
    } else if (!impl_->hooks.resume_source ||
               (impl_->callbacks.select_standby &&
                !impl_->callbacks.select_standby(session->instances.front().spec.origin, session->request_id)) ||
               !impl_->hooks.resume_source(session->endpoint, session->transport_token, session->request_id)) {
        Status(*response.mutable_status(), wire::NOT_READY);
        return;
    }
    session->revoked.store(true);
    if (!request.cancel()) {
        if (impl_->options.source_peers.empty()) {
            impl_->completed_source = session;
        } else {
            impl_->completed_peers[session->endpoint] = session;
        }
    }
    impl_->retired.push_back(session);
    std::atomic_store(&impl_->source, std::shared_ptr<Impl::Source>{});
    Status(*response.mutable_status(), wire::OK);
    impl_->source_wake.notify_all();
}

} // namespace kv_cache_manager
