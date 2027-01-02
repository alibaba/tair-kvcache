#include "src/master/service/replication/metadata_replication.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <google/protobuf/arena.h>
#include <grpcpp/grpcpp.h>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/master/common/string_util.h"
#include "src/master/meta/utils.h"
#include "src/master/protocol/protobuf/metadata_replication.grpc.pb.h"
#include "src/master/service/replication/metadata_bootstrap.h"
#include "src/master/service/replication/metadata_replication_codec.h"
#include "src/master/service/replication/metadata_replication_grpc.h"

namespace kv_cache_manager {
namespace {

namespace wire = proto::replication;
using Clock = std::chrono::steady_clock;
using namespace metadata_replication_detail;

void SetStatus(wire::Status &status, wire::ReplicationStatus code, const char *message = "") {
    status.set_code(code);
    status.set_message(message);
}

void EncodeBackup(const MetadataBackupStatus &backup, wire::BackupStatus &out) {
    switch (backup.quality) {
    case MetadataBackupQuality::kHealthy:
        out.set_quality(wire::BACKUP_HEALTHY);
        break;
    case MetadataBackupQuality::kLagging:
        out.set_quality(wire::BACKUP_LAGGING);
        break;
    case MetadataBackupQuality::kGap:
        out.set_quality(wire::BACKUP_GAP);
        break;
    case MetadataBackupQuality::kIoError:
        out.set_quality(wire::BACKUP_IO_ERROR);
        break;
    case MetadataBackupQuality::kUnavailable:
        out.set_quality(wire::BACKUP_UNAVAILABLE);
        break;
    default:
        out.set_quality(wire::BACKUP_UNKNOWN);
        break;
    }
    out.set_dropped_batches(backup.dropped_batches);
    out.set_failed_batches(backup.failed_batches);
}

MetadataBackupStatus DecodeBackup(const wire::BackupStatus &backup) {
    MetadataBackupStatus result;
    switch (backup.quality()) {
    case wire::BACKUP_HEALTHY:
        result.quality = MetadataBackupQuality::kHealthy;
        break;
    case wire::BACKUP_LAGGING:
        result.quality = MetadataBackupQuality::kLagging;
        break;
    case wire::BACKUP_GAP:
        result.quality = MetadataBackupQuality::kGap;
        break;
    case wire::BACKUP_IO_ERROR:
        result.quality = MetadataBackupQuality::kIoError;
        break;
    case wire::BACKUP_UNAVAILABLE:
        result.quality = MetadataBackupQuality::kUnavailable;
        break;
    default:
        break;
    }
    result.dropped_batches = backup.dropped_batches();
    result.failed_batches = backup.failed_batches();
    return result;
}

bool ValidProgress(const MetadataReplicationController::Progress &progress, size_t lanes) {
    if (progress.first.size() != lanes || progress.second.size() != lanes) {
        return false;
    }
    for (size_t i = 0; i < lanes; ++i) {
        if (progress.second[i] > progress.first[i]) {
            return false;
        }
    }
    return true;
}

template <typename Response>
void EncodeProgress(const MetadataReplicationController::Progress &progress, Response &response) {
    for (size_t i = 0; i < progress.first.size(); ++i) {
        auto *lane = response.add_lanes();
        lane->set_lane_id(i);
        lane->set_memory_sequence(progress.first[i]);
        lane->set_durable_sequence(progress.second[i]);
    }
}

} // namespace

struct MetadataReplicationController::Impl {
    static constexpr uint32_t kMaxTopologyMembers = 6;
    static constexpr size_t kMaxTopologyIdBytes = 1024;
    static constexpr size_t kMaxWorkers = 64;

    struct PeerTransport {
        uint32_t slot;
        uint32_t consumer_slot;
        std::string endpoint;
        std::shared_ptr<wire::MetadataReplicationService::Stub> stub;
        size_t active_tasks = 0;
    };

    struct SourceLane {
        uint64_t memory = 0;
        uint64_t durable = 0;
        uint64_t sent = 0;
        MetadataReplicationBuffer::ConsumerGeneration consumer = 0;
        std::optional<uint64_t> recovery_floor;
        bool busy = false;
        bool dirty = true;
    };

    struct SourceStream {
        explicit SourceStream(const MetadataReplicationStreamSpec &source)
            : spec(source), lanes(source.origin.lane_count) {}

        MetadataReplicationStreamSpec spec;
        std::shared_ptr<PeerTransport> peer;
        MetadataReplicationState state = MetadataReplicationState::kConnecting;
        std::string session_id;
        std::string peer_process_id;
        std::string recovered_copy_id;
        std::string confirmed_copy_id;
        std::string peer_owner;
        bool confirmed = false;
        bool new_instance = false;
        uint64_t session_generation = 0;
        std::vector<SourceLane> lanes;
        MetadataBackupStatus backup;
        bool opening = false;
        bool progress_busy = false;
        bool invalidation_pending = false;
        bool invalidation_busy = false;
        Clock::time_point next_invalidation;
        size_t next_lane = 0;
        Clock::time_point next_open;
        Clock::time_point next_progress;
        uint64_t handoff_probe = 0;
        uint64_t handoff_confirmed = 0;
        Clock::time_point handoff_confirmed_at;
    };

    struct Shared {
        std::mutex mutex;
        std::condition_variable wake;
        bool stopped = false;
        bool primary = false;
        bool bootstrapping = false;
        bool recovery_aborted = false;
        std::shared_ptr<PeerTransport> recovering_peer;
        uint64_t recovery_token = 0;
        uint64_t next_recovery_token = 0;
        uint64_t transport_generation = 0;
        uint64_t generation = 0;
        uint64_t next_handoff_id = 0;
        uint64_t active_handoff = 0;
        std::string peer_endpoint;
        std::string peer_copy_id;
        Clock::time_point peer_last_success;
        Clock::time_point peer_connect_until;
        size_t next_stream = 0;
        size_t extra_tasks = 0;
        std::vector<std::shared_ptr<SourceStream>> streams;
        std::unordered_multimap<std::string, std::shared_ptr<SourceStream>> by_instance;
        // One synchronous call per worker. Register and clear the stack context under mutex.
        struct ActiveCall {
            grpc::ClientContext *context = nullptr;
            const PeerTransport *peer = nullptr;
        };
        std::array<ActiveCall, kMaxWorkers> calls{};

        void CancelCalls(const PeerTransport *target = nullptr) const {
            for (const auto &call : calls) {
                if (call.context && (!target || call.peer == target)) {
                    call.context->TryCancel();
                }
            }
        }
    };

    struct ReceiverLane {
        std::mutex mutex;
    };

    struct ReceiverStream {
        explicit ReceiverStream(const MetadataReplicationOrigin &source)
            : origin(source), session_id(StringUtil::GenerateRandomString(32)) {
            for (uint32_t lane = 0; lane < origin.lane_count; ++lane) {
                lanes.push_back(std::make_unique<ReceiverLane>());
            }
        }

        MetadataReplicationOrigin origin;
        std::string session_id;
        std::atomic<bool> failed{false};
        std::atomic<bool> window_gap{false};
        std::atomic<Clock::time_point> last_contact{};
        std::atomic<bool> confirmed{false};
        Clock::time_point confirm_by;
        std::vector<std::unique_ptr<ReceiverLane>> lanes;
        bool published = false;
    };

    using ReceiverSnapshot = std::vector<std::shared_ptr<ReceiverStream>>;
    struct ReceiverDirectory {
        std::shared_ptr<const ReceiverSnapshot> streams;
        std::shared_ptr<const ReceiverDirectory> revoked;

        std::shared_ptr<ReceiverStream> Find(const std::string &instance) const {
            const auto it =
                std::lower_bound(streams->begin(), streams->end(), instance, [](const auto &stream, const auto &id) {
                    return stream->origin.instance_id < id;
                });
            return it != streams->end() && (*it)->origin.instance_id == instance ? *it : nullptr;
        }
    };

    static std::shared_ptr<const ReceiverDirectory>
    PrepareReceiverDirectory(std::shared_ptr<const ReceiverSnapshot> streams) {
        auto revoked = std::make_shared<ReceiverDirectory>();
        revoked->streams = streams;
        auto active = std::make_shared<ReceiverDirectory>();
        active->streams = std::move(streams);
        active->revoked = std::move(revoked);
        return active;
    }

    static bool HealthyReceiverDirectory(const std::shared_ptr<const ReceiverDirectory> &directory,
                                         bool allow_window_gap = false) {
        return directory && !directory->streams->empty() &&
               std::all_of(directory->streams->begin(), directory->streams->end(), [allow_window_gap](const auto &stream) {
                   return stream->confirmed.load() && !stream->failed.load() &&
                          (allow_window_gap || !stream->window_gap.load());
               });
    }

    bool MatchesReceiver(const std::vector<MetadataReplicationOrigin> &expected,
                         bool require_connection,
                         bool allow_window_gap) const {
        const auto directory = std::atomic_load(&receiver_directory);
        if (stopped.load() || !HealthyReceiverDirectory(directory, allow_window_gap) ||
            directory->streams->size() != expected.size()) {
            return false;
        }
        for (const auto &origin : expected) {
            const auto found = directory->Find(origin.instance_id);
            if (!found || (require_connection && found->last_contact.load() == Clock::time_point{}) ||
                !SameOrigin(found->origin, origin)) {
                return false;
            }
        }
        return true;
    }

    enum class TaskKind {
        kOpen,
        kApply,
        kProgress,
        kInvalidate
    };
    struct Task {
        TaskKind kind;
        std::shared_ptr<SourceStream> stream;
        uint32_t lane = 0;
        uint64_t generation = 0;
        uint64_t memory = 0;
        std::string session_id;
        uint64_t transport_generation = 0;
        std::shared_ptr<wire::MetadataReplicationService::Stub> stub;
        std::string peer_process_id;
        uint64_t handoff_probe = 0;
        bool requires_existing_baseline = false;
        uint64_t session_generation = 0;
        MetadataReplicationBuffer::ConsumerGeneration consumer = 0;
        size_t worker = 0;
    };

    Options options;
    Callbacks callbacks;
    std::shared_ptr<Shared> shared = std::make_shared<Shared>();
    std::shared_ptr<wire::MetadataReplicationService::Stub> stub;
    std::shared_ptr<MetadataBootstrap> bootstrap;
    std::vector<std::thread> workers;
    std::mutex stop_mutex;
    std::atomic<bool> stopped{false};
    std::atomic<bool> receiver_enabled{true};
    std::atomic<uint64_t> receiver_generation{0};
    std::atomic<uint64_t> read_generation{1};
    std::atomic<uint64_t> recovery_receiver_generation{0};
    std::shared_mutex receiver_memory_mutex;
    std::mutex receiver_mutex;
    std::unordered_map<std::string, std::shared_ptr<ReceiverStream>> receivers;
    std::shared_ptr<const ReceiverDirectory> receiver_directory =
        PrepareReceiverDirectory(std::make_shared<const ReceiverSnapshot>());
    std::string receiver_process_id = StringUtil::GenerateRandomString(32);

    Impl(Options opts, Callbacks cb) : options(std::move(opts)), callbacks(std::move(cb)) {
        shared->peer_endpoint = options.peer_endpoint;
    }

    std::chrono::milliseconds PeerReservationDuration() const {
        return std::chrono::milliseconds(std::max<int64_t>(5000, options.rpc_timeout_ms * 4));
    }

    bool PeerReserved() const {
        const auto now = Clock::now();
        return now < shared->peer_connect_until || (shared->peer_last_success != Clock::time_point{} &&
                                                    now < shared->peer_last_success + PeerReservationDuration());
    }

    bool ValidOptions() const {
        return !options.group_id.empty() && !options.baseline_id.empty() && options.worker_count > 0 &&
               options.worker_count <= kMaxWorkers && options.max_batch_records > 0 &&
               options.max_batch_records <= 65536 && options.max_batch_bytes > 0 &&
               options.max_batch_bytes <= (8u << 20) && options.rpc_timeout_ms > 0 && options.retry_interval_ms > 0 &&
               options.topology_id.size() <= kMaxTopologyIdBytes &&
               (!options.local_slot || (*options.local_slot < kMaxTopologyMembers && !options.topology_id.empty()));
    }

    void SetTarget(const SourceStream &stream, wire::OpenSessionRequest &request) const {
        if (stream.peer) {
            auto *target = request.mutable_target();
            target->set_slot(stream.peer->slot);
            target->set_topology_id(options.topology_id);
        }
    }

    bool MatchesTarget(const SourceStream &stream, const wire::OpenSessionResponse &response) const {
        return stream.peer ? response.has_target() && response.target().slot() == stream.peer->slot &&
                                 response.target().topology_id() == options.topology_id
                           : !response.has_target();
    }

    bool SameGeneration(const Task &task) const {
        return shared->primary && !shared->stopped && !shared->bootstrapping && task.generation == shared->generation &&
               task.transport_generation == shared->transport_generation &&
               task.session_generation == task.stream->session_generation;
    }

    bool Current(const Task &task) const {
        if (!SameGeneration(task)) {
            return false;
        }
        switch (task.kind) {
        case TaskKind::kOpen:
            return task.stream->state == MetadataReplicationState::kConnecting;
        case TaskKind::kInvalidate:
            return task.stream->state == MetadataReplicationState::kNeedsBootstrap;
        case TaskKind::kApply:
        case TaskKind::kProgress:
            return task.stream->state == MetadataReplicationState::kStreaming;
        }
        return false;
    }

    bool SelectTask(Task &task) {
        if (shared->bootstrapping)
            return false;
        const auto now = Clock::now();
        // Each fixed peer can always use one worker. Only worker_count - peer_count
        // additional tasks can run across all peers, even if several peers stall.
        const auto extra_limit = options.worker_count - options.source_peers.size();
        for (size_t n = 0; n < shared->streams.size(); ++n) {
            const size_t index = (shared->next_stream + n) % shared->streams.size();
            const auto &stream = shared->streams[index];
            if (stream->state == MetadataReplicationState::kRecovering ||
                (stream->peer && stream->peer->active_tasks && shared->extra_tasks >= extra_limit)) {
                continue;
            }
            if (stream->state == MetadataReplicationState::kNeedsBootstrap) {
                if (!stream->opening && stream->invalidation_pending && !stream->invalidation_busy &&
                    now >= stream->next_invalidation) {
                    stream->invalidation_busy = true;
                    task = {TaskKind::kInvalidate, stream, 0, shared->generation, 0, stream->session_id};
                    shared->next_stream = (index + 1) % shared->streams.size();
                    return true;
                }
                continue;
            }
            if (stream->state == MetadataReplicationState::kConnecting) {
                if (!stream->opening && now >= stream->next_open) {
                    stream->opening = true;
                    task = {TaskKind::kOpen, stream, 0, shared->generation, 0, {}};
                    task.requires_existing_baseline =
                        !stream->peer_process_id.empty() || (!stream->new_instance && !shared->peer_copy_id.empty());
                    shared->next_stream = (index + 1) % shared->streams.size();
                    return true;
                }
                continue;
            }
            for (size_t offset = 0; offset < stream->lanes.size(); ++offset) {
                const size_t lane = (stream->next_lane + offset) % stream->lanes.size();
                auto &position = stream->lanes[lane];
                if (!position.busy && position.dirty) {
                    position.busy = true;
                    position.dirty = false;
                    task = {TaskKind::kApply,
                            stream,
                            static_cast<uint32_t>(lane),
                            shared->generation,
                            position.memory,
                            stream->session_id};
                    task.consumer = position.consumer;
                    shared->next_stream = (index + 1) % shared->streams.size();
                    stream->next_lane = (lane + 1) % stream->lanes.size();
                    return true;
                }
            }
            if (!stream->progress_busy && now >= stream->next_progress) {
                stream->progress_busy = true;
                task = {TaskKind::kProgress, stream, 0, shared->generation, 0, stream->session_id};
                if (stream->handoff_probe == shared->active_handoff &&
                    stream->handoff_confirmed != stream->handoff_probe) {
                    task.handoff_probe = stream->handoff_probe;
                }
                shared->next_stream = (index + 1) % shared->streams.size();
                return true;
            }
        }
        return false;
    }

    template <typename Call>
    bool Rpc(const Task &task, Call call, uint64_t sent_last = 0) {
        const auto deadline = std::chrono::system_clock::now() + std::chrono::milliseconds(options.rpc_timeout_ms);
        const auto status = RpcOnce(task, call, sent_last, deadline);
        // A busy receiver can reject an ApplyBatch before dispatch. Replay the same sequence once
        // without resetting every lane. A persistent refusal takes the normal reconnect path.
        if (task.kind != TaskKind::kApply || status.error_code() != grpc::StatusCode::RESOURCE_EXHAUSTED) {
            return status.ok();
        }
        constexpr auto delay = std::chrono::milliseconds(1);
        if (std::chrono::system_clock::now() + delay >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(delay);
        return std::chrono::system_clock::now() < deadline && RpcOnce(task, call, sent_last, deadline).ok();
    }

    template <typename Call>
    grpc::Status
    RpcOnce(const Task &task, Call &call, uint64_t sent_last, std::chrono::system_clock::time_point deadline) {
        grpc::ClientContext context;
        context.set_deadline(deadline);
        {
            std::lock_guard lock(shared->mutex);
            if (!Current(task)) {
                return grpc::Status::CANCELLED;
            }
            if (task.kind == TaskKind::kApply && task.stream->peer) {
                auto &lane = task.stream->lanes[task.lane];
                lane.sent = std::max(lane.sent, sent_last);
            }
            shared->calls[task.worker] = {&context, task.stream->peer.get()};
        }
        const auto forget_call = [&] {
            std::lock_guard lock(shared->mutex);
            shared->calls[task.worker] = {};
        };
        grpc::Status status;
        try {
            status = call(context);
        } catch (...) {
            forget_call();
            throw;
        }
        forget_call();
        return status;
    }

    template <typename Response>
    bool UpdateProgress(SourceStream &stream, const Response &response) {
        if (static_cast<size_t>(response.lanes_size()) != stream.lanes.size()) {
            return false;
        }
        std::vector<bool> seen(stream.lanes.size());
        for (const auto &lane : response.lanes()) {
            if (lane.lane_id() >= stream.lanes.size() || seen[lane.lane_id()] ||
                lane.durable_sequence() > lane.memory_sequence()) {
                return false;
            }
            seen[lane.lane_id()] = true;
            const auto &position = stream.lanes[lane.lane_id()];
            if (stream.peer && (lane.memory_sequence() > position.sent ||
                                (position.recovery_floor && lane.memory_sequence() < *position.recovery_floor))) {
                return false;
            }
        }
        for (const auto &lane : response.lanes()) {
            auto &position = stream.lanes[lane.lane_id()];
            const auto memory = std::max(position.memory, lane.memory_sequence());
            if (position.recovery_floor) {
                // 只有 OpenSession 报告的 M 才能把本 slot 的恢复游标变为推送游标。
                const auto next = stream.spec.buffer->RegisterConsumer(stream.spec.origin.instance_id,
                                                                       lane.lane_id(),
                                                                       stream.peer->consumer_slot,
                                                                       memory,
                                                                       position.consumer);
                if (!next) {
                    return false;
                }
                position.consumer = next;
                position.recovery_floor.reset();
            } else if (!Acknowledge(stream, lane.lane_id(), memory)) {
                return false;
            }
            position.memory = memory;
            position.durable = std::max(position.durable, lane.durable_sequence());
        }
        return true;
    }

    static bool Acknowledge(SourceStream &stream, uint32_t lane, uint64_t memory) {
        auto &buffer = *stream.spec.buffer;
        const auto &instance = stream.spec.origin.instance_id;
        return stream.peer
                   ? buffer.AcknowledgeConsumer(instance, lane, stream.peer->consumer_slot, stream.lanes[lane].consumer, memory)
                   : buffer.Acknowledge(instance, lane, memory);
    }

    static void ReleaseConsumers(SourceStream &stream) noexcept {
        if (!stream.peer) {
            return;
        }
        for (uint32_t i = 0; i < stream.lanes.size(); ++i) {
            auto &lane = stream.lanes[i];
            if (lane.consumer) {
                stream.spec.buffer->RemoveConsumer(
                    stream.spec.origin.instance_id, i, stream.peer->consumer_slot, lane.consumer);
                lane.consumer = 0;
            }
        }
    }

    static void NeedsBootstrap(SourceStream &stream) {
        ReleaseConsumers(stream);
        stream.state = MetadataReplicationState::kNeedsBootstrap;
        if (!stream.session_id.empty() && !stream.peer_process_id.empty()) {
            stream.invalidation_pending = true;
            stream.next_invalidation = Clock::now();
        }
    }

    void Invalidate(const Task &task) {
        wire::OpenSessionRequest request;
        EncodeOrigin(task.stream->spec.origin, *request.mutable_origin());
        request.set_recovery_required(true);
        SetTarget(*task.stream, request);
        request.set_replica_session_id(task.session_id);
        request.set_replica_process_id(task.peer_process_id);
        wire::OpenSessionResponse response;
        const bool ok = Rpc(
            task, [&](grpc::ClientContext &context) { return task.stub->OpenSession(&context, request, &response); });
        std::lock_guard lock(shared->mutex);
        if (!Current(task))
            return;
        auto &stream = *task.stream;
        stream.invalidation_busy = false;
        if (ok && MatchesTarget(stream, response) &&
            (response.status().code() == wire::OK || response.status().code() == wire::STALE_SESSION)) {
            stream.invalidation_pending = false;
        } else {
            stream.next_invalidation = Clock::now() + std::chrono::milliseconds(options.retry_interval_ms);
        }
    }

    void Reconnect(SourceStream &stream) {
        stream.handoff_confirmed = 0;
        if (stream.state == MetadataReplicationState::kStreaming) {
            // The receiver may reuse its session ID. Retire outstanding RPCs even in that case.
            ++stream.session_generation;
            stream.progress_busy = false;
            for (auto &lane : stream.lanes) {
                lane.busy = false;
            }
        }
        if (stream.state != MetadataReplicationState::kNeedsBootstrap) {
            stream.state = MetadataReplicationState::kConnecting;
            stream.next_open = Clock::now() + std::chrono::milliseconds(options.retry_interval_ms);
        }
    }

    std::chrono::milliseconds ProgressDelay(const SourceStream &stream) const {
        const bool pending = std::any_of(
            stream.lanes.begin(), stream.lanes.end(), [](const auto &lane) { return lane.durable < lane.memory; });
        return std::chrono::milliseconds(pending ? options.retry_interval_ms
                                                 : std::max<int64_t>(1000, options.retry_interval_ms));
    }

    void Open(const Task &task) {
        wire::OpenSessionRequest request;
        EncodeOrigin(task.stream->spec.origin, *request.mutable_origin());
        SetTarget(*task.stream, request);
        const auto source_stats = task.stream->spec.buffer->Stats(task.stream->spec.origin.instance_id);
        request.set_requires_existing_baseline(
            task.requires_existing_baseline || source_stats.capture_failed ||
            std::any_of(source_stats.lanes.begin(), source_stats.lanes.end(), [&](const auto &lane) {
                // A new instance has no snapshot. It can start at zero while the entire log is retained.
                return task.stream->new_instance ? lane.first_available_sequence > 1 : lane.published_sequence != 0;
            }));
        wire::OpenSessionResponse response;
        const bool ok = Rpc(
            task, [&](grpc::ClientContext &context) { return task.stub->OpenSession(&context, request, &response); });
        std::lock_guard lock(shared->mutex);
        if (!SameGeneration(task)) {
            return;
        }
        auto &stream = *task.stream;
        stream.opening = false;
        const bool opened = ok && response.status().code() == wire::OK && MatchesTarget(stream, response) &&
                            !response.session_id().empty() && !response.replica_process_id().empty();
        if (opened) {
            // Even a rejected handshake may have published a fresh receiver. Revoke that exact session.
            stream.session_id = response.session_id();
            stream.peer_process_id = response.replica_process_id();
        }
        if (stream.state != MetadataReplicationState::kConnecting) {
            if (opened && stream.state == MetadataReplicationState::kNeedsBootstrap) {
                NeedsBootstrap(stream);
            }
            return;
        }
        if (!ok || response.status().code() == wire::NOT_READY) {
            Reconnect(stream);
            return;
        }
        if (!opened || (!task.peer_process_id.empty() && task.peer_process_id != response.replica_process_id()) ||
            (!stream.recovered_copy_id.empty() && stream.recovered_copy_id != response.replica_copy_id()) ||
            !UpdateProgress(stream, response)) {
            NeedsBootstrap(stream);
            return;
        }
        stream.confirmed_copy_id = response.replica_copy_id();
        stream.peer_owner = response.replica_owner();
        stream.confirmed = false;
        stream.state = MetadataReplicationState::kStreaming;
        shared->peer_last_success = Clock::now();
        stream.backup = DecodeBackup(response.backup());
        // Even an idle source must prove it received and accepted the first OpenSession response.
        stream.next_progress = Clock::now();
        for (auto &lane : stream.lanes) {
            lane.dirty = true;
        }
        shared->wake.notify_all();
    }

    void Apply(const Task &task) {
        auto &buffer = *task.stream->spec.buffer;
        const auto &instance = task.stream->spec.origin.instance_id;
        const auto batch = task.stream->peer ? buffer.ReadForConsumer(instance,
                                                                      task.lane,
                                                                      task.stream->peer->consumer_slot,
                                                                      task.consumer,
                                                                      options.max_batch_records,
                                                                      options.max_batch_bytes)
                                            : buffer.ReadAfter(instance,
                                                               task.lane,
                                                               task.memory,
                                                               options.max_batch_records,
                                                               options.max_batch_bytes);
        if (batch.status != MetadataReplicationReadStatus::kBatch) {
            std::lock_guard lock(shared->mutex);
            if (Current(task)) {
                task.stream->lanes[task.lane].busy = false;
                if (batch.status != MetadataReplicationReadStatus::kWait) {
                    NeedsBootstrap(*task.stream);
                }
            }
            return;
        }
        google::protobuf::Arena arena;
        auto &request = *google::protobuf::Arena::CreateMessage<wire::ApplyBatchRequest>(&arena);
        request.set_instance_id(task.stream->spec.origin.instance_id);
        request.set_session_id(task.session_id);
        request.set_lane_id(task.lane);
        request.set_first_sequence(batch.records.front()->sequence);
        request.mutable_mutations()->Reserve(static_cast<int>(batch.records.size()));
        for (const auto &record : batch.records) {
            EncodeMutation(record->mutation, *request.add_mutations());
        }
        while (request.mutations_size() > 1 && request.ByteSizeLong() > options.max_batch_bytes) {
            request.mutable_mutations()->RemoveLast();
        }
        if (request.mutations_size() == 1 && request.ByteSizeLong() > options.max_batch_bytes) {
            std::lock_guard lock(shared->mutex);
            if (Current(task)) {
                task.stream->lanes[task.lane].busy = false;
                NeedsBootstrap(*task.stream);
            }
            return;
        }
        wire::ApplyBatchResponse response;
        const uint64_t sent_last = request.first_sequence() + request.mutations_size() - 1;
        const bool ok = Rpc(
            task,
            [&](grpc::ClientContext &context) {
                response.Clear();
                return task.stub->ApplyBatch(&context, request, &response);
            },
            sent_last);
        std::lock_guard lock(shared->mutex);
        if (!Current(task)) {
            return;
        }
        auto &stream = *task.stream;
        auto &lane = stream.lanes[task.lane];
        lane.busy = false;
        if (!ok || response.status().code() == wire::NOT_READY || response.status().code() == wire::STALE_SESSION) {
            Reconnect(stream);
            return;
        }
        const auto &progress = response.progress();
        if (response.status().code() != wire::OK || progress.lane_id() != task.lane ||
            progress.memory_sequence() < sent_last || progress.durable_sequence() > progress.memory_sequence() ||
            (stream.peer && progress.memory_sequence() > lane.sent) ||
            !Acknowledge(stream, task.lane, std::max(lane.memory, progress.memory_sequence()))) {
            NeedsBootstrap(stream);
            return;
        }
        shared->peer_last_success = Clock::now();
        stream.confirmed = true;
        lane.memory = std::max(lane.memory, progress.memory_sequence());
        lane.durable = std::max(lane.durable, progress.durable_sequence());
        stream.backup = DecodeBackup(response.backup());
        // Preserve publications made while the RPC was in flight. A full drain needs no empty read.
        lane.dirty = lane.dirty || lane.memory < batch.published_sequence;
        stream.next_progress = std::min(stream.next_progress, Clock::now() + ProgressDelay(stream));
    }

    void ProgressCall(const Task &task) {
        wire::GetProgressRequest request;
        request.set_instance_id(task.stream->spec.origin.instance_id);
        request.set_session_id(task.session_id);
        request.set_handoff_probe(task.handoff_probe != 0);
        wire::GetProgressResponse response;
        const auto probe_start = Clock::now();
        const bool ok = Rpc(
            task, [&](grpc::ClientContext &context) { return task.stub->GetProgress(&context, request, &response); });
        std::lock_guard lock(shared->mutex);
        if (!Current(task)) {
            return;
        }
        auto &stream = *task.stream;
        stream.progress_busy = false;
        if (!ok || response.status().code() == wire::NOT_READY || response.status().code() == wire::STALE_SESSION) {
            Reconnect(stream);
        } else if (response.status().code() != wire::OK || !UpdateProgress(stream, response)) {
            NeedsBootstrap(stream);
        } else {
            shared->peer_last_success = Clock::now();
            stream.confirmed = true;
            stream.backup = DecodeBackup(response.backup());
            if (task.handoff_probe != 0 && task.handoff_probe == shared->active_handoff && response.handoff_ready() &&
                task.session_id == stream.session_id && task.peer_process_id == stream.peer_process_id &&
                std::all_of(response.lanes().begin(), response.lanes().end(), [&](const auto &lane) {
                    return lane.memory_sequence() >= stream.lanes[lane.lane_id()].memory;
                })) {
                stream.handoff_confirmed = task.handoff_probe;
                stream.handoff_confirmed_at = probe_start;
            }
        }
        const bool probing =
            stream.handoff_probe == shared->active_handoff && stream.handoff_confirmed != stream.handoff_probe;
        stream.next_progress =
            Clock::now() + (probing ? std::chrono::milliseconds(options.retry_interval_ms) : ProgressDelay(stream));
    }

    void Run(size_t worker) {
        std::shared_ptr<PeerTransport> previous;
        for (;;) {
            Task task;
            {
                std::unique_lock lock(shared->mutex);
                if (previous) {
                    if (--previous->active_tasks > 0) {
                        --shared->extra_tasks;
                    }
                    previous.reset();
                }
                while (!shared->stopped && (!shared->primary || !SelectTask(task))) {
                    shared->wake.wait_for(lock, std::chrono::milliseconds(options.retry_interval_ms));
                }
                if (shared->stopped) {
                    return;
                }
                task.transport_generation = shared->transport_generation;
                task.session_generation = task.stream->session_generation;
                task.worker = worker;
                if (const auto &peer = task.stream->peer) {
                    if (peer->active_tasks++ > 0) {
                        ++shared->extra_tasks;
                    }
                    previous = peer;
                    task.stub = peer->stub;
                } else {
                    task.stub = stub;
                }
                task.peer_process_id = task.stream->peer_process_id;
            }
            try {
                switch (task.kind) {
                case TaskKind::kOpen:
                    Open(task);
                    break;
                case TaskKind::kApply:
                    Apply(task);
                    break;
                case TaskKind::kProgress:
                    ProgressCall(task);
                    break;
                case TaskKind::kInvalidate:
                    Invalidate(task);
                    break;
                }
            } catch (...) {
                std::lock_guard lock(shared->mutex);
                if (Current(task) || (task.kind == TaskKind::kOpen && SameGeneration(task))) {
                    task.stream->opening = false;
                    task.stream->invalidation_busy = false;
                    NeedsBootstrap(*task.stream);
                }
            }
        }
    }

    std::shared_ptr<ReceiverStream> FindReceiver(const std::string &instance, const std::string &session) {
        const auto directory = std::atomic_load(&receiver_directory);
        auto stream = directory->Find(instance);
        return stream && stream->session_id == session ? stream : nullptr;
    }

    void FailReceiver(ReceiverStream &stream) noexcept {
        if (!stream.failed.exchange(true)) {
            ++read_generation;
        }
    }

    void ConfirmReceiver(ReceiverStream &stream) {
        stream.last_contact.store(Clock::now());
        if (!stream.confirmed.load() && !stream.confirmed.exchange(true) && callbacks.source_accepted) {
            callbacks.source_accepted(stream.origin);
        }
    }
};

MetadataReplicationController::MetadataReplicationController(Options options, Callbacks callbacks)
    : impl_(std::make_unique<Impl>(std::move(options), std::move(callbacks)))
    , service_(std::make_unique<MetadataReplicationServiceGRpc>(*this)) {}

MetadataReplicationController::~MetadataReplicationController() { Stop(); }

void MetadataReplicationController::SetRecoveryCallbacks(RecoveryCallbacks callbacks) {
    if (impl_->stopped.load() || std::atomic_load(&impl_->bootstrap))
        return;
    MetadataBootstrap::Hooks hooks;
    if (impl_->options.local_slot) {
        hooks.receiver_process_id = impl_->receiver_process_id;
    }
    hooks.prepare_source = [this, retirements = callbacks.retired_instances](
                               const auto &endpoint, uint64_t &token, auto &streams) {
        auto &shared = *impl_->shared;
        std::unique_lock lock(shared.mutex);
        std::vector<std::string> retired;
        if (retirements) {
            const auto generation = shared.generation;
            lock.unlock();
            retired = retirements();
            lock.lock();
            if (generation != shared.generation) {
                return EC_MISMATCH;
            }
        }
        if (!shared.primary || shared.stopped || shared.bootstrapping || shared.recovering_peer)
            return EC_ERROR;
        std::shared_ptr<Impl::PeerTransport> peer;
        if (!impl_->options.source_peers.empty()) {
            const auto target = std::find_if(shared.streams.begin(), shared.streams.end(), [&](const auto &stream) {
                return stream->peer && stream->peer->endpoint == endpoint;
            });
            if (target == shared.streams.end() || shared.next_recovery_token == std::numeric_limits<uint64_t>::max()) {
                return EC_MISMATCH;
            }
            peer = (*target)->peer;
        } else if (endpoint != shared.peer_endpoint && impl_->PeerReserved()) {
            return EC_EXIST;
        }
        // Only the recovering peer drops retired instances. Other peers retain
        // their current stream sets and handoff barriers.
        if (!retired.empty()) {
            auto excluded = [&](const auto &stream) {
                const auto &id = stream->spec.origin.instance_id;
                return stream->peer == peer && std::find(retired.begin(), retired.end(), id) != retired.end();
            };
            if (shared.active_handoff ||
                std::none_of(shared.streams.begin(), shared.streams.end(), [&](const auto &stream) {
                    return stream->peer == peer && !excluded(stream);
                })) {
                return EC_MISMATCH;
            }
            for (auto it = shared.by_instance.begin(); it != shared.by_instance.end();) {
                if (excluded(it->second)) {
                    ++it->second->session_generation;
                    Impl::ReleaseConsumers(*it->second);
                    if (!peer) {
                        it->second->spec.buffer->UnregisterInstance(it->first);
                    }
                    it = shared.by_instance.erase(it);
                } else {
                    ++it;
                }
            }
            shared.streams.erase(std::remove_if(shared.streams.begin(), shared.streams.end(), excluded),
                                 shared.streams.end());
        }
        if (peer) {
            for (const auto &stream : shared.streams) {
                if (stream->peer == peer) {
                    streams.push_back({stream->spec, {}, {}, peer->consumer_slot});
                }
            }
            shared.recovering_peer = peer;
            token = shared.recovery_token = ++shared.next_recovery_token;
            shared.CancelCalls(peer.get());
            for (const auto &stream : shared.streams) {
                if (stream->peer == peer) {
                    ++stream->session_generation;
                    stream->state = MetadataReplicationState::kRecovering;
                }
            }
            return EC_OK;
        }
        impl_->shared->bootstrapping = true;
        token = ++impl_->shared->transport_generation;
        shared.CancelCalls();
        for (const auto &stream : impl_->shared->streams) {
            auto &recovery = streams.emplace_back();
            recovery.spec = stream->spec;
            if (!impl_->shared->recovery_aborted && endpoint == impl_->shared->peer_endpoint &&
                !stream->peer_process_id.empty()) {
                recovery.previous_copy_id = impl_->shared->peer_copy_id.empty() ? stream->spec.origin.InitialStandbyId()
                                                                                : impl_->shared->peer_copy_id;
                for (const auto &lane : stream->lanes)
                    recovery.memory.push_back(lane.memory);
            }
            stream->state = MetadataReplicationState::kRecovering;
        }
        return EC_OK;
    };
    hooks.resume_source = [this](const auto &endpoint, uint64_t token, const auto &copy_id) {
        auto stub = wire::MetadataReplicationService::NewStub(metadata_replication_detail::RecoveryChannel(endpoint));
        std::lock_guard lock(impl_->shared->mutex);
        if (!impl_->shared->primary || impl_->shared->stopped || !impl_->shared->bootstrapping ||
            impl_->shared->transport_generation != token)
            return false;
        impl_->stub = std::move(stub);
        impl_->shared->peer_endpoint = endpoint;
        impl_->shared->peer_copy_id = copy_id;
        impl_->shared->recovery_aborted = false;
        impl_->shared->peer_last_success = {};
        impl_->shared->peer_connect_until = Clock::now() + impl_->PeerReservationDuration();
        impl_->shared->bootstrapping = false;
        ++impl_->shared->transport_generation;
        for (const auto &stream : impl_->shared->streams) {
            stream->state = MetadataReplicationState::kConnecting;
            stream->session_id.clear();
            stream->peer_process_id.clear();
            stream->opening = false;
            stream->progress_busy = false;
            stream->invalidation_pending = false;
            stream->invalidation_busy = false;
            stream->next_open = Clock::now();
            for (auto &lane : stream->lanes)
                lane = {};
        }
        impl_->shared->wake.notify_all();
        return true;
    };
    if (!impl_->options.source_peers.empty()) {
        hooks.reserve_recovery_cursor = [this](uint64_t token, const auto &instance, uint32_t lane_id, uint64_t start) {
            auto &shared = *impl_->shared;
            std::lock_guard lock(shared.mutex);
            if (!shared.primary || !shared.recovering_peer || token != shared.recovery_token) {
                return MetadataReplicationBuffer::ConsumerGeneration{0};
            }
            const auto [first, last] = shared.by_instance.equal_range(instance);
            for (auto it = first; it != last; ++it) {
                auto &stream = *it->second;
                if (stream.peer != shared.recovering_peer || lane_id >= stream.lanes.size()) {
                    continue;
                }
                auto &lane = stream.lanes[lane_id];
                auto &buffer = *stream.spec.buffer;
                const auto slot = stream.peer->consumer_slot;
                auto next = buffer.RegisterConsumer(instance, lane_id, slot, start, lane.consumer);
                if (!next && lane.consumer) {
                    // 窗口压力可能已清掉旧游标，仅在 slot 仍为空且起点可保留时重建。
                    next = buffer.RegisterConsumer(instance, lane_id, slot, start);
                }
                if (next) {
                    lane.consumer = next;
                }
                return next;
            }
            return MetadataReplicationBuffer::ConsumerGeneration{0};
        };
        hooks.resume_peer = [this](uint64_t token, const auto &process_id, const auto &copy_id, const auto &progress) {
            auto &shared = *impl_->shared;
            std::lock_guard lock(shared.mutex);
            const auto peer = shared.recovering_peer;
            if (!shared.primary || !peer || token != shared.recovery_token) {
                return false;
            }
            std::vector<std::pair<Impl::SourceStream *, const MetadataBootstrap::RecoveredProgress *>> ready;
            for (const auto &position : progress) {
                const auto [first, last] = shared.by_instance.equal_range(position.instance_id);
                const auto match = std::find_if(first, last, [&](const auto &entry) {
                    return entry.second->peer == peer;
                });
                if (match == last || match->second->state != MetadataReplicationState::kRecovering ||
                    match->second->lanes.size() != position.received.size() ||
                    position.received.size() != position.offered.size() ||
                    position.received.size() != position.required_memory.size()) {
                    return false;
                }
                const auto &stream = *match->second;
                for (uint32_t i = 0; i < stream.lanes.size(); ++i) {
                    if (!stream.spec.buffer->AcknowledgeConsumer(position.instance_id,
                                                                 i,
                                                                 peer->consumer_slot,
                                                                 stream.lanes[i].consumer,
                                                                 position.received[i])) {
                        return false;
                    }
                }
                ready.emplace_back(match->second.get(), &position);
            }
            if (ready.size() != static_cast<size_t>(std::count_if(
                                    shared.streams.begin(), shared.streams.end(), [&](const auto &stream) {
                                        return stream->peer == peer;
                                    }))) {
                return false;
            }
            for (const auto &[stream, position] : ready) {
                stream->state = MetadataReplicationState::kConnecting;
                stream->session_id.clear();
                stream->peer_process_id = process_id;
                stream->recovered_copy_id = copy_id;
                stream->opening = false;
                stream->progress_busy = false;
                stream->invalidation_pending = false;
                stream->invalidation_busy = false;
                stream->next_open = Clock::now();
                for (size_t i = 0; i < stream->lanes.size(); ++i) {
                    auto &lane = stream->lanes[i];
                    lane.memory = 0;
                    lane.durable = 0;
                    lane.busy = false;
                    lane.dirty = true;
                    lane.recovery_floor = position->required_memory[i];
                    lane.sent = position->offered[i];
                }
            }
            shared.recovering_peer.reset();
            shared.recovery_token = 0;
            shared.wake.notify_all();
            return true;
        };
    }
    hooks.abandon_source = [this](uint64_t token) {
        auto &shared = *impl_->shared;
        std::lock_guard lock(shared.mutex);
        if (shared.recovering_peer && token == shared.recovery_token) {
            for (const auto &stream : shared.streams) {
                if (stream->peer == shared.recovering_peer) {
                    stream->opening = false;
                    stream->invalidation_busy = false;
                    Impl::NeedsBootstrap(*stream);
                }
            }
            shared.recovering_peer.reset();
            shared.recovery_token = 0;
            shared.wake.notify_all();
            return;
        }
        if (!impl_->shared->bootstrapping || impl_->shared->transport_generation != token)
            return;
        impl_->shared->bootstrapping = false;
        // Keep the old session for revocation, but never resume from an abandoned inbox's receipts.
        impl_->shared->recovery_aborted = true;
        ++impl_->shared->transport_generation;
        for (const auto &stream : impl_->shared->streams) {
            if (stream->state == MetadataReplicationState::kRecovering) {
                stream->opening = false;
                stream->invalidation_busy = false;
                Impl::NeedsBootstrap(*stream);
            }
        }
        impl_->shared->wake.notify_all();
    };
    hooks.admit_receiver = [this](const auto &origins) {
        return InstallReceiver(origins, impl_->recovery_receiver_generation.load(), {});
    };
    std::atomic_store(&impl_->bootstrap,
                      std::make_shared<MetadataBootstrap>(impl_->options, std::move(callbacks), std::move(hooks)));
}

bool MetadataReplicationController::InstallReceiver(const std::vector<MetadataReplicationOrigin> &origins,
                                                    uint64_t generation,
                                                    const std::function<bool()> &rebind) {
    std::vector<std::shared_ptr<Impl::ReceiverStream>> streams;
    std::unordered_map<std::string, std::shared_ptr<Impl::ReceiverStream>> receivers;
    for (const auto &origin : origins) {
        if (!ValidOrigin(origin) || !impl_->callbacks.get_progress ||
            !ValidProgress(impl_->callbacks.get_progress(origin.instance_id), origin.lane_count) ||
            (impl_->callbacks.validate_stream && !impl_->callbacks.validate_stream(origin, false)))
            return false;
        auto stream = std::make_shared<Impl::ReceiverStream>(origin);
        stream->published = true;
        // This identity was installed by the recovery protocol, not an empty handshake.
        stream->confirmed.store(true);
        if (!receivers.emplace(origin.instance_id, stream).second)
            return false;
        streams.push_back(std::move(stream));
    }
    if (streams.empty())
        return false;
    std::sort(streams.begin(), streams.end(), [](const auto &left, const auto &right) {
        return left->origin.instance_id < right->origin.instance_id;
    });
    {
        std::lock_guard lock(impl_->receiver_mutex);
        std::unique_lock memory(impl_->receiver_memory_mutex);
        if (impl_->stopped.load() || impl_->receiver_generation.load() != generation)
            return false;
        auto directory =
            Impl::PrepareReceiverDirectory(std::make_shared<const Impl::ReceiverSnapshot>(std::move(streams)));
        if (rebind && !rebind()) {
            return false;
        }
        impl_->receivers.swap(receivers);
        std::atomic_store(&impl_->receiver_directory, std::move(directory));
        impl_->receiver_enabled.store(true, std::memory_order_release);
        if (impl_->receiver_generation.load() != generation) {
            RevokeReceiver();
            return false;
        }
    }
    if (impl_->callbacks.source_accepted) {
        for (const auto &origin : origins) {
            impl_->callbacks.source_accepted(origin);
        }
    }
    return true;
}

bool MetadataReplicationController::RebindReceiver(const std::vector<MetadataReplicationOrigin> &origins,
                                                   const std::function<bool()> &rebind) {
    if (!rebind || !impl_->options.local_slot || RecoveryRunning()) {
        return false;
    }
    FreezeReceiver();
    return InstallReceiver(origins, impl_->receiver_generation.load(), rebind);
}

bool MetadataReplicationController::StartRecovery(const std::string &source_endpoint,
                                                  const std::string &receiver_endpoint,
                                                  std::function<void()> before_begin) {
    const auto bootstrap = std::atomic_load(&impl_->bootstrap);
    if (!bootstrap || impl_->stopped.load() || bootstrap->Running())
        return false;
    FreezeReceiver();
    const auto generation = impl_->receiver_generation.load();
    impl_->recovery_receiver_generation.store(generation);
    auto clear_receiver = [this, generation] {
        std::lock_guard lock(impl_->receiver_mutex);
        std::unique_lock memory(impl_->receiver_memory_mutex);
        if (impl_->stopped.load() || impl_->receiver_generation.load() != generation)
            return false;
        impl_->receivers.clear();
        std::atomic_store(&impl_->receiver_directory,
                          Impl::PrepareReceiverDirectory(std::make_shared<const Impl::ReceiverSnapshot>())->revoked);
        return true;
    };
    if (!before_begin)
        return clear_receiver() && bootstrap->Start(source_endpoint, receiver_endpoint);
    return bootstrap->Start(source_endpoint, receiver_endpoint, [clear_receiver, reset = std::move(before_begin)] {
        if (!clear_receiver())
            throw std::runtime_error("recovery receiver role was revoked");
        reset();
    });
}
bool MetadataReplicationController::RunLocalRecovery(const std::function<MetadataRecoveryFailure()> &recover) {
    const auto bootstrap = std::atomic_load(&impl_->bootstrap);
    return bootstrap && !impl_->stopped.load() && bootstrap->RunLocal(recover);
}
bool MetadataReplicationController::CanInstallCheckpoint(const MetadataCheckpoint &checkpoint) const {
    const auto bootstrap = std::atomic_load(&impl_->bootstrap);
    return bootstrap && bootstrap->CanInstallCheckpoint(checkpoint);
}
void MetadataReplicationController::CancelRecovery() noexcept {
    RevokeReceiver();
    if (const auto bootstrap = std::atomic_load(&impl_->bootstrap))
        bootstrap->Cancel();
}
void MetadataReplicationController::SetRecoveryCompletionHookForTesting(std::function<void(bool)> hook) {
    if (const auto bootstrap = std::atomic_load(&impl_->bootstrap))
        bootstrap->SetCompletionHookForTesting(std::move(hook));
}
bool MetadataReplicationController::RecoveryRunning() const noexcept {
    const auto bootstrap = std::atomic_load(&impl_->bootstrap);
    return bootstrap && bootstrap->Running();
}
MetadataReplicationController::RecoverySnapshot MetadataReplicationController::GetRecoverySnapshot() const {
    const auto bootstrap = std::atomic_load(&impl_->bootstrap);
    return bootstrap ? bootstrap->Snapshot() : RecoverySnapshot{};
}

bool MetadataReplicationController::StartSource(const MetadataReplicationSourceIdentity &identity,
                                                const std::vector<MetadataReplicationStreamSpec> &streams) {
    std::lock_guard stop_lock(impl_->stop_mutex);
    const auto &options = impl_->options;
    const bool multi = !options.source_peers.empty();
    if (!impl_->ValidOptions() || identity.source_id.empty() || identity.leader_epoch == 0 || impl_->stopped.load() ||
        (!multi && (options.peer_endpoint.empty() || options.local_slot.has_value())) ||
        (multi && (options.topology_id.empty() || !options.peer_endpoint.empty() ||
                   options.source_peers.size() >= Impl::kMaxTopologyMembers ||
                   options.worker_count < options.source_peers.size()))) {
        return false;
    }
    std::vector<std::shared_ptr<Impl::PeerTransport>> peers;
    std::unordered_set<std::string> endpoints;
    std::unordered_set<uint32_t> slots;
    for (const auto &peer : options.source_peers) {
        if (peer.slot >= Impl::kMaxTopologyMembers || peer.slot == options.local_slot || peer.endpoint.empty() ||
            !endpoints.insert(peer.endpoint).second || !slots.insert(peer.slot).second) {
            return false;
        }
        peers.push_back(std::make_shared<Impl::PeerTransport>(Impl::PeerTransport{
            peer.slot,
            static_cast<uint32_t>(peers.size()),
            peer.endpoint,
            wire::MetadataReplicationService::NewStub(RecoveryChannel(peer.endpoint))}));
    }
    std::vector<std::shared_ptr<Impl::SourceStream>> prepared;
    std::unordered_set<std::string> instances;
    std::unordered_set<MetadataReplicationBuffer *> buffers;
    for (const auto &spec : streams) {
        MetadataReplicationOrigin stored;
        if (!spec.buffer || !ValidOrigin(spec.origin) || spec.origin.group_id != impl_->options.group_id ||
            spec.origin.baseline_id != impl_->options.baseline_id || spec.origin.source_id != identity.source_id ||
            spec.origin.leader_epoch != identity.leader_epoch || !instances.insert(spec.origin.instance_id).second ||
            !spec.buffer->GetOrigin(spec.origin.instance_id, stored) || !SameOrigin(spec.origin, stored)) {
            return false;
        }
        const bool supports_targets = multi ? std::all_of(peers.begin(), peers.end(), [&](const auto &peer) {
            return spec.buffer->SupportsConsumerSlot(peer->consumer_slot);
        }) : !spec.buffer->SupportsConsumerSlot(0);
        if (!supports_targets) {
            return false;
        }
        if (multi) {
            for (const auto &peer : peers) {
                prepared.push_back(std::make_shared<Impl::SourceStream>(spec));
                prepared.back()->peer = peer;
            }
        } else {
            prepared.push_back(std::make_shared<Impl::SourceStream>(spec));
        }
        buffers.insert(spec.buffer.get());
    }
    auto shared = impl_->shared;
    uint64_t generation = 0;
    std::vector<std::shared_ptr<Impl::SourceStream>> retired;
    if (!multi && !impl_->stub) {
        impl_->stub = wire::MetadataReplicationService::NewStub(
            metadata_replication_detail::RecoveryChannel(impl_->options.peer_endpoint));
    }
    {
        std::lock_guard lock(shared->mutex);
        if (shared->primary || shared->stopped) {
            return false;
        }
        if (multi) {
            for (const auto &stream : shared->streams) {
                Impl::ReleaseConsumers(*stream);
            }
            // 先保护所有目标的起点，再开放发送。快备可能先建流并确认，不能让它提前裁掉慢备的起点。
            for (const auto &stream : prepared) {
                for (uint32_t i = 0; i < stream->lanes.size(); ++i) {
                    stream->lanes[i].consumer = stream->spec.buffer->RegisterConsumer(
                        stream->spec.origin.instance_id, i, stream->peer->consumer_slot, 0);
                    if (!stream->lanes[i].consumer) {
                        for (const auto &registered : prepared) {
                            Impl::ReleaseConsumers(*registered);
                        }
                        return false;
                    }
                }
            }
        }
        retired.swap(shared->streams);
        shared->streams = prepared;
        shared->by_instance.clear();
        shared->next_stream = 0;
        for (const auto &stream : prepared) {
            shared->by_instance.emplace(stream->spec.origin.instance_id, stream);
        }
        shared->primary = true;
        shared->active_handoff = 0;
        shared->peer_copy_id.clear();
        shared->recovery_aborted = false;
        shared->peer_last_success = {};
        shared->peer_connect_until = {};
        shared->bootstrapping = false;
        generation = ++shared->generation;
    }
    const std::weak_ptr<Impl::Shared> weak(shared);
    for (auto *buffer : buffers) {
        buffer->SetWakeCallback([weak, generation](const MetadataReplicationOrigin &origin, uint32_t lane) {
            if (auto shared = weak.lock()) {
                std::unique_lock lock(shared->mutex);
                if (!shared->primary || shared->generation != generation) {
                    return;
                }
                bool wake = false;
                const auto [first, last] = shared->by_instance.equal_range(origin.instance_id);
                for (auto it = first; it != last; ++it) {
                    if (!SameOrigin(it->second->spec.origin, origin)) {
                        continue;
                    }
                    if (lane == std::numeric_limits<uint32_t>::max()) {
                        Impl::NeedsBootstrap(*it->second);
                        wake = true;
                    } else if (lane < it->second->lanes.size()) {
                        // A busy worker rechecks dirty after its RPC. Do not wake idle workers for the same work.
                        auto &position = it->second->lanes[lane];
                        wake |= !position.busy && !position.dirty;
                        position.dirty = true;
                    }
                }
                lock.unlock();
                if (wake) {
                    shared->wake.notify_all();
                }
            }
        });
    }
    try {
        if (impl_->workers.empty()) {
            for (size_t i = 0; i < impl_->options.worker_count; ++i) {
                impl_->workers.emplace_back([this, i] { impl_->Run(i); });
            }
        }
        {
            std::lock_guard lock(shared->mutex);
            if (shared->primary && shared->generation == generation) {
                // 复用的 worker 可能在回调安装前已读空窗口，补一次唤醒以覆盖该间隙的写入。
                for (const auto &stream : shared->streams) {
                    for (auto &lane : stream->lanes) {
                        lane.dirty = true;
                    }
                }
            }
            shared->wake.notify_all();
        }
    } catch (...) {
        {
            std::lock_guard lock(shared->mutex);
            shared->primary = false;
            shared->stopped = true;
            for (const auto &stream : shared->streams) {
                Impl::ReleaseConsumers(*stream);
            }
            shared->CancelCalls();
            shared->wake.notify_all();
        }
        for (auto &worker : impl_->workers) {
            worker.join();
        }
        impl_->stopped.store(true);
        return false;
    }
    return true;
}

bool MetadataReplicationController::AddSourceStream(const MetadataReplicationStreamSpec &spec) {
    MetadataReplicationOrigin stored;
    if (!spec.buffer || !ValidOrigin(spec.origin) || !spec.buffer->GetOrigin(spec.origin.instance_id, stored) ||
        !SameOrigin(spec.origin, stored) || !impl_->options.source_peers.empty()) {
        return false;
    }
    auto &shared = *impl_->shared;
    std::lock_guard lock(shared.mutex);
    if (!shared.primary || shared.stopped || shared.active_handoff || shared.bootstrapping || shared.streams.empty() ||
        shared.streams.front()->spec.buffer != spec.buffer || shared.by_instance.count(spec.origin.instance_id)) {
        return false;
    }
    auto stream = std::make_shared<Impl::SourceStream>(spec);
    stream->new_instance = true;
    shared.streams.push_back(stream);
    shared.by_instance.emplace(spec.origin.instance_id, stream);
    shared.wake.notify_all();
    return true;
}

void MetadataReplicationController::StopSource() noexcept {
    std::lock_guard lock(impl_->shared->mutex);
    impl_->shared->primary = false;
    impl_->shared->active_handoff = 0;
    impl_->shared->bootstrapping = false;
    impl_->shared->recovering_peer.reset();
    impl_->shared->recovery_token = 0;
    if (const auto bootstrap = std::atomic_load(&impl_->bootstrap))
        bootstrap->RevokeSource();
    ++impl_->shared->generation;
    impl_->shared->CancelCalls();
    for (const auto &stream : impl_->shared->streams) {
        stream->state = MetadataReplicationState::kStopped;
    }
    impl_->shared->wake.notify_all();
}

void MetadataReplicationController::RevokeReceiver() noexcept {
    ++impl_->receiver_generation;
    impl_->receiver_enabled.store(false, std::memory_order_release);
    ++impl_->read_generation;
    auto directory = std::atomic_load(&impl_->receiver_directory);
    while (directory && directory->revoked) {
        const auto revoked = directory->revoked;
        if (std::atomic_compare_exchange_weak(&impl_->receiver_directory, &directory, revoked)) {
            break;
        }
    }
}

void MetadataReplicationController::FreezeReceiver() {
    RevokeReceiver();
    std::unique_lock lock(impl_->receiver_memory_mutex);
}

bool MetadataReplicationController::HasHealthyReceiverStreams() const {
    return !impl_->stopped.load() && Impl::HealthyReceiverDirectory(std::atomic_load(&impl_->receiver_directory));
}

uint64_t MetadataReplicationController::ReceiverReadGeneration() const noexcept {
    return impl_->receiver_enabled.load() && !impl_->stopped.load() ? impl_->read_generation.load() : 0;
}

bool MetadataReplicationController::HasRecentReceiverContact() const {
    const auto directory = std::atomic_load(&impl_->receiver_directory);
    // Keep short disconnects readable, but do not renew an indefinitely stale copy from Redis alone.
    const auto grace =
        std::max(impl_->PeerReservationDuration(), std::chrono::milliseconds(impl_->options.retry_interval_ms * 4));
    const auto cutoff = Clock::now() - grace;
    return ReceiverReadGeneration() && Impl::HealthyReceiverDirectory(directory) &&
           std::all_of(directory->streams->begin(), directory->streams->end(), [&](const auto &stream) {
               const auto contact = stream->last_contact.load();
               return contact != Clock::time_point{} && contact > cutoff;
           });
}

bool MetadataReplicationController::AwaitingSourceConfirmation() const {
    const auto directory = std::atomic_load(&impl_->receiver_directory);
    const auto now = Clock::now();
    return impl_->receiver_enabled.load() &&
           std::any_of(directory->streams->begin(), directory->streams->end(), [&](const auto &stream) {
               return !stream->failed.load() && !stream->window_gap.load() && !stream->confirmed.load() &&
                      now < stream->confirm_by;
           });
}

bool MetadataReplicationController::HasHealthyReceiverStreams(const std::vector<MetadataReplicationOrigin> &expected,
                                                              bool require_connection) const {
    return impl_->MatchesReceiver(expected, require_connection, false);
}

bool MetadataReplicationController::CanRetainReceiver(const std::vector<MetadataReplicationOrigin> &expected) const {
    return impl_->MatchesReceiver(expected, false, true);
}

void MetadataReplicationController::Stop() noexcept {
    std::lock_guard stop_lock(impl_->stop_mutex);
    if (impl_->stopped.exchange(true)) {
        return;
    }
    RevokeReceiver();
    StopSource();
    if (const auto bootstrap = std::atomic_load(&impl_->bootstrap))
        bootstrap->Stop();
    {
        std::lock_guard lock(impl_->shared->mutex);
        impl_->shared->stopped = true;
        for (const auto &stream : impl_->shared->streams) {
            Impl::ReleaseConsumers(*stream);
        }
        impl_->shared->wake.notify_all();
    }
    for (auto &worker : impl_->workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

grpc::Service *MetadataReplicationController::grpc_service() noexcept { return service_.get(); }

std::vector<MetadataReplicationStreamProgress> MetadataReplicationController::GetSnapshot() const {
    std::lock_guard lock(impl_->shared->mutex);
    std::vector<MetadataReplicationStreamProgress> result;
    for (const auto &stream : impl_->shared->streams) {
        MetadataReplicationStreamProgress progress;
        progress.instance_id = stream->spec.origin.instance_id;
        progress.peer_endpoint = stream->peer ? stream->peer->endpoint : impl_->shared->peer_endpoint;
        if (stream->peer) {
            progress.peer_slot = stream->peer->slot;
            progress.peer_owner = stream->peer_owner;
            progress.copy_id = stream->confirmed_copy_id;
            progress.confirmed = stream->confirmed;
        }
        progress.state = stream->state;
        progress.backup = stream->backup;
        for (const auto &lane : stream->spec.buffer->Stats(progress.instance_id).lanes) {
            progress.published.push_back(lane.published_sequence);
        }
        for (const auto &lane : stream->lanes) {
            progress.memory.push_back(lane.memory);
            progress.durable.push_back(lane.durable);
        }
        result.push_back(std::move(progress));
    }
    return result;
}

std::vector<std::pair<std::string, std::vector<uint64_t>>>
MetadataReplicationController::HandoffTarget::PublishedPositions() const {
    std::vector<std::pair<std::string, std::vector<uint64_t>>> positions;
    positions.reserve(streams_.size());
    for (const auto &stream : streams_) {
        positions.emplace_back(stream.instance_id, stream.published);
    }
    return positions;
}

ErrorCode MetadataReplicationController::CaptureHandoffTarget(uint64_t epoch,
                                                             HandoffTarget &target,
                                                             std::optional<uint32_t> peer_slot) {
    auto &shared = *impl_->shared;
    std::lock_guard lock(shared.mutex);
    if (!impl_->options.source_peers.empty() && !peer_slot) {
        return EC_UNIMPLEMENTED;
    }
    if (impl_->options.source_peers.empty() && peer_slot) {
        return EC_BADARGS;
    }
    if (shared.active_handoff != 0) {
        return EC_EXIST;
    }
    if (epoch == 0 || shared.stopped || !shared.primary || shared.bootstrapping || shared.streams.empty()) {
        return EC_NOENT;
    }
    HandoffTarget captured;
    captured.source_generation_ = shared.generation;
    captured.transport_generation_ = shared.transport_generation;
    captured.peer_slot_ = peer_slot;
    for (size_t i = 0; i < shared.streams.size(); ++i) {
        const auto &stream = shared.streams[i];
        if (peer_slot && (!stream->peer || stream->peer->slot != *peer_slot)) {
            continue;
        }
        if (stream->state != MetadataReplicationState::kStreaming || stream->session_id.empty() ||
            stream->peer_process_id.empty() || (peer_slot && stream->confirmed_copy_id.empty()) ||
            stream->spec.origin.leader_epoch != epoch) {
            return EC_NOENT;
        }
        if (captured.streams_.empty()) {
            captured.peer_process_id_ = stream->peer_process_id;
            captured.peer_owner_ = stream->peer_owner;
            captured.copy_id_ = stream->confirmed_copy_id;
        } else if (stream->peer_process_id != captured.peer_process_id_ ||
                   (peer_slot && (stream->confirmed_copy_id != captured.copy_id_ ||
                                  stream->peer_owner != captured.peer_owner_))) {
            return EC_MISMATCH;
        }
        const auto stats = stream->spec.buffer->Stats(stream->spec.origin.instance_id);
        MetadataReplicationOrigin current;
        if (!stats.active || stats.capture_failed || stats.lanes.size() != stream->lanes.size() ||
            !stream->spec.buffer->GetOrigin(stream->spec.origin.instance_id, current) ||
            !SameOrigin(stream->spec.origin, current)) {
            return EC_MISMATCH;
        }
        auto &entry = captured.streams_.emplace_back();
        entry.index = i;
        entry.session_generation = stream->session_generation;
        entry.instance_id = stream->spec.origin.instance_id;
        entry.session_id = stream->session_id;
        entry.peer_process_id = stream->peer_process_id;
        for (const auto &lane : stats.lanes) {
            entry.published.push_back(lane.published_sequence);
        }
    }
    if (captured.streams_.empty()) {
        return EC_NOENT;
    }
    captured.id_ = ++shared.next_handoff_id;
    shared.active_handoff = captured.id_;
    target = std::move(captured);
    return EC_OK;
}

ErrorCode MetadataReplicationController::CheckHandoffTarget(const HandoffTarget &target) {
    auto &shared = *impl_->shared;
    std::lock_guard lock(shared.mutex);
    if (target.id_ == 0 || target.id_ != shared.active_handoff || shared.stopped || !shared.primary ||
        shared.bootstrapping || shared.generation != target.source_generation_ ||
        shared.transport_generation != target.transport_generation_ ||
        (!target.peer_slot_ && shared.streams.size() != target.streams_.size())) {
        return EC_MISMATCH;
    }
    const auto now = Clock::now();
    bool ready = true;
    for (const auto &entry : target.streams_) {
        if (entry.index >= shared.streams.size()) {
            return EC_MISMATCH;
        }
        auto &stream = *shared.streams[entry.index];
        if (stream.state == MetadataReplicationState::kNeedsBootstrap || stream.session_id != entry.session_id ||
            stream.peer_process_id != entry.peer_process_id ||
            (target.peer_slot_ && (!stream.peer || stream.peer->slot != *target.peer_slot_ ||
                                   stream.state != MetadataReplicationState::kStreaming ||
                                   stream.session_generation != entry.session_generation ||
                                   stream.confirmed_copy_id != target.copy_id_ || stream.peer_owner != target.peer_owner_))) {
            return EC_MISMATCH;
        }
        const auto stats = stream.spec.buffer->Stats(stream.spec.origin.instance_id);
        MetadataReplicationOrigin current;
        if (!stats.active || stats.capture_failed || stats.lanes.size() != entry.published.size() ||
            !stream.spec.buffer->GetOrigin(stream.spec.origin.instance_id, current) ||
            !SameOrigin(stream.spec.origin, current)) {
            return EC_MISMATCH;
        }
        bool caught_up = stream.state == MetadataReplicationState::kStreaming;
        for (size_t lane = 0; lane < stats.lanes.size(); ++lane) {
            const auto published = entry.published[lane];
            const auto memory = stream.lanes[lane].memory;
            if (stats.lanes[lane].published_sequence != published ||
                (memory < published && memory + 1 < stats.lanes[lane].first_available_sequence)) {
                return EC_MISMATCH;
            }
            caught_up = caught_up && memory == published;
        }
        if (!caught_up) {
            ready = false;
            continue;
        }
        if (stream.handoff_confirmed == target.id_ && now - stream.handoff_confirmed_at <= std::chrono::seconds(1)) {
            continue;
        }
        ready = false;
        if (stream.handoff_probe != target.id_ || stream.handoff_confirmed == target.id_) {
            stream.handoff_probe = target.id_;
            stream.handoff_confirmed = 0;
            stream.next_progress = now;
            shared.wake.notify_all();
        }
    }
    return ready ? EC_OK : EC_NOENT;
}

void MetadataReplicationController::CancelHandoffTarget(const HandoffTarget &target) noexcept {
    auto &shared = *impl_->shared;
    std::lock_guard lock(shared.mutex);
    if (target.id_ == shared.active_handoff) {
        shared.active_handoff = 0;
    }
}

void MetadataReplicationController::OpenSession(const wire::OpenSessionRequest &request,
                                                wire::OpenSessionResponse &response) {
    auto origin = DecodeOrigin(request.origin());
    const auto generation = impl_->receiver_generation.load();
    if (impl_->stopped.load() || !impl_->receiver_enabled.load(std::memory_order_acquire) ||
        !impl_->callbacks.validate_source || !impl_->callbacks.open_instance || !impl_->callbacks.apply_batch ||
        !impl_->callbacks.get_progress) {
        SetStatus(*response.mutable_status(), wire::NOT_READY);
        return;
    }
    if (!impl_->ValidOptions() || request.origin().protocol_version() != kReplicationProtocolVersion ||
        !ValidOrigin(origin) || origin.group_id != impl_->options.group_id ||
        origin.baseline_id != impl_->options.baseline_id || request.ByteSizeLong() > impl_->options.max_batch_bytes) {
        SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "replication identity mismatch");
        return;
    }
    const auto local_slot = impl_->options.local_slot;
    if (local_slot.has_value() != request.has_target() ||
        (local_slot && (request.target().slot() != *local_slot ||
                        request.target().topology_id() != impl_->options.topology_id))) {
        SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "replica target mismatch");
        return;
    }
    if (local_slot) {
        *response.mutable_target() = request.target();
    }
    const auto bootstrap = std::atomic_load(&impl_->bootstrap);
    if (!(bootstrap && bootstrap->Allows(origin)) && !impl_->callbacks.validate_source(origin)) {
        SetStatus(*response.mutable_status(), wire::NOT_READY, "source is not authorized");
        return;
    }
    const auto admitted = [this, generation, &origin] {
        return impl_->receiver_generation.load() == generation && impl_->receiver_enabled.load() &&
               (!impl_->callbacks.validate_stream || impl_->callbacks.validate_stream(origin, false));
    };
    if (request.recovery_required()) {
        std::unique_lock lock(impl_->receiver_mutex, std::try_to_lock);
        if (!lock.owns_lock()) {
            SetStatus(*response.mutable_status(), wire::NOT_READY);
            return;
        }
        std::shared_lock memory(impl_->receiver_memory_mutex);
        if (!admitted()) {
            SetStatus(*response.mutable_status(), wire::NOT_READY);
            return;
        }
        const auto it = impl_->receivers.find(origin.instance_id);
        if (request.replica_process_id() != impl_->receiver_process_id || it == impl_->receivers.end() ||
            request.replica_session_id().empty() || it->second->session_id != request.replica_session_id() ||
            !SameOrigin(it->second->origin, origin)) {
            SetStatus(*response.mutable_status(), wire::STALE_SESSION);
            return;
        }
        if (!it->second->window_gap.exchange(true)) {
            ++impl_->read_generation;
        }
        SetStatus(*response.mutable_status(), wire::OK);
        return;
    }
    if (request.requires_existing_baseline() &&
        !ValidProgress(impl_->callbacks.get_progress(origin.instance_id), origin.lane_count)) {
        SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "replication requires an installed baseline");
        return;
    }
    std::unique_lock lock(impl_->receiver_mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
        SetStatus(*response.mutable_status(), wire::NOT_READY, "replica initialization is busy");
        return;
    }
    if (!admitted()) {
        SetStatus(*response.mutable_status(), wire::NOT_READY, "replica role was revoked");
        return;
    }
    auto it = impl_->receivers.find(origin.instance_id);
    if (it == impl_->receivers.end()) {
        // The store serializes idempotent opens. Do not hold the directory lock across disk I/O.
        origin.local_copy_id = local_slot ? origin.InitialStandbyIdForSlot(*local_slot) : origin.InitialStandbyId();
        if (!local_slot && !impl_->receivers.empty()) {
            const auto &copy = impl_->receivers.begin()->second->origin;
            if (SameHistory(copy, origin)) {
                origin.local_copy_id = copy.local_copy_id;
            }
        }
        lock.unlock();
        const auto ec = impl_->callbacks.open_instance(origin, admitted);
        lock.lock();
        if (!admitted()) {
            SetStatus(*response.mutable_status(), wire::NOT_READY, "replica role was revoked");
            return;
        }
        if (ec != EC_OK) {
            SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "replica baseline is unavailable");
            return;
        }
        it = impl_->receivers.find(origin.instance_id);
        if (it == impl_->receivers.end()) {
            auto stream = std::make_shared<Impl::ReceiverStream>(origin);
            stream->confirm_by = Clock::now() + impl_->PeerReservationDuration();
            it = impl_->receivers.emplace(origin.instance_id, std::move(stream)).first;
        }
    }
    const auto stream = it->second;
    if (!SameOrigin(stream->origin, origin) || stream->failed.load() || stream->window_gap.load()) {
        SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP);
        return;
    }
    std::shared_lock memory_lock(impl_->receiver_memory_mutex);
    if (impl_->stopped.load() || !admitted()) {
        SetStatus(*response.mutable_status(), wire::NOT_READY, "replica role was revoked");
        return;
    }
    const auto progress = impl_->callbacks.get_progress(origin.instance_id);
    if (!ValidProgress(progress, origin.lane_count)) {
        impl_->FailReceiver(*stream);
        SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "invalid replica progress");
        return;
    }
    response.set_session_id(stream->session_id);
    response.set_replica_process_id(impl_->receiver_process_id);
    if (local_slot) {
        response.set_replica_copy_id(stream->origin.local_copy_id);
        response.set_replica_owner(impl_->options.local_owner);
    }
    EncodeProgress(progress, response);
    if (impl_->callbacks.get_backup_status) {
        EncodeBackup(impl_->callbacks.get_backup_status(origin.instance_id), *response.mutable_backup());
    }
    if (!stream->published) {
        auto previous = std::atomic_load(&impl_->receiver_directory);
        if (!previous || !previous->revoked) {
            SetStatus(*response.mutable_status(), wire::NOT_READY, "replica role was revoked");
            return;
        }
        auto snapshot = std::make_shared<Impl::ReceiverSnapshot>(*previous->streams);
        snapshot->push_back(stream);
        std::sort(snapshot->begin(), snapshot->end(), [](const auto &left, const auto &right) {
            return left->origin.instance_id < right->origin.instance_id;
        });
        auto directory = Impl::PrepareReceiverDirectory(std::move(snapshot));
        if (!admitted() || !std::atomic_compare_exchange_strong(&impl_->receiver_directory, &previous, directory)) {
            SetStatus(*response.mutable_status(), wire::NOT_READY, "replica role was revoked");
            return;
        }
        stream->published = true;
        ++impl_->read_generation;
    }
    SetStatus(*response.mutable_status(), wire::OK);
}

void MetadataReplicationController::ApplyBatch(const wire::ApplyBatchRequest &request,
                                               wire::ApplyBatchResponse &response) {
    if (impl_->stopped.load() || !impl_->receiver_enabled.load(std::memory_order_acquire)) {
        SetStatus(*response.mutable_status(), wire::NOT_READY);
        return;
    }
    std::shared_lock memory_lock(impl_->receiver_memory_mutex);
    if (!impl_->receiver_enabled.load(std::memory_order_acquire)) {
        SetStatus(*response.mutable_status(), wire::STALE_SESSION);
        return;
    }
    auto stream = impl_->FindReceiver(request.instance_id(), request.session_id());
    if (!stream) {
        SetStatus(*response.mutable_status(), wire::STALE_SESSION);
        return;
    }
    if (request.lane_id() >= stream->lanes.size() || request.first_sequence() == 0 || request.mutations_size() == 0 ||
        static_cast<size_t>(request.mutations_size()) > impl_->options.max_batch_records ||
        request.ByteSizeLong() > impl_->options.max_batch_bytes ||
        static_cast<uint64_t>(request.mutations_size() - 1) >
            std::numeric_limits<uint64_t>::max() - request.first_sequence()) {
        SetStatus(*response.mutable_status(), wire::INVALID_ARGUMENT);
        return;
    }
    std::unique_lock lane_lock(stream->lanes[request.lane_id()]->mutex, std::try_to_lock);
    if (!lane_lock.owns_lock()) {
        SetStatus(*response.mutable_status(), wire::NOT_READY, "replication lane is busy");
        return;
    }
    if (!impl_->receiver_enabled.load(std::memory_order_acquire) ||
        (impl_->callbacks.validate_stream &&
         !impl_->callbacks.validate_stream(stream->origin, stream->confirmed.load()))) {
        SetStatus(*response.mutable_status(), wire::NOT_READY, "replication authorization is no longer current");
        return;
    }
    auto progress = impl_->callbacks.get_progress(request.instance_id());
    if (stream->window_gap.load()) {
        SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP);
        return;
    }
    if (stream->failed.load() || !ValidProgress(progress, stream->lanes.size())) {
        impl_->FailReceiver(*stream);
        SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP);
        return;
    }
    const auto memory = progress.first[request.lane_id()];
    const auto last = request.first_sequence() + request.mutations_size() - 1;
    if (memory != std::numeric_limits<uint64_t>::max() && request.first_sequence() > memory + 1) {
        impl_->FailReceiver(*stream);
        SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "replication sequence gap");
        return;
    }
    if (last > memory) {
        const auto skipped = memory >= request.first_sequence() ? memory - request.first_sequence() + 1 : 0;
        std::vector<MetadataMutation> mutations;
        mutations.reserve(request.mutations_size() - skipped);
        for (size_t i = skipped; i < static_cast<size_t>(request.mutations_size()); ++i) {
            MetadataMutation mutation;
            if (!DecodeMutation(request.mutations(i), mutation) ||
                HashKey(mutation.key) % stream->origin.lane_count != request.lane_id()) {
                SetStatus(*response.mutable_status(), wire::INVALID_ARGUMENT);
                return;
            }
            mutations.push_back(std::move(mutation));
        }
        ErrorCode applied;
        try {
            applied = impl_->callbacks.apply_batch(
                request.instance_id(), request.lane_id(), memory + 1, std::move(mutations));
        } catch (...) {
            impl_->FailReceiver(*stream);
            throw;
        }
        if (applied != EC_OK) {
            impl_->FailReceiver(*stream);
            SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "replica apply failed");
            return;
        }
        progress = impl_->callbacks.get_progress(request.instance_id());
        if (!ValidProgress(progress, stream->lanes.size()) || progress.first[request.lane_id()] != last) {
            impl_->FailReceiver(*stream);
            SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP, "replica progress did not commit");
            return;
        }
    }
    impl_->ConfirmReceiver(*stream);
    auto *lane = response.mutable_progress();
    lane->set_lane_id(request.lane_id());
    lane->set_memory_sequence(progress.first[request.lane_id()]);
    lane->set_durable_sequence(progress.second[request.lane_id()]);
    if (impl_->callbacks.get_backup_status) {
        EncodeBackup(impl_->callbacks.get_backup_status(request.instance_id()), *response.mutable_backup());
    }
    SetStatus(*response.mutable_status(), wire::OK);
}

void MetadataReplicationController::GetProgress(const wire::GetProgressRequest &request,
                                                wire::GetProgressResponse &response) {
    if (impl_->stopped.load() || !impl_->receiver_enabled.load(std::memory_order_acquire)) {
        SetStatus(*response.mutable_status(), wire::NOT_READY);
        return;
    }
    std::shared_lock memory_lock(impl_->receiver_memory_mutex);
    if (!impl_->receiver_enabled.load(std::memory_order_acquire)) {
        SetStatus(*response.mutable_status(), wire::STALE_SESSION);
        return;
    }
    auto stream = impl_->FindReceiver(request.instance_id(), request.session_id());
    if (!stream) {
        SetStatus(*response.mutable_status(), wire::STALE_SESSION);
        return;
    }
    if (impl_->callbacks.validate_stream &&
        !impl_->callbacks.validate_stream(stream->origin, stream->confirmed.load())) {
        SetStatus(*response.mutable_status(), wire::NOT_READY, "replication authorization is no longer current");
        return;
    }
    if (request.handoff_probe() && impl_->callbacks.validate_handoff) {
        const auto generation = impl_->receiver_generation.load();
        memory_lock.unlock();
        const auto ready = impl_->callbacks.validate_handoff(stream->origin);
        memory_lock.lock();
        if (!impl_->receiver_enabled.load(std::memory_order_acquire) ||
            generation != impl_->receiver_generation.load()) {
            SetStatus(*response.mutable_status(), wire::STALE_SESSION);
            return;
        }
        response.set_handoff_ready(ready);
    }
    const auto progress = impl_->callbacks.get_progress(request.instance_id());
    if (stream->window_gap.load()) {
        SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP);
        return;
    }
    if (stream->failed.load() || !ValidProgress(progress, stream->lanes.size())) {
        impl_->FailReceiver(*stream);
        SetStatus(*response.mutable_status(), wire::NEEDS_BOOTSTRAP);
        return;
    }
    impl_->ConfirmReceiver(*stream);
    EncodeProgress(progress, response);
    if (impl_->callbacks.get_backup_status) {
        EncodeBackup(impl_->callbacks.get_backup_status(request.instance_id()), *response.mutable_backup());
    }
    SetStatus(*response.mutable_status(), wire::OK);
}

void MetadataReplicationController::PrepareRecovery(const wire::PrepareRecoveryRequest &request,
                                                    wire::PrepareRecoveryResponse &response) {
    const auto bootstrap = std::atomic_load(&impl_->bootstrap);
    if (!bootstrap || impl_->stopped.load()) {
        SetStatus(*response.mutable_status(), wire::NOT_READY);
        return;
    }
    bootstrap->Prepare(request, response);
}

void MetadataReplicationController::GetRecoveryManifest(const wire::RecoveryManifestRequest &request,
                                                        wire::RecoveryManifestResponse &response) {
    const auto bootstrap = std::atomic_load(&impl_->bootstrap);
    if (!bootstrap || impl_->stopped.load()) {
        SetStatus(*response.mutable_status(), wire::NOT_READY);
        return;
    }
    bootstrap->Manifest(request, response);
}

void MetadataReplicationController::ReadRecoveryFile(const wire::RecoveryFileRequest &request,
                                                     wire::RecoveryFileResponse &response) {
    const auto bootstrap = std::atomic_load(&impl_->bootstrap);
    if (!bootstrap || impl_->stopped.load()) {
        SetStatus(*response.mutable_status(), wire::NOT_READY);
        return;
    }
    bootstrap->ReadFile(request, response);
}

void MetadataReplicationController::PullRecovery(const wire::PullRecoveryRequest &request,
                                                 wire::PullRecoveryResponse &response) {
    const auto bootstrap = std::atomic_load(&impl_->bootstrap);
    if (!bootstrap || impl_->stopped.load()) {
        SetStatus(*response.mutable_status(), wire::NOT_READY);
        return;
    }
    bootstrap->Pull(request, response);
}

void MetadataReplicationController::FinishRecovery(const wire::FinishRecoveryRequest &request,
                                                   wire::FinishRecoveryResponse &response) {
    const auto bootstrap = std::atomic_load(&impl_->bootstrap);
    if (!bootstrap || impl_->stopped.load()) {
        SetStatus(*response.mutable_status(), wire::NOT_READY);
        return;
    }
    bootstrap->Finish(request, response);
}

} // namespace kv_cache_manager
