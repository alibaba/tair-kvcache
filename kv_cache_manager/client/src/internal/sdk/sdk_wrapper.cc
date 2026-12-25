#include "kv_cache_manager/client/src/internal/sdk/sdk_wrapper.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fcntl.h>
#include <limits>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>

#include "kv_cache_manager/client/src/internal/sdk/deadline_util.h"
#include "kv_cache_manager/client/src/internal/sdk/sdk_factory.h"
#include "kv_cache_manager/client/src/internal/sdk/sdk_interface.h"
#include "src/master/common/lock_free_thread_pool.h"
#include "src/master/common/logger.h"
#include "src/master/data_storage/storage_config.h"

namespace kv_cache_manager {

namespace {

// Allow the transport to drain after the I/O deadline. Past this point the
// caller must treat the buffer as still in use and retire this wrapper.
constexpr auto kCompletionGrace = std::chrono::seconds(10);

bool IsErdmaBufferFd(int fd) {
    constexpr std::string_view name = "anon_inode:[erdma_mem]";
    char target[name.size() + 1]; // An extra byte distinguishes longer names with the same prefix.
    const auto path = "/proc/self/fd/" + std::to_string(fd);
    const ssize_t length = readlink(path.c_str(), target, sizeof(target));
    return length >= 0 && std::string_view(target, static_cast<size_t>(length)) == name;
}

bool IsGroupDrained(ClientErrorCode ec) {
    return ec == ER_OK || ec == ER_TASK_CANCELLED || ec == ER_SDK_WRITE_DRAINED ||
           ec == ER_SDK_WRITE_TIMEOUT_DRAINED;
}

bool IsGroupBufferSafe(ClientErrorCode ec) {
    return IsGroupDrained(ec) || ec == ER_SDK_TIMEOUT_BUFFER_SAFE ||
           ec == ER_SDK_ERROR_BUFFER_SAFE;
}

} // namespace

struct SdkWrapper::ReadRecovery {
    struct HostReadCompletion {
        SdkInterface::SynchronousReadResult result;
        SdkInterface::ReadSafetyQuery query;
    };

    std::mutex mu;
    GroupFutures futures;
    // Only running groups that missed the return deadline need a late join.
    std::vector<std::pair<size_t, std::future<HostReadCompletion>>> pending_host;
    std::shared_ptr<std::vector<SdkInterface::ReadSafetyQuery>> queries;
    std::atomic<bool> unrecoverable{false};

    void CompleteGroup(size_t index, ClientErrorCode code) {
        auto &query = (*queries)[index];
        if (IsGroupBufferSafe(code)) {
            query = {};
        } else if (!query) {
            unrecoverable = true;
        }
    }

    void CompleteHostGroup(size_t index, HostReadCompletion completion) {
        (*queries)[index] = std::move(completion.query);
        CompleteGroup(index, completion.result.code);
    }
};

SdkWrapper::SdkWrapper() : sdk_factory_(SdkFactory::GetInstance()) {}

SdkWrapper::~SdkWrapper() {
    if (wait_task_thread_pool_) {
        wait_task_thread_pool_->stop();
        wait_task_thread_pool_.reset();
    }
    read_recovery_.clear();
    sdk_map_.clear();
    for (int fd : owned_shm_fds_) {
        if (fd >= 0) {
            close(fd);
        }
    }
    owned_shm_fds_.clear();
}

ClientErrorCode SdkWrapper::Init(const std::unique_ptr<ClientConfig> &client_config,
                                 const InitParams &init_params,
                                 const KvMetaMemoryRegistrations *registrations,
                                 bool wait_for_completion) {
    if (registrations && !registrations->gpu.empty() && !registrations->gpu_release_state) {
        return ER_INVALID_PARAMS;
    }
    const std::vector<SharedMemoryRegistration> hosts = registrations && registrations->host.fd >= 0
        ? std::vector<SharedMemoryRegistration>{registrations->host} : std::vector<SharedMemoryRegistration>{};
    return Init(client_config, init_params, hosts, registrations ? registrations->gpu : std::vector<GpuMemorySpan>{},
                wait_for_completion, registrations ? registrations->gpu_release_state : nullptr);
}

ClientErrorCode SdkWrapper::Init(const std::unique_ptr<ClientConfig> &client_config,
                                 const InitParams &init_params,
                                 const std::vector<SharedMemoryRegistration> &host_registrations,
                                 const std::vector<GpuMemorySpan> &gpu_registrations,
                                 bool wait_for_completion,
                                 const std::shared_ptr<GpuMemoryReleaseState> &release_state) {
    wait_for_completion_ = wait_for_completion;
    release_state_ = release_state;
    if (!client_config) {
        KVCM_LOG_WARN("client config is null");
        return ER_INVALID_CLIENT_CONFIG;
    }
    wrapper_config_ = client_config->sdk_wrapper_config();
    if (!wrapper_config_) {
        KVCM_LOG_WARN("sdk wrapper config is null");
        return ER_INVALID_SDKWRAPPER_CONFIG;
    }
    const std::string &storage_configs = init_params.storage_configs;
    if (!Jsonizable::FromJsonString(storage_configs, storage_configs_)) {
        KVCM_LOG_WARN("parse storage config failed, storage config: %s", storage_configs.c_str());
        return ER_INVALID_STORAGE_CONFIG;
    }
    if (storage_configs_.empty()) {
        KVCM_LOG_WARN("storage config is empty");
        return ER_INVALID_STORAGE_CONFIG;
    }

    std::vector<SharedMemoryRegistration> prepared_host_registrations;
    prepared_host_registrations.reserve(host_registrations.size());
    for (const auto &host : host_registrations) {
        SharedMemoryRegistration prepared_registration;
        auto ec = PrepareSharedMemoryRegistration(host, prepared_registration);
        if (ec != ER_OK) {
            return ec;
        }
        if (prepared_registration.fd >= 0) {
            prepared_host_registrations.push_back(prepared_registration);
        }
    }

    wait_task_thread_pool_ = std::make_unique<LockFreeThreadPool>(
        wrapper_config_->thread_num(), wrapper_config_->queue_size(), "SdkWaitTaskPool");
    if (!wait_task_thread_pool_->start()) {
        KVCM_LOG_WARN("start wait task thread pool failed, thread num: %zu, queue size: %zu",
                      wrapper_config_->thread_num(),
                      wrapper_config_->queue_size());
        return ER_THREADPOOL_ERROR;
    }

    auto regist_span = init_params.regist_span;
    const auto &location_spec_infos = client_config->location_spec_infos();
    if (location_spec_infos.empty()) {
        KVCM_LOG_WARN("location_spec_infos is empty");
        return ER_INVALID_CLIENT_CONFIG;
    }

    // 验证 self_location_spec_name 存在于 location_spec_infos 中
    if (location_spec_infos.find(init_params.self_location_spec_name) == location_spec_infos.end()) {
        KVCM_LOG_WARN("location_spec_infos does not contain self_location_spec_name [%s]",
                      init_params.self_location_spec_name.c_str());
        return ER_INVALID_CLIENT_CONFIG;
    }

    for (const auto &storage_config : storage_configs_) {
        DataStorageType type = storage_config->type();
        const auto &sdk_backend_config = wrapper_config_->GetSdkBackendConfig(type);
        if (!sdk_backend_config) {
            KVCM_LOG_WARN("sdk backend config is null, storage config: %s", storage_config->ToString().c_str());
            return ER_INVALID_SDKBACKEND_CONFIG;
        }
        auto ec = UpdateMooncakeSdkConfig(sdk_backend_config, regist_span, init_params.self_location_spec_name);
        if (ec != ER_OK) {
            KVCM_LOG_WARN("fill span failed, storage config: %s", storage_config->ToString().c_str());
            return ec;
        }
        ec = UpdateTairMempoolSdkConfig(sdk_backend_config, prepared_host_registrations, gpu_registrations, release_state);
        if (ec != ER_OK) {
            KVCM_LOG_WARN("fill tair mempool span failed, storage config: %s", storage_config->ToString().c_str());
            return ec;
        }

        // 将完整的 spec → byte_size_per_block 映射传给 SDK
        sdk_backend_config->set_spec_byte_sizes_per_block(location_spec_infos);
        const auto &timeouts = wrapper_config_->timeout_config();
        sdk_backend_config->set_completion_wait_timeout_ms(
            wait_for_completion_ ? std::max(timeouts.get_timeout_ms(), timeouts.put_timeout_ms()) : 0);
        // 保留后端的静态阶段上限；调用方传入期限时，再透传绝对 deadline。
        sdk_backend_config->set_timeout_config(wrapper_config_->timeout_config());

        auto sdk = sdk_factory_->CreateSdk(type, sdk_backend_config, storage_config);
        if (!sdk) {
            KVCM_LOG_WARN("create sdk failed, storage config: %s", storage_config->ToString().c_str());
            return ER_CREATESDK_ERROR;
        }
        sdk_map_.insert({storage_config->global_unique_name(), sdk});
    }
    return ER_OK;
}

ClientErrorCode SdkWrapper::GroupBySdk(const std::vector<DataStorageUri> &remote_uris,
                                       const BlockBuffers &local_buffers,
                                       std::vector<SdkGroup> &groups) {
    std::unordered_map<std::string, size_t> hostname_to_group;
    for (size_t i = 0; i < remote_uris.size(); ++i) {
        std::string hostname = remote_uris[i].GetHostName();
        if (hostname.empty()) {
            KVCM_LOG_WARN("GroupBySdk: remote_uri %s has empty hostname", remote_uris[i].ToUriString().c_str());
            return ER_GETSDK_ERROR;
        }
        auto it = hostname_to_group.find(hostname);
        if (it == hostname_to_group.end()) {
            auto sdk = GetSdk(remote_uris[i]);
            if (!sdk) {
                KVCM_LOG_WARN("GroupBySdk: no sdk found for hostname: %s", hostname.c_str());
                return ER_GETSDK_ERROR;
            }
            hostname_to_group[hostname] = groups.size();
            groups.push_back({sdk, {}, {}, {}});
        }
        auto &group = groups[hostname_to_group[hostname]];
        group.indices.push_back(i);
        group.uris.push_back(remote_uris[i]);
        group.buffers.push_back(local_buffers[i]);
    }
    return ER_OK;
}

int64_t SdkWrapper::GetDeadline(int64_t parent_deadline_ms) const {
    return wrapper_config_ ? ClampDeadline(wrapper_config_->timeout_config().get_timeout_ms(), parent_deadline_ms)
                           : parent_deadline_ms;
}

bool SdkWrapper::SupportsTransferRanges() const {
    return !sdk_map_.empty() && std::all_of(sdk_map_.begin(), sdk_map_.end(), [](const auto &entry) {
        return entry.second->Type() == SdkType::TAIR_MEMPOOL && entry.second->SupportsTransferRanges();
    });
}

ClientErrorCode SdkWrapper::TransferRanges(TransferDirection direction,
                                           const std::vector<DataStorageUri> &uris,
                                           const BlockBuffers &buffers,
                                           const std::vector<uint64_t> &offsets,
                                           int64_t deadline_ms, WriteDrainProbe *late_drain) {
    if (late_drain) *late_drain = {};
    const bool write = direction == TransferDirection::Write;
    if (offsets.size() != uris.size() || Valid(uris, buffers) != ER_OK) {
        return ER_INVALID_PARAMS;
    }
    for (const auto &uri : uris) {
        if (uri.GetProtocol() != kTairMempoolUriScheme) {
            return ER_SERVICE_UNSUPPORTED;
        }
    }
    std::vector<SdkGroup> groups;
    if (GroupBySdk(uris, buffers, groups) != ER_OK) {
        return write ? ER_SDK_WRITE_DRAINED : ER_SDK_ERROR_BUFFER_SAFE;
    }
    for (const auto &group : groups) {
        if (group.sdk->Type() != SdkType::TAIR_MEMPOOL) {
            return ER_SERVICE_UNSUPPORTED;
        }
    }
    const auto &timeouts = wrapper_config_->timeout_config();
    const int budget = write ? timeouts.put_timeout_ms() : timeouts.get_timeout_ms();
    const auto deadline = ClampDeadline(budget, deadline_ms);
    std::vector<std::function<ClientErrorCode()>> tasks;
    tasks.reserve(groups.size());
    // Each running task owns its slot. Only inspect the slots if all futures
    // finished and the caller can safely release its input buffers.
    struct Proof {
        bool unknown = false;
        WriteDrainProbe probe;
    };
    auto proofs = write && late_drain ? std::make_shared<std::vector<Proof>>(groups.size()) : nullptr;
    for (auto &group : groups) {
        std::vector<uint64_t> starts;
        starts.reserve(group.indices.size());
        for (const auto index : group.indices) {
            starts.push_back(offsets[index]);
        }
        // Tasks can outlive the caller on timeout. Own all descriptors.
        tasks.emplace_back([group = std::move(group), starts = std::move(starts), direction, deadline,
                            proofs, index = tasks.size()] {
            auto *proof = proofs ? &(*proofs)[index] : nullptr;
            const auto ec = group.sdk->TransferRanges(direction, group.uris, group.buffers, starts, deadline,
                                                       proof ? &proof->probe : nullptr);
            if (proof && !IsGroupDrained(ec) && !proof->probe) proof->unknown = true;
            return ec;
        });
    }
    const auto ec = RunWithTimeoutParallel(write ? OpType::PUT : OpType::GET, std::move(tasks), budget, deadline, nullptr, true);
    if (proofs && (ec == ER_SDK_TIMEOUT_BUFFER_SAFE || ec == ER_SDK_ERROR_BUFFER_SAFE) &&
        std::none_of(proofs->begin(), proofs->end(), [](const Proof &p) { return p.unknown; }) &&
        std::any_of(proofs->begin(), proofs->end(), [](const Proof &p) { return bool(p.probe); })) {
        *late_drain = [proofs] {
            return std::all_of(proofs->begin(), proofs->end(), [](const Proof &p) {
                return !p.probe || p.probe();
            });
        };
    }
    return ec;
}

ClientErrorCode SdkWrapper::Get(const std::vector<DataStorageUri> &remote_uris,
                                const BlockBuffers &local_buffers,
                                int64_t parent_deadline_ms,
                                const TransferTraceInfo *trace_info,
                                int64_t host_entry_deadline_ms) {
    if (!wrapper_config_) return ER_SDK_ERROR_BUFFER_SAFE;
    if (!wait_for_completion_ && host_entry_deadline_ms <= 0) {
        host_entry_deadline_ms = GetDeadline(parent_deadline_ms);
    }
    const auto read_recovery_cancelled = trace_info ? trace_info->read_recovery_cancelled : nullptr;
    if (read_recovery_cancelled && read_recovery_cancelled->load()) {
        return ER_SDK_TIMEOUT_BUFFER_SAFE;
    }
    auto ec = Valid(remote_uris, local_buffers);
    if (ec != ER_OK) {
        return ER_SDK_ERROR_BUFFER_SAFE;
    }
    std::vector<SdkGroup> groups;
    ec = GroupBySdk(remote_uris, local_buffers, groups);
    if (ec != ER_OK) {
        return ER_SDK_ERROR_BUFFER_SAFE;
    }
    std::shared_ptr<ReadRecovery> recovery;
    if (trace_info && !trace_info->read_execution_id.empty()) {
        recovery = std::make_shared<ReadRecovery>();
        recovery->queries = std::make_shared<std::vector<SdkInterface::ReadSafetyQuery>>(groups.size());
    }

    // KVMeta relies on RunWithTimeoutParallel to bound completion waits and retire stalled SDKs.
    if (!wait_for_completion_ && std::all_of(groups.begin(), groups.end(), [](const SdkGroup &group) {
            return group.sdk->UsesSynchronousHostRead(group.buffers);
        })) {
        int grace_ms = 0;
        for (const auto &group : groups) grace_ms = std::max(grace_ms, group.sdk->ReadDrainGraceMs());
        const int64_t io_deadline_ms = host_entry_deadline_ms - grace_ms;
        if (io_deadline_ms <= SteadyClockMs()) return ER_SDK_TIMEOUT_BUFFER_SAFE;
        ec = RunSynchronousHostIO(std::move(groups), io_deadline_ms, host_entry_deadline_ms,
                                   read_recovery_cancelled, recovery.get());
    } else {
        // Preserve the ordinary SDK's stage budget after grouping. Only KVMeta
        // and callers with an explicit deadline pass a deadline to these backends.
        const int64_t deadline_ms = wait_for_completion_ || parent_deadline_ms > 0 ? GetDeadline(parent_deadline_ms) : 0;
        std::vector<std::function<ClientErrorCode()>> tasks;
        tasks.reserve(groups.size());
        for (const auto &group : groups) {
            // Capture group by value to prevent use-after-free on timeout
            tasks.push_back([group, deadline_ms, read_recovery_cancelled, queries = recovery ? recovery->queries : nullptr,
                             index = tasks.size()]() {
                if (read_recovery_cancelled && read_recovery_cancelled->load()) {
                    return ER_TASK_CANCELLED;
                }
                if (queries) {
                    return group.sdk->GetWithReadSafety(group.uris, group.buffers, deadline_ms, (*queries)[index]);
                }
                return deadline_ms > 0 ? group.sdk->GetWithDeadline(group.uris, group.buffers, deadline_ms)
                                       : group.sdk->Get(group.uris, group.buffers);
            });
        }
        int timeout_ms = wrapper_config_->timeout_config().get_timeout_ms();
        ec = RunWithTimeoutParallel(OpType::GET, std::move(tasks), timeout_ms, deadline_ms,
                                    recovery ? &recovery->futures : nullptr);
    }
    if (recovery && !IsGroupBufferSafe(ec)) {
        const auto &read_execution_id = trace_info->read_execution_id;
        try {
            std::lock_guard<std::mutex> lock(read_recovery_mu_);
            // Check under the same lock that removes the entry. Discard either
            // erases this publication or makes it skip insertion.
            if (read_recovery_cancelled && read_recovery_cancelled->load()) {
                return ec;
            }
            const auto entry = read_recovery_.find(read_execution_id);
            if (entry != read_recovery_.end()) {
                entry->second->unrecoverable.store(true);
                KVCM_LOG_WARN("duplicate read safety trace %s", read_execution_id.c_str());
            } else if (!recovery->unrecoverable) {
                read_recovery_.emplace(read_execution_id, std::move(recovery));
            }
        } catch (...) {
            KVCM_LOG_WARN("failed to retain read safety evidence for trace %s", read_execution_id.c_str());
        }
    }
    return ec;
}

ClientErrorCode SdkWrapper::RunSynchronousHostIO(std::vector<SdkGroup> groups, int64_t io_deadline_ms,
                                                 int64_t return_deadline_ms,
                                                 const std::shared_ptr<const std::atomic<bool>> &cancelled,
                                                 ReadRecovery *recovery,
                                                 HostWriteBatch *write_results) const {
    const bool expired = DeadlineExpired(io_deadline_ms);
    if (expired || wait_task_thread_pool_->isFull()) {
        if (write_results) write_results->destination_drained = true; // No group submitted.
        return expired ? ER_SDK_TIMEOUT_BUFFER_SAFE : ER_SDK_ERROR_BUFFER_SAFE;
    }

    const auto write_stop = write_results ? std::make_shared<std::atomic<bool>>(false) : nullptr;
    const auto unsafe_error = write_results ? ER_SDKWRITE_ERROR : ER_SDKREAD_ERROR;
    using Result = SdkInterface::SynchronousReadResult;
    using HostReadCompletion = ReadRecovery::HostReadCompletion;
    auto stopped = [cancelled, io_deadline_ms] {
        return (cancelled && cancelled->load()) || DeadlineExpired(io_deadline_ms);
    };
    Result first{ER_OK};
    bool all_buffer_safe = true;
    auto collect = [&](Result result) {
        if (result.code == ER_OK) return;
        all_buffer_safe = all_buffer_safe && IsGroupBufferSafe(result.code);
        if (result.decision_ms >= io_deadline_ms) {
            result = {ER_SDK_TIMEOUT, io_deadline_ms};
        } else if (result.code == ER_SDK_TIMEOUT_BUFFER_SAFE) {
            result.code = ER_SDK_TIMEOUT;
        }
        if (first.code == ER_OK || result.decision_ms < first.decision_ms) first = result;
    };

    enum class State { Queued, Running, Cancelled };
    struct Task {
        std::atomic<State> state{State::Queued};
        SdkGroup group;
        // Results are private to the worker until the entire batch succeeds.
        std::vector<DataStorageUri> actual;
        bool destination_drained = false;
        std::future<HostReadCompletion> future;
    };
    struct Batch {
        explicit Batch(size_t count) : tasks(count) {}
        std::vector<Task> tasks;
        std::atomic<bool> failed{false};
    };
    auto fail = [write_stop](Batch &batch) {
        batch.failed.store(true);
        if (write_stop) write_stop->store(true);
    };
    // A cancelled closure may remain in the pool after the caller returns. Keep only
    // a weak reference there so neither the buffers nor queries stay pinned.
    std::shared_ptr<Batch> batch;
    size_t submitted = 0;
    try {
        batch = std::make_shared<Batch>(groups.size());
        std::weak_ptr<Batch> weak_batch = batch;
        for (size_t i = 0; i < groups.size(); ++i) {
            if (batch->failed.load()) break;
            if (stopped()) {
                collect({ER_SDK_TIMEOUT_BUFFER_SAFE, SteadyClockMs()});
                break;
            }
            batch->tasks[i].group = std::move(groups[i]);
            auto run = [weak_batch, i, stopped, io_deadline_ms, write_stop, unsafe_error, fail,
                        track = recovery != nullptr]() -> HostReadCompletion {
                auto batch = weak_batch.lock();
                if (!batch) return {{ER_TASK_CANCELLED}, {}};
                auto &task = batch->tasks[i];
                auto expected = State::Queued;
                if (!task.state.compare_exchange_strong(expected, State::Running)) return {{ER_TASK_CANCELLED}, {}};
                // A peer can fail while the caller is still waiting for an earlier group.
                if (batch->failed.load()) return {{ER_TASK_CANCELLED}, {}};
                if (stopped()) {
                    task.destination_drained = true; // Never entered the SDK.
                    return {{ER_SDK_TIMEOUT_BUFFER_SAFE, SteadyClockMs()}, {}};
                }
                const auto &group = task.group;
                try {
                    Result result{ER_OK};
                    SdkInterface::ReadSafetyQuery query;
                    if (write_stop) {
                        const auto write = group.sdk->PutSynchronousHost(
                            group.uris, group.buffers, task.actual, io_deadline_ms, write_stop);
                        task.destination_drained = write.destination_drained;
                        result = {write.code, write.decision_ms};
                        // An unconfirmed write must never publish a URI. A late
                        // confirmed write still cannot restore business success.
                        if (result.code == ER_OK && !write.destination_drained) {
                            result.code = ER_SDKWRITE_ERROR;
                        } else if (result.code == ER_OK && DeadlineExpired(io_deadline_ms)) {
                            result = {ER_SDK_TIMEOUT_BUFFER_SAFE, io_deadline_ms};
                        }
                    } else if (track) {
                        result.code = group.sdk->GetWithReadSafety(
                            group.uris, group.buffers, io_deadline_ms, query, &result.decision_ms);
                    } else {
                        result = group.sdk->GetSynchronousHost(group.uris, group.buffers, io_deadline_ms);
                    }
                    if (result.code != ER_OK) {
                        if (result.decision_ms == 0) result.decision_ms = SteadyClockMs();
                        fail(*batch);
                    }
                    return {result, std::move(query)};
                } catch (...) {
                    fail(*batch);
                    return {{unsafe_error, SteadyClockMs()}, {}};
                }
            };
            auto future = wait_task_thread_pool_->TryAsync(std::move(run));
            if (!future) {
                fail(*batch);
                collect({ER_SDK_ERROR_BUFFER_SAFE, SteadyClockMs()});
                break;
            }
            batch->tasks[i].future = std::move(*future);
            ++submitted;
        }
    } catch (...) {
        if (batch) fail(*batch);
        collect({ER_SDK_ERROR_BUFFER_SAFE, SteadyClockMs()});
    }
    // Cancel all unclaimed groups before draining a single running peer.
    // A submission failure already contributed its own decision above.
    const auto io_deadline = std::chrono::steady_clock::time_point(std::chrono::milliseconds(io_deadline_ms));
    const bool submitted_all = submitted == groups.size();
    bool cancel_queued = !submitted_all;
    for (size_t i = 0; i < submitted; ++i) {
        auto &task = batch->tasks[i];
        if (!cancel_queued && !batch->failed.load() &&
            task.future.wait_until(io_deadline) == std::future_status::ready) continue;
        cancel_queued = true;
        if (write_stop) write_stop->store(true);
        auto expected = State::Queued;
        if (task.state.compare_exchange_strong(expected, State::Cancelled) && submitted_all && !batch->failed.load()) {
            collect({ER_SDK_TIMEOUT_BUFFER_SAFE, io_deadline_ms});
        }
    }
    // All groups share the remaining drain budget. Running workers keep the
    // batch alive and publish both the result and query through their future.
    const auto return_deadline = std::chrono::steady_clock::time_point(std::chrono::milliseconds(return_deadline_ms));
    bool pending = false;
    bool all_destinations_drained = true;
    for (size_t i = 0; i < submitted; ++i) {
        auto &task = batch->tasks[i];
        if (task.state.load() == State::Cancelled) continue;
        try {
            if (task.future.wait_until(return_deadline) != std::future_status::ready) {
                pending = true;
                if (recovery) recovery->pending_host.emplace_back(i, std::move(task.future));
                continue;
            }
            auto completion = task.future.get();
            // Only SDK decisions participate in error ordering. A skipped peer has no decision.
            if (completion.result.code == ER_TASK_CANCELLED && completion.result.decision_ms == 0) continue;
            // future.get() publishes this task's evidence. Never inspect pending workers.
            if (write_results) all_destinations_drained &= task.destination_drained;
            collect(completion.result);
            if (recovery) recovery->CompleteHostGroup(i, std::move(completion));
        } catch (...) {
            all_destinations_drained = false;
            if (recovery) recovery->unrecoverable = true;
            collect({unsafe_error, SteadyClockMs()});
        }
    }
    if (write_results) {
        write_results->pending = pending;
        write_results->destination_drained = !pending && all_destinations_drained;
    }
    if (pending) return ER_SDK_TIMEOUT;
    if (first.code == ER_OK && write_results) {
        if (!write_results->destination_drained) return ER_SDKWRITE_ERROR;
        for (const auto &task : batch->tasks) {
            if (task.actual.size() != task.group.indices.size()) return ER_SDK_ERROR_BUFFER_SAFE;
        }
        for (auto &task : batch->tasks) {
            for (size_t j = 0; j < task.actual.size(); ++j) {
                write_results->actual[task.group.indices[j]] = std::move(task.actual[j]);
            }
        }
    }
    if (first.code == ER_OK) return ER_OK;
    if (first.code == ER_SDK_TIMEOUT) return all_buffer_safe ? ER_SDK_TIMEOUT_BUFFER_SAFE : ER_SDK_TIMEOUT;
    return all_buffer_safe ? ER_SDK_ERROR_BUFFER_SAFE : unsafe_error;
}

bool SdkWrapper::QueryReadBufferSafety(const std::string &read_execution_id, int64_t deadline_ms) {
    std::shared_ptr<ReadRecovery> recovery;
    {
        std::lock_guard<std::mutex> lock(read_recovery_mu_);
        const auto it = read_recovery_.find(read_execution_id);
        if (it == read_recovery_.end()) {
            return false;
        }
        recovery = it->second;
    }
    std::unique_lock<std::mutex> lock(recovery->mu, std::try_to_lock);
    if (!lock.owns_lock() || deadline_ms <= 0) {
        return false;
    }

    auto &queries = *recovery->queries;
    // A late completion can establish buffer safety, never change the GET result.
    while (!recovery->unrecoverable && !recovery->pending_host.empty()) {
        auto &[index, future] = recovery->pending_host.back();
        if (future.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) return false;
        try {
            recovery->CompleteHostGroup(index, future.get());
        } catch (...) {
            recovery->unrecoverable = true;
        }
        recovery->pending_host.pop_back();
    }
    if (!recovery->unrecoverable && !recovery->futures.empty()) {
        for (const auto &future : recovery->futures) {
            if (!future.valid()) {
                recovery->unrecoverable = true;
                break;
            }
            if (future.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
                return false;
            }
        }
        for (size_t index = 0; !recovery->unrecoverable && index < recovery->futures.size(); ++index) {
            try {
                recovery->CompleteGroup(index, recovery->futures[index].get());
            } catch (...) {
                recovery->unrecoverable = true;
            }
        }
        recovery->futures.clear();
    }
    if (!recovery->unrecoverable) {
        for (auto &query : queries) {
            if (query && !query(deadline_ms)) {
                return false;
            }
            query = {};
        }
    }
    std::lock_guard<std::mutex> map_lock(read_recovery_mu_);
    const auto it = read_recovery_.find(read_execution_id);
    if (it == read_recovery_.end() || it->second != recovery) {
        return false;
    }
    const bool safe = !recovery->unrecoverable.load();
    read_recovery_.erase(it);
    return safe;
}

void SdkWrapper::DiscardReadRecovery(const std::string &read_execution_id) {
    // Release the old context outside the map lock.
    decltype(read_recovery_)::node_type discarded;
    {
        std::lock_guard<std::mutex> lock(read_recovery_mu_);
        discarded = read_recovery_.extract(read_execution_id);
    }
}

int64_t SdkWrapper::PutDeadline(int64_t parent_deadline_ms) const {
    return wrapper_config_ ? ClampDeadline(wrapper_config_->timeout_config().put_timeout_ms(), parent_deadline_ms)
                           : parent_deadline_ms;
}

ClientErrorCode SdkWrapper::Put(const std::vector<DataStorageUri> &remote_uris,
                                const BlockBuffers &local_buffers,
                                std::shared_ptr<std::vector<DataStorageUri>> actual_remote_uris,
                                int64_t parent_deadline_ms,
                                int64_t host_entry_deadline_ms) {
    if (!wrapper_config_ || !actual_remote_uris) return ER_SDK_ERROR_BUFFER_SAFE;
    if (!wait_for_completion_ && host_entry_deadline_ms <= 0) {
        host_entry_deadline_ms = PutDeadline(parent_deadline_ms);
    }
    auto ec = Valid(remote_uris, local_buffers);
    if (ec != ER_OK) {
        KVCM_LOG_WARN("put failed, remote_uris or local_buffers invalid.");
        return ER_SDK_ERROR_BUFFER_SAFE;
    }
    std::vector<SdkGroup> groups;
    ec = GroupBySdk(remote_uris, local_buffers, groups);
    if (ec != ER_OK) {
        return ER_SDK_ERROR_BUFFER_SAFE;
    }
    if (!wait_for_completion_) {
        int grace_ms = 0;
        size_t host_groups = 0;
        for (const auto &group : groups) {
            if (group.sdk->UsesSynchronousHostWrite(group.buffers)) {
                ++host_groups;
                grace_ms = std::max(grace_ms, group.sdk->ReadDrainGraceMs());
            }
        }
        // Never silently downgrade a protected write in a mixed batch.
        if (host_groups != 0) {
            if (host_groups != groups.size()) return ER_SDK_ERROR_BUFFER_SAFE;
            const auto io_deadline_ms = host_entry_deadline_ms - grace_ms;
            if (io_deadline_ms <= SteadyClockMs()) return ER_SDK_TIMEOUT_BUFFER_SAFE;
            HostWriteBatch results;
            results.actual.resize(remote_uris.size());
            ec = RunSynchronousHostIO(std::move(groups), io_deadline_ms, host_entry_deadline_ms,
                                     nullptr, nullptr, &results);
            if (ec != ER_OK) {
                KVCM_LOG_WARN("Synchronous PUT returned code=%d groups=%zu pending=%d "
                              "source_safe=%d destination_drained=%d",
                              static_cast<int>(ec), host_groups, results.pending, IsGroupBufferSafe(ec),
                              results.destination_drained);
                return ec;
            }
            *actual_remote_uris = std::move(results.actual);
            return ER_OK;
        }
    }
    const int64_t deadline_ms = wait_for_completion_ || parent_deadline_ms > 0 ? PutDeadline(parent_deadline_ms) : 0;
    actual_remote_uris->resize(remote_uris.size());

    // Build task vector and result containers for parallel dispatch
    std::vector<std::function<ClientErrorCode()>> tasks;
    std::vector<std::shared_ptr<std::vector<DataStorageUri>>> group_results;
    tasks.reserve(groups.size());
    group_results.reserve(groups.size());

    for (const auto &group : groups) {
        auto group_actual_uris = std::make_shared<std::vector<DataStorageUri>>();
        group_results.push_back(group_actual_uris);
        // Capture group by value to prevent use-after-free on timeout
        tasks.push_back([group, group_actual_uris, deadline_ms]() {
            return deadline_ms > 0 ? group.sdk->PutWithDeadline(group.uris, group.buffers, group_actual_uris, deadline_ms)
                                  : group.sdk->Put(group.uris, group.buffers, group_actual_uris);
        });
    }

    int timeout_ms = wrapper_config_->timeout_config().put_timeout_ms();
    ec = RunWithTimeoutParallel(OpType::PUT, std::move(tasks), timeout_ms, deadline_ms);
    if (ec != ER_OK) {
        KVCM_LOG_WARN("put failed, sdk error: %d", static_cast<int>(ec));
        return ec;
    }

    // Result aggregation and validation
    for (size_t i = 0; i < groups.size(); ++i) {
        const auto &group = groups[i];
        const auto &group_actual_uris = group_results[i];

        if (group_actual_uris->size() != group.indices.size()) {
            KVCM_LOG_WARN("sdk returned mismatched actual_uris size: %zu vs %zu",
                          group_actual_uris->size(),
                          group.indices.size());
            return ER_SDK_ERROR_BUFFER_SAFE;
        }
        for (size_t j = 0; j < group.indices.size(); ++j) {
            (*actual_remote_uris)[group.indices[j]] = (*group_actual_uris)[j];
        }
    }
    return ER_OK;
}

ClientErrorCode SdkWrapper::Valid(const std::vector<DataStorageUri> &remote_uris, const BlockBuffers &local_buffers) {
    if (remote_uris.empty() || local_buffers.empty() || remote_uris.size() != local_buffers.size()) {
        KVCM_LOG_WARN(
            "Check failed, remote_uris or local_buffers invalid, remote_uris size: %zu, local_buffers size: %zu",
            remote_uris.size(),
            local_buffers.size());
        return ER_INVALID_PARAMS;
    }

    const auto it = std::find_if(remote_uris.begin(), remote_uris.end(), [](const auto &uri) { return !uri.Valid(); });
    if (it != remote_uris.end()) {
        KVCM_LOG_WARN("Check failed, remote_uri %s invalid", it->ToUriString().c_str());
        return ER_INVALID_PARAMS;
    }
    return ER_OK;
}

std::shared_ptr<SdkInterface> SdkWrapper::GetSdk(const DataStorageUri &remote_uri) {
    std::string host_name = remote_uri.GetHostName();
    if (host_name.empty()) {
        KVCM_LOG_WARN("get sdk for remote_uri %s failed, remote_uri's host name is empty",
                      remote_uri.ToUriString().c_str());
        return nullptr;
    }
    auto it = sdk_map_.find(host_name);
    if (it != sdk_map_.end()) {
        return it->second;
    }
    return nullptr;
}

std::string SdkWrapper::getOpTypeString(OpType op_type) const {
    switch (op_type) {
    case OpType::GET: {
        return "get";
    }
    case OpType::PUT: {
        return "put";
    }
    }
    return "unknown";
}

ClientErrorCode SdkWrapper::RunWithTimeoutParallel(OpType op_type,
                                                   std::vector<std::function<ClientErrorCode()>> &&tasks,
                                                   int timeout_ms,
                                                   int64_t deadline_ms,
                                                   GroupFutures *pending,
                                                   bool drain_ranges) const {
    const bool drain_on_timeout = wait_for_completion_ || drain_ranges;
    if (tasks.empty()) {
        return ER_OK;
    }

    const bool range_write = drain_ranges && op_type == OpType::PUT;
    const auto rejected = range_write ? ER_SDK_WRITE_DRAINED : ER_SDK_ERROR_BUFFER_SAFE;
    // Check capacity before submitting any tasks
    if (CompletionUnconfirmed()) {
        return rejected;
    }
    if (wait_task_thread_pool_->isFull()) {
        KVCM_LOG_WARN("run %s parallel failed, wait task thread pool is full", getOpTypeString(op_type).c_str());
        return rejected;
    }

    // Submit all tasks with shared stop flag
    auto deadline = deadline_ms > 0
                        ? std::chrono::steady_clock::time_point(std::chrono::milliseconds(deadline_ms))
                        : std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    // stop：错误/超时路径置位后，排队中尚未被拾起的任务直接短路，不再发起新的 I/O。
    // 时间准入（now >= deadline）只覆盖"已到 deadline"的情形；普通错误往往发生在
    // deadline 之前，若不显式拦截，排在后面的 group 会在 caller 拿到错误返回后
    // 依旧发起 I/O、写 caller buffer（多后端混布时放大暴露面）。
    auto stop = std::make_shared<std::atomic<bool>>(false);
    GroupFutures local_futures;
    auto &futures = pending ? *pending : local_futures;
    futures.reserve(tasks.size());

    const auto completion_deadline = drain_on_timeout ? deadline + kCompletionGrace : deadline;
    auto wait_ready = [&](std::shared_future<ClientErrorCode> &future) {
        if (future.wait_until(completion_deadline) == std::future_status::ready) {
            return true;
        }
        stop->store(true);
        if (drain_on_timeout && !completion_unconfirmed_.exchange(true, std::memory_order_acq_rel)) {
            if (release_state_) {
                release_state_->MarkUnsafe();
            }
            KVCM_LOG_ERROR("KVMeta transport did not complete after deadline; retain buffers and retire SDK");
        }
        return false;
    };

    // SAFE survives only when each submitted group confirms its buffer is safe.
    bool all_buffer_safe = true;
    bool all_drained = range_write;
    auto record = [&](ClientErrorCode ec) {
        all_buffer_safe = all_buffer_safe && IsGroupBufferSafe(ec);
        all_drained = all_drained && IsGroupDrained(ec);
        return ec == ER_SDK_TIMEOUT || ec == ER_SDK_TIMEOUT_BUFFER_SAFE || ec == ER_SDK_WRITE_TIMEOUT_DRAINED;
    };
    auto drain = [&](size_t from) {
        stop->store(true);
        bool timed_out = false;
        for (size_t j = from; j < futures.size(); ++j) {
            if (!wait_ready(futures[j])) {
                all_drained = all_buffer_safe = false;
                timed_out = true;
                continue;
            }
            timed_out |= record(futures[j].get());
        }
        return timed_out;
    };

    try {
        for (auto &task : tasks) {
            auto wrapped = [stop, deadline, range_write, task = std::move(task)]() -> ClientErrorCode {
                if (stop->load()) {
                    // No backend I/O was started. drain treats this as a known
                    // terminal state and preserves the original peer error.
                    return ER_TASK_CANCELLED;
                }
                if (std::chrono::steady_clock::now() >= deadline) {
                    auto overdue_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::steady_clock::now() - deadline)
                                          .count();
                    KVCM_LOG_WARN("deadline passed (overdue_ms=%lld), skip I/O", static_cast<long long>(overdue_ms));
                    return range_write ? ER_SDK_WRITE_TIMEOUT_DRAINED : ER_SDK_TIMEOUT_BUFFER_SAFE;
                }
                return task();
            };
            if (!drain_on_timeout) {
                futures.emplace_back(wait_task_thread_pool_->async(std::move(wrapped)));
                continue;
            }
            auto future = wait_task_thread_pool_->TryAsync(std::move(wrapped));
            if (!future) {
                const bool timed_out = drain(0);
                if (all_drained) return timed_out ? ER_SDK_WRITE_TIMEOUT_DRAINED : ER_SDK_WRITE_DRAINED;
                if (timed_out) {
                    return all_buffer_safe ? ER_SDK_TIMEOUT_BUFFER_SAFE : ER_SDK_TIMEOUT;
                }
                return all_buffer_safe ? ER_SDK_ERROR_BUFFER_SAFE
                                       : (op_type == OpType::GET ? ER_SDKREAD_ERROR : ER_SDKWRITE_ERROR);
            }
            futures.emplace_back(std::move(*future));
        }

        for (size_t i = 0; i < futures.size(); ++i) {
            if (!wait_ready(futures[i])) {
                auto overdue_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - deadline)
                        .count();
                KVCM_LOG_WARN("run %s parallel but timeout: %d ms (group %zu/%zu), overdue_ms: %lld, "
                              "return immediately (in-flight I/O is not cancelled and may still write caller buffer)",
                              getOpTypeString(op_type).c_str(),
                              timeout_ms,
                              i + 1,
                              futures.size(),
                              static_cast<long long>(overdue_ms));
                (void)drain(i + 1);
                return ER_SDK_TIMEOUT;
            }

            auto ec = futures[i].get();
            if (ec != ER_OK) {
                KVCM_LOG_WARN("run %s parallel failed, error: %d, drain in-flight peers until deadline",
                              getOpTypeString(op_type).c_str(),
                              static_cast<int>(ec));
                const bool timed_out = record(ec);
                const bool peer_timed_out = drain(i + 1);
                if (all_drained) {
                    return timed_out || peer_timed_out ? ER_SDK_WRITE_TIMEOUT_DRAINED : ER_SDK_WRITE_DRAINED;
                }
                if (timed_out || peer_timed_out) {
                    return all_buffer_safe ? ER_SDK_TIMEOUT_BUFFER_SAFE : ER_SDK_TIMEOUT;
                }
                if (all_buffer_safe) {
                    return ER_SDK_ERROR_BUFFER_SAFE;
                }
                // A SAFE first error cannot conceal an unknown peer failure.
                return IsGroupBufferSafe(ec)
                           ? (op_type == OpType::GET ? ER_SDKREAD_ERROR : ER_SDKWRITE_ERROR)
                           : ec;
            }
        }

        return ER_OK;
    } catch (...) {
        // Only this operation's tasks are ours to stop/drain. In KVMeta mode
        // keep the shared wrapper and registrations alive for unrelated I/O.
        // A thrown task may still have submitted remote DMA, so preserve the
        // exception; draining host workers alone does not prove BufferSafe.
        if (drain_on_timeout) {
            stop->store(true);
            for (auto &future : futures) {
                if (future.valid() && wait_ready(future)) {
                    try {
                        (void)future.get();
                    } catch (...) {
                        // Continue draining every submitted peer before rethrow.
                    }
                }
            }
        }
        throw;
    }
}

ClientErrorCode SdkWrapper::UpdateMooncakeSdkConfig(const std::shared_ptr<SdkBackendConfig> &sdk_backend_config,
                                                    RegistSpan *span,
                                                    const std::string &self_location_spec_name) {
    if (DataStorageType::DATA_STORAGE_TYPE_MOONCAKE != sdk_backend_config->type()) {
        return ER_OK;
    }
    auto config = std::dynamic_pointer_cast<MooncakeSdkConfig>(sdk_backend_config);
    if (!config) {
        KVCM_LOG_WARN("convert to mooncake config failed");
        return ER_INVALID_SDKBACKEND_CONFIG;
    }
    if (span == nullptr) {
        KVCM_LOG_WARN("regist span is null but mooncake config is not null");
        return ER_INVALID_PARAMS;
    }
    if (config->local_mem_ptr() != nullptr || config->local_buffer_size() != 0) {
        KVCM_LOG_WARN("local mem ptr already set, not support register multi mooncake sdk");
        return ER_INVALID_SDKBACKEND_CONFIG;
    }
    config->set_local_mem_ptr(span->base);
    config->set_local_buffer_size(span->size);
    config->set_self_location_spec_name(self_location_spec_name);
    return ER_OK;
}

ClientErrorCode SdkWrapper::PrepareSharedMemoryRegistration(const SharedMemoryRegistration &shared_memory_registration,
                                                            SharedMemoryRegistration &prepared_registration) {
    const bool disabled = shared_memory_registration.fd == -1 && shared_memory_registration.base == nullptr &&
                          shared_memory_registration.size == 0;
    if (disabled) {
        prepared_registration = shared_memory_registration;
        return ER_OK;
    }

    if (shared_memory_registration.fd < 0 || shared_memory_registration.base == nullptr ||
        shared_memory_registration.size == 0) {
        KVCM_LOG_WARN("shared memory registration must provide fd, base and size together");
        return ER_INVALID_PARAMS;
    }

    const uintptr_t base = reinterpret_cast<uintptr_t>(shared_memory_registration.base);
    if (shared_memory_registration.size > std::numeric_limits<uintptr_t>::max() - base) {
        KVCM_LOG_WARN("shared memory registration address range overflows");
        return ER_INVALID_PARAMS;
    }

    struct stat file_stat{};
    if (fstat(shared_memory_registration.fd, &file_stat) != 0 || file_stat.st_size < 0) {
        KVCM_LOG_WARN("failed to get a valid shared memory fd size");
        return ER_INVALID_PARAMS;
    }
    // An eRDMA buffer is mappable even though its driver reports st_size == 0.
    const bool is_erdma_buffer = file_stat.st_size == 0 && IsErdmaBufferFd(shared_memory_registration.fd);
    if (!is_erdma_buffer && static_cast<uintmax_t>(file_stat.st_size) < shared_memory_registration.size) {
        KVCM_LOG_WARN("shared memory fd is smaller than the registered range");
        return ER_INVALID_PARAMS;
    }

    int duplicated_fd = fcntl(shared_memory_registration.fd, F_DUPFD_CLOEXEC, 0);
    if (duplicated_fd < 0) {
        KVCM_LOG_WARN("duplicate shared memory fd failed");
        return ER_INVALID_PARAMS;
    }
    owned_shm_fds_.push_back(duplicated_fd);
    prepared_registration = shared_memory_registration;
    prepared_registration.fd = duplicated_fd;
    return ER_OK;
}

ClientErrorCode SdkWrapper::UpdateTairMempoolSdkConfig(const std::shared_ptr<SdkBackendConfig> &sdk_backend_config,
                                                      const std::vector<SharedMemoryRegistration> &host_registrations,
                                                      const std::vector<GpuMemorySpan> &gpu_registrations,
                                                      const std::shared_ptr<GpuMemoryReleaseState> &release_state) {
    if (!IsTairMempoolStorageType(sdk_backend_config->type())) {
        return ER_OK;
    }
    auto config = std::dynamic_pointer_cast<TairMempoolSdkConfig>(sdk_backend_config);
    if (!config) {
        KVCM_LOG_WARN("convert to tair mempool config failed");
        return ER_INVALID_SDKBACKEND_CONFIG;
    }
    if (!gpu_registrations.empty() &&
        GpuMemoryReleaseState::RegistrationBlocked().load(std::memory_order_acquire)) {
        KVCM_LOG_ERROR("GPU registration unavailable after unsafe cleanup; restart process");
        return ER_INVALID_PARAMS;
    }
    // Legacy single-segment fields mirror the first span so old callers keep working.
    const SharedMemoryRegistration *first = host_registrations.empty() ? nullptr : &host_registrations.front();
    config->set_shm_fd(first == nullptr ? -1 : first->fd);
    config->set_shm_size(first == nullptr ? 0 : first->size);
    config->set_client_base(first == nullptr ? nullptr : first->base);
    config->set_host_memory_spans(host_registrations);
    config->set_gpu_memory_spans(gpu_registrations);
    config->set_gpu_release_state(release_state);
    return ER_OK;
}

} // namespace kv_cache_manager
