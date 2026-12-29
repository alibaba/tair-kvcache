#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "kv_cache_manager/client/include/kv_meta_object_client.h"
#include "kv_cache_manager/client/include/kv_meta_transfer_client.h"

namespace kv_cache_manager {

class KvMetaObjectClientImpl final : public KvMetaObjectClient {
public:
    KvMetaObjectClientImpl(std::unique_ptr<KvMetaClient> metadata_client,
                           std::unique_ptr<KvMetaTransferClient> transfer_client,
                           std::uint64_t max_object_bytes,
                           std::int32_t write_timeout_seconds);
    ~KvMetaObjectClientImpl() override { Close(); }

    ClientErrorCode SaveObjects(const std::string &trace_id,
                                const std::vector<std::string> &keys,
                                const std::vector<std::uint64_t> &value_sizes,
                                const BlockBuffers &object_buffers) override;
    ClientErrorCode LoadObjects(const std::string &trace_id,
                                const std::vector<std::string> &keys,
                                const std::vector<std::uint64_t> &expected_value_sizes,
                                const BlockBuffers &object_buffers) override;
    ClientErrorCode Remove(const std::string &trace_id, const std::vector<std::string> &keys) override;
    void Close() noexcept override;
    ClientErrorCode UpdateMetadataAddresses(const std::vector<std::string> &addresses) override;
    std::pair<ClientErrorCode, std::optional<ObjectMeta>>
    GetObjectMeta(const std::string &key, std::uint32_t timeout_ms, const std::string &trace_id) override;

    KvMetaObjectResult
    LoadFromMeta(const ObjectMeta &meta, const BlockBuffer &buffer, const std::string &trace_id) override;

    KvMetaObjectResult SaveObjectsWithTransferState(const std::string &trace_id,
                                                    const std::vector<std::string> &keys,
                                                    const std::vector<std::uint64_t> &value_sizes,
                                                    const BlockBuffers &object_buffers) override;
    KvMetaObjectResult SaveObjectsWithUserData(const std::string &trace_id,
                                                const std::vector<std::string> &keys,
                                                const std::vector<std::uint64_t> &sizes,
                                                const BlockBuffers &buffers,
                                                const std::vector<KvMetaObjectUserData> &user_data) override;
    KvMetaObjectResult LoadObjectsWithTransferState(const std::string &trace_id,
                                                    const std::vector<std::string> &keys,
                                                    const std::vector<std::uint64_t> &expected_value_sizes,
                                                    const BlockBuffers &object_buffers) override;

private:
    ClientErrorCode SaveObjectsImpl(const std::string &trace_id,
                                    const std::vector<std::string> &keys,
                                    const std::vector<std::uint64_t> &value_sizes,
                                    const BlockBuffers &object_buffers,
                                    bool &data_transfer_may_be_inflight,
                                    const std::vector<KvMetaObjectUserData> &user_data);
    ClientErrorCode LoadObjectsImpl(const std::string &trace_id,
                                    const std::vector<std::string> &keys,
                                    const std::vector<std::uint64_t> &expected_value_sizes,
                                    const BlockBuffers &object_buffers,
                                    bool &data_transfer_may_be_inflight);
    KvMetaObjectResult LoadPayload(const std::string &trace_id,
                                   const UriStrVec &uris,
                                   const std::vector<std::uint64_t> &sizes,
                                   const BlockBuffers &buffers);
    class OperationGuard {
    public:
        OperationGuard(KvMetaObjectClientImpl *owner, bool require_transfer);
        ~OperationGuard() noexcept;

        OperationGuard(const OperationGuard &) = delete;
        OperationGuard &operator=(const OperationGuard &) = delete;

        [[nodiscard]] bool admitted() const noexcept { return admitted_; }

    private:
        KvMetaObjectClientImpl *owner_{nullptr};
        bool admitted_{false};
    };

    static ClientErrorCode ValidateRequest(const std::vector<std::string> &keys,
                                           const std::vector<std::uint64_t> &value_sizes,
                                           const BlockBuffers &object_buffers,
                                           std::uint64_t max_object_bytes);
    static ClientErrorCode ExtractUris(const std::vector<KvMetaValueLocation> &locations,
                                       const std::vector<std::uint64_t> &value_sizes,
                                       UriStrVec &uris);
    [[nodiscard]] bool TryBeginOperation(bool require_transfer);
    void EndOperation() noexcept;

    struct PendingRollback {
        std::string trace;
        std::string session;
        std::size_t count;
        ClientErrorCode failure;
        std::chrono::steady_clock::time_point expires;
        WriteDrainProbe drained;
    };
    using Clock = std::chrono::steady_clock;
    Clock::time_point RollbackDeadline();
    ClientErrorCode FinishSession(const std::string &trace, const std::string &session, std::size_t count,
                                  ClientErrorCode outcome, Clock::time_point lease_deadline, bool deferred = false);
    ClientErrorCode FinishWriteWithRetry(const std::string &trace, const std::string &session, std::size_t count,
                                         ClientErrorCode outcome, Clock::time_point lease_deadline, bool deferred);
    void DeferRollback(PendingRollback request);
    void RollbackLoop() noexcept;

    const std::shared_ptr<const ObjectMeta::Owner> metadata_owner_{std::make_shared<const ObjectMeta::Owner>()};
    std::unique_ptr<KvMetaClient> metadata_client_;
    std::unique_ptr<KvMetaTransferClient> transfer_client_;
    const bool supports_ranges_;
    std::uint64_t max_object_bytes_{0};
    std::int32_t write_timeout_seconds_{0};
    std::mutex mutex_;
    std::condition_variable lifecycle_condition_;
    std::size_t active_operations_{0};
    std::list<PendingRollback> rollbacks_;
    std::thread rollback_worker_;
    Clock::time_point rollback_deadline_{Clock::time_point::max()};
    bool closing_{false};
    bool closed_{false};
};

} // namespace kv_cache_manager
