#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/meta/types.h"

namespace kv_cache_manager {

enum class MetadataMutationKind {
    kPut,
    kUpsert,
    kDelete,
    kDeleteLocations,
};

struct MetadataMutation {
    MetadataMutation() = default;
    MetadataMutation(MetadataMutationKind mutation_kind,
                     KeyType mutation_key,
                     FieldMap fields = {},
                     std::vector<std::string> erase_fields = {})
        : kind(mutation_kind), key(mutation_key), fields(std::move(fields)), erase_fields(std::move(erase_fields)) {}

    const FieldMap &Fields() const noexcept { return fields; }
    const std::vector<std::string> &EraseFields() const noexcept { return erase_fields; }

    MetadataMutationKind kind = MetadataMutationKind::kPut;
    KeyType key = 0;
    FieldMap fields;
    std::vector<std::string> erase_fields;
};

struct MetadataReplicationOrigin {
    std::string group_id;
    std::string source_id;
    std::string history_id;
    std::string instance_id;
    std::string instance_generation;
    std::string baseline_id;
    uint64_t leader_epoch = 0;
    uint32_t lane_count = 1;
    uint32_t hash_version = 1;
    std::string registration_fingerprint;
    // Identifies the local copy, never part of the replicated stream identity.
    // Legacy disks may lack an ID. Primaries use source_id, replacements use their recovery ID.
    std::string local_copy_id;

    std::string InitialStandbyId() const { return "initial:" + history_id; }
    std::string InitialStandbyIdForSlot(uint32_t slot) const {
        return "initial-slot:" + std::to_string(slot) + ":" + history_id;
    }
};

inline bool ValidOrigin(const MetadataReplicationOrigin &origin) {
    return !origin.group_id.empty() && !origin.source_id.empty() && !origin.history_id.empty() &&
           !origin.instance_id.empty() && !origin.instance_generation.empty() && !origin.baseline_id.empty() &&
           origin.leader_epoch != 0 && origin.lane_count != 0 && origin.lane_count <= 2048 && origin.hash_version == 1;
}

inline bool SameHistory(const MetadataReplicationOrigin &a, const MetadataReplicationOrigin &b) {
    return a.group_id == b.group_id && a.source_id == b.source_id && a.leader_epoch == b.leader_epoch &&
           a.history_id == b.history_id && a.baseline_id == b.baseline_id;
}

inline bool SameOrigin(const MetadataReplicationOrigin &a, const MetadataReplicationOrigin &b) {
    return SameHistory(a, b) && a.instance_id == b.instance_id && a.instance_generation == b.instance_generation &&
           a.lane_count == b.lane_count && a.hash_version == b.hash_version &&
           a.registration_fingerprint == b.registration_fingerprint;
}

struct MetadataRecoveryProgress {
    std::vector<uint64_t> received;
    std::vector<uint64_t> memory;
    bool baseline_loaded = false;
    bool complete = false;
    bool failed = false;
    uint64_t scanned_keys = 0;
};

struct MetadataReplicationRecord {
    explicit MetadataReplicationRecord(MetadataMutation value) : mutation(std::move(value)) {}

    uint32_t lane_id = 0;
    uint64_t sequence = 0;
    const MetadataMutation mutation;
    std::atomic<bool> claimed{false};
};

using PreparedMetadataMutations = std::vector<std::shared_ptr<MetadataReplicationRecord>>;

class MetadataMutationObserver {
public:
    virtual ~MetadataMutationObserver() = default;
    virtual void OnPreparedMutations(const std::string &instance_id, PreparedMetadataMutations mutations) noexcept = 0;
    // A missed range requires a new baseline on the affected lane. Observers
    // without resumable streams conservatively reject the history.
    virtual void OnCaptureGap(const std::string &instance_id, uint32_t lane_id) noexcept {
        OnCaptureFailure(instance_id);
    }
    virtual void OnCaptureFailure(const std::string &instance_id) noexcept = 0;
};

enum class MetadataReplicationReadStatus {
    kBatch,
    kWait,
    kNeedsBootstrap,
    kInactive,
    kInvalidArgument,
};

struct MetadataReplicationReadResult {
    MetadataReplicationReadStatus status = MetadataReplicationReadStatus::kInactive;
    MetadataReplicationOrigin origin;
    std::vector<std::shared_ptr<const MetadataReplicationRecord>> records;
    uint64_t first_available_sequence = 1;
    uint64_t published_sequence = 0;
};

struct MetadataReplicationLaneStats {
    uint32_t lane_id = 0;
    uint64_t published_sequence = 0;
    uint64_t acknowledged_sequence = 0;
    uint64_t first_available_sequence = 1;
    size_t buffered_records = 0;
    size_t buffered_bytes = 0;
};

struct MetadataReplicationWindowStats {
    bool active = false;
    bool capture_failed = false;
    size_t buffered_records = 0;
    size_t buffered_bytes = 0;
    std::vector<MetadataReplicationLaneStats> lanes;
};

// This window owns field bytes and never performs network or disk operations.
// Read results share ownership; a transport must separately bound in-flight data.
class MetadataReplicationBuffer final : public MetadataMutationObserver {
public:
    using WakeCallback = std::function<void(const MetadataReplicationOrigin &, uint32_t)>;
    using ConsumerGeneration = uint64_t;
    struct Options {
        size_t max_records = 102400;
        size_t max_bytes = 64u << 20;
        size_t max_instances = 1024;
        size_t max_batch_bytes = 4u << 20;
        // peer_endpoint 模式为 0；固定成员模式为每条 lane 的备机消费槽位数（1～5）。
        uint32_t consumer_slots = 0;
    };

    MetadataReplicationBuffer();
    explicit MetadataReplicationBuffer(Options options);
    ~MetadataReplicationBuffer() override;
    MetadataReplicationBuffer(const MetadataReplicationBuffer &) = delete;
    MetadataReplicationBuffer &operator=(const MetadataReplicationBuffer &) = delete;

    ErrorCode RegisterInstance(const std::string &instance_id, const MetadataReplicationOrigin &origin) noexcept;
    void UnregisterInstance(const std::string &instance_id) noexcept;
    bool GetOrigin(const std::string &instance_id, MetadataReplicationOrigin &out) const;

    // after_sequence is the last record already applied by the recipient.
    MetadataReplicationReadResult ReadAfter(const std::string &instance_id,
                                            uint32_t lane_id,
                                            uint64_t after_sequence,
                                            size_t max_records,
                                            size_t max_bytes) const;
    bool Acknowledge(const std::string &instance_id, uint32_t lane_id, uint64_t sequence) noexcept;

    bool SupportsConsumerSlot(uint32_t slot) const noexcept;
    // 起点由调用方核验为已应用或已接收的连续前缀。仅在代次匹配且窗口覆盖起点时安装游标；0 表示空 slot。
    // 返回的代次仅在当前窗口内使用，注册失败返回 0，不改变原游标。
    ConsumerGeneration RegisterConsumer(const std::string &instance_id,
                                        uint32_t lane_id,
                                        uint32_t slot,
                                        uint64_t after_sequence,
                                        ConsumerGeneration expected_generation = 0) noexcept;
    MetadataReplicationReadResult ReadForConsumer(const std::string &instance_id,
                                                  uint32_t lane_id,
                                                  uint32_t slot,
                                                  ConsumerGeneration generation,
                                                  size_t max_records,
                                                  size_t max_bytes);
    // 调用方仍须核验实际发送范围；ReadForConsumer 得到的批次可能因传输限制而被截短。
    bool AcknowledgeConsumer(const std::string &instance_id,
                             uint32_t lane_id,
                             uint32_t slot,
                             ConsumerGeneration generation,
                             uint64_t sequence) noexcept;
    bool RemoveConsumer(const std::string &instance_id,
                        uint32_t lane_id,
                        uint32_t slot,
                        ConsumerGeneration generation) noexcept;
    MetadataReplicationWindowStats Stats(const std::string &instance_id) const;
    MetadataReplicationWindowStats Stats() const;
    // Callbacks run outside the window lock. UINT32_MAX denotes capture failure.
    void SetWakeCallback(WakeCallback callback);
    void Stop() noexcept;

    void OnMutations(const std::string &instance_id, std::vector<MetadataMutation> mutations) noexcept;
    void OnPreparedMutations(const std::string &instance_id, PreparedMetadataMutations mutations) noexcept override;
    void OnCaptureGap(const std::string &instance_id, uint32_t lane_id) noexcept override;
    void OnCaptureFailure(const std::string &instance_id) noexcept override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace kv_cache_manager
