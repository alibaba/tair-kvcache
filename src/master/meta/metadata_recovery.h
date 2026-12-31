#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "src/master/meta/metadata_replication.h"

namespace kv_cache_manager {

// Volatile ownership of received changes while a disk baseline is being loaded.
// Receiving a batch does not mean that Local has applied it.
class MetadataRecoveryInbox {
public:
    struct Options {
        size_t max_records = 1024000;
        size_t max_bytes = 256u << 20;
        size_t max_batch_records = 4096;
        size_t max_batch_bytes = 4u << 20;

        // Optional attempt-local spill. Q remains volatile. Never use spill files
        // as a durable replica prefix or resume them under a different epoch.
        size_t spill_bytes = 0;
        std::string spill_directory = {};
        uint64_t min_free_bytes = 0;
        // Server policy for an inbox configured only in bytes. Explicit record limits are still hard limits.
        static Options ForByteBudget(size_t bytes) noexcept;
    };
    struct Batch {
        uint32_t lane_id = 0;
        uint64_t first_sequence = 0;
        std::vector<MetadataMutation> mutations;
        size_t bytes = 0;
        uint64_t lease = 0;
    };
    struct ReplayGroup {
        std::vector<Batch> batches;
        uint64_t lease = 0;
    };

    MetadataRecoveryInbox(std::vector<uint64_t> start, Options options);
    ~MetadataRecoveryInbox();
    struct Stats {
        size_t records = 0, bytes = 0, peak_records = 0, peak_bytes = 0, written = 0;
    };
    Stats GetStats() const;
    // EC_EXIST leaves mutations untouched so the caller can apply the live batch after handoff.
    ErrorCode Push(uint32_t lane_id, uint64_t first_sequence, std::vector<MetadataMutation> &&mutations);
    ErrorCode Pop(Batch &out);
    void FinishBatch(Batch &batch);
    // Groups share the single replay lease with Pop. Only the group owns the lease.
    ErrorCode PopGroup(ReplayGroup &out, size_t max_records);
    void FinishGroup(ReplayGroup &group);
    // EC_EXIST means that more queued changes must be applied before handoff.
    ErrorCode Complete(const std::vector<uint64_t> &memory, const std::vector<uint64_t> &target);
    std::vector<uint64_t> Received() const;
    bool IsComplete() const;
    bool IsFailed() const;
    void Cancel() noexcept;

private:
    ErrorCode CheckPopLocked(uint64_t lease);
    uint64_t BeginLeaseLocked(size_t records, size_t bytes);
    void FinishLease(uint64_t lease);

    struct Spool;
    std::unique_ptr<Spool> spool_;
    size_t peak_bytes_ = 0, peak_records_ = 0;
    const Options options_;
    mutable std::mutex mutex_;
    std::vector<uint64_t> received_;
    std::deque<Batch> batches_;
    size_t records_ = 0;
    size_t bytes_ = 0;
    uint64_t next_lease_ = 1;
    uint64_t active_lease_ = 0;
    size_t active_records_ = 0;
    size_t active_bytes_ = 0;
    bool failed_ = false;
    bool complete_ = false;
};

} // namespace kv_cache_manager
