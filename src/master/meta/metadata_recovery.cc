#include "src/master/meta/metadata_recovery.h"

#include <limits>
#include <utility>

#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {
bool AddBytes(size_t value, size_t limit, size_t &total) {
    if (value > limit || total > limit - value) {
        return false;
    }
    total += value;
    return true;
}
} // namespace

MetadataRecoveryInbox::MetadataRecoveryInbox(std::vector<uint64_t> start, Options options)
    : options_(options), received_(std::move(start)) {}

ErrorCode
MetadataRecoveryInbox::Push(uint32_t lane_id, uint64_t first_sequence, const std::vector<MetadataMutation> &mutations) {
    std::lock_guard lock(mutex_);
    if (failed_) {
        return EC_MISMATCH;
    }
    if (complete_) {
        return EC_EXIST;
    }
    if (lane_id >= received_.size() || mutations.empty() || mutations.size() > options_.max_batch_records ||
        first_sequence == 0 || mutations.size() - 1 > std::numeric_limits<uint64_t>::max() - first_sequence) {
        return EC_BADARGS;
    }
    const auto last_sequence = first_sequence + mutations.size() - 1;
    const auto received = received_[lane_id];
    if (last_sequence <= received) {
        return EC_OK;
    }
    if (received == std::numeric_limits<uint64_t>::max() || first_sequence > received + 1) {
        failed_ = true;
        return EC_MISMATCH;
    }
    const size_t skip = received >= first_sequence ? static_cast<size_t>(received - first_sequence + 1) : 0;
    const auto count = mutations.size() - skip;
    size_t bytes = sizeof(Batch);
    // The RPC layer validates the full protobuf size. Payload and retained
    // memory have separate budgets; object overhead is not part of the wire.
    size_t payload = 0;
    const auto max_bytes = options_.max_bytes;
    bool fits = count <= options_.max_records && records_ <= options_.max_records - count &&
                count <= std::numeric_limits<size_t>::max() / sizeof(MetadataMutation) &&
                AddBytes(count * sizeof(MetadataMutation), max_bytes, bytes);
    for (size_t i = skip; i < mutations.size(); ++i) {
        const auto &mutation = mutations[i];
        if (HashKey(mutation.key) % received_.size() != lane_id ||
            (mutation.kind != MetadataMutationKind::kPut && mutation.kind != MetadataMutationKind::kUpsert &&
             mutation.kind != MetadataMutationKind::kDelete &&
             mutation.kind != MetadataMutationKind::kDeleteLocations)) {
            failed_ = true;
            return EC_BADARGS;
        }
        for (const auto &[name, value] : mutation.Fields()) {
            fits = fits && AddBytes(sizeof(FieldMap::value_type) + 2 * sizeof(void *), max_bytes, bytes) &&
                   AddBytes(name.size(), max_bytes, bytes) && AddBytes(value.size(), max_bytes, bytes) &&
                   AddBytes(name.size(), options_.max_batch_bytes, payload) &&
                   AddBytes(value.size(), options_.max_batch_bytes, payload);
        }
        for (const auto &field : mutation.EraseFields()) {
            fits = fits && AddBytes(sizeof(std::string), max_bytes, bytes) &&
                   AddBytes(field.size(), max_bytes, bytes) &&
                   AddBytes(field.size(), options_.max_batch_bytes, payload);
        }
    }
    if (!fits || bytes > max_bytes || bytes_ > max_bytes - bytes) {
        failed_ = true;
        return EC_OUT_OF_LIMIT;
    }
    Batch batch;
    batch.lane_id = lane_id;
    batch.first_sequence = received + 1;
    batch.mutations.assign(mutations.begin() + skip, mutations.end());
    batch.bytes = bytes;
    batches_.push_back(std::move(batch));
    records_ += count;
    bytes_ += bytes;
    received_[lane_id] = last_sequence;
    return EC_OK;
}

ErrorCode MetadataRecoveryInbox::Pop(Batch &out) {
    std::lock_guard lock(mutex_);
    if (failed_) {
        return EC_MISMATCH;
    }
    if (active_lease_ != 0 || out.lease != 0) {
        return EC_EXIST;
    }
    if (batches_.empty()) {
        return EC_NOENT;
    }
    if (next_lease_ == 0) {
        failed_ = true;
        return EC_OUT_OF_LIMIT;
    }
    out = std::move(batches_.front());
    batches_.pop_front();
    out.lease = next_lease_++;
    active_lease_ = out.lease;
    active_records_ = out.mutations.size();
    active_bytes_ = out.bytes;
    return EC_OK;
}

void MetadataRecoveryInbox::FinishBatch(Batch &batch) {
    const auto lease = batch.lease;
    batch = {};
    std::lock_guard lock(mutex_);
    if (lease != 0 && lease == active_lease_) {
        records_ -= active_records_;
        bytes_ -= active_bytes_;
        active_lease_ = 0;
        active_records_ = 0;
        active_bytes_ = 0;
    }
}

ErrorCode MetadataRecoveryInbox::Complete(const std::vector<uint64_t> &memory, const std::vector<uint64_t> &target) {
    std::lock_guard lock(mutex_);
    if (failed_) {
        return EC_MISMATCH;
    }
    if (memory.size() != received_.size() || target.size() != received_.size()) {
        return EC_BADARGS;
    }
    if (!batches_.empty() || active_lease_ != 0) {
        return EC_EXIST;
    }
    for (size_t i = 0; i < memory.size(); ++i) {
        if (memory[i] != received_[i] || memory[i] < target[i]) {
            return EC_TIMEOUT;
        }
    }
    complete_ = true;
    return EC_OK;
}

std::vector<uint64_t> MetadataRecoveryInbox::Received() const {
    std::lock_guard lock(mutex_);
    return received_;
}

bool MetadataRecoveryInbox::IsComplete() const {
    std::lock_guard lock(mutex_);
    return complete_;
}

bool MetadataRecoveryInbox::IsFailed() const {
    std::lock_guard lock(mutex_);
    return failed_;
}

void MetadataRecoveryInbox::Cancel() noexcept {
    std::lock_guard lock(mutex_);
    failed_ = true;
    batches_.clear();
    records_ = active_records_;
    bytes_ = active_bytes_;
}

} // namespace kv_cache_manager
