#include "src/master/meta/metadata_recovery.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iterator>
#include <string_view>
#include <sys/statvfs.h>
#include <unistd.h>
#include <zstd.h>
#include <limits>
#include <type_traits>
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

// The file belongs to one recovery attempt only. FIFO across all lanes is
// stronger than per-lane ordering. Never recover a new epoch from these bytes:
// Q acknowledges temporary reception, not the durable RocksDB watermark.
struct MetadataRecoveryInbox::Spool {
    struct Frame {
        off_t offset;
        size_t size, raw_size, batches;
    };
    int fd = -1;
    size_t written = 0, pending_count = 0;
    std::deque<Frame> frames;
    std::string pending;
    std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> encoder{ZSTD_createCCtx(), &ZSTD_freeCCtx};

    ~Spool() {
        if (fd >= 0) {
            close(fd);
        }
    }

    bool Transfer(bool write, char *data, size_t size, off_t offset) const {
        while (size) {
            const auto n = write ? pwrite(fd, data, size, offset) : pread(fd, data, size, offset);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                fprintf(stderr, "recovery_spill_io write=%d remaining=%zu errno=%d\n", int(write), size, n ? errno : 0);
                return false;
            }
            size -= n;
            offset += n;
            data += n;
        }
        return true;
    }

    template <class T>
    void Append(T n) {
        static_assert(std::is_integral_v<T>);
        pending.append(reinterpret_cast<const char *>(&n), sizeof(n));
    }
    void String(const std::string &s) {
        Append(s.size());
        pending.append(s);
    }
    ErrorCode Stage(const Batch &batch, const Options &options) {
        Append(batch.lane_id);
        Append(batch.first_sequence);
        Append(batch.bytes);
        Append(batch.mutations.size());
        for (const auto &mutation : batch.mutations) {
            Append(static_cast<uint8_t>(mutation.kind));
            Append(mutation.key);
            Append(mutation.fields.size());
            for (const auto &[key, value] : mutation.fields) {
                String(key);
                String(value);
            }
            Append(mutation.erase_fields.size());
            for (const auto &key : mutation.erase_fields) {
                String(key);
            }
        }
        ++pending_count;
        if (pending.size() < (1u << 20)) {
            return EC_OK;
        }
        if (fd < 0) {
            auto name = options.spill_directory + "/.inbox-XXXXXX";
            fd = mkostemp(name.data(), O_CLOEXEC);
            if (fd < 0 || unlink(name.c_str()) != 0 || !encoder ||
                ZSTD_isError(ZSTD_CCtx_setParameter(encoder.get(), ZSTD_c_compressionLevel, 1)) ||
                ZSTD_isError(ZSTD_CCtx_setParameter(encoder.get(), ZSTD_c_checksumFlag, 1))) {
                return EC_IO_ERROR;
            }
        }
        std::string encoded(ZSTD_compressBound(pending.size()), '\0');
        const auto n = ZSTD_compress2(encoder.get(), encoded.data(), encoded.size(), pending.data(), pending.size());
        if (ZSTD_isError(n)) {
            return EC_IO_ERROR;
        }
        struct statvfs space {};
        if (fstatvfs(fd, &space) || !space.f_frsize) {
            return EC_IO_ERROR;
        }
        if (n > options.spill_bytes - written ||
            n > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - written ||
            space.f_bavail <= options.min_free_bytes / space.f_frsize + (n + space.f_frsize - 1) / space.f_frsize) {
            return EC_OUT_OF_LIMIT;
        }
        if (!Transfer(true, encoded.data(), n, written)) {
            return EC_IO_ERROR;
        }
        frames.push_back({static_cast<off_t>(written), n, pending.size(), pending_count});
        written += n;
        pending_count = 0;
        pending.clear();
        return EC_OK;
    }

    template <class T>
    static bool Consume(std::string_view &data, T &n) {
        static_assert(std::is_integral_v<T>);
        if (data.size() < sizeof(n)) {
            return false;
        }
        std::memcpy(&n, data.data(), sizeof(n));
        data.remove_prefix(sizeof(n));
        return true;
    }
    static bool ReadString(std::string_view &data, std::string &s) {
        size_t n;
        if (!Consume(data, n) || n > data.size()) {
            return false;
        }
        s.assign(data.data(), n);
        data.remove_prefix(n);
        return true;
    }
    static bool Decode(std::string_view &data, Batch &batch, size_t lanes, const Options &options) {
        size_t count;
        if (!Consume(data, batch.lane_id) || batch.lane_id >= lanes || !Consume(data, batch.first_sequence) ||
            !batch.first_sequence || !Consume(data, batch.bytes) || !batch.bytes || !Consume(data, count) ||
            !count || count > options.max_batch_records || count > data.size()) {
            return false;
        }
        batch.mutations.resize(count);
        for (auto &mutation : batch.mutations) {
            uint8_t kind;
            size_t fields, erase;
            if (!Consume(data, kind) || kind > static_cast<uint8_t>(MetadataMutationKind::kDeleteLocations) ||
                !Consume(data, mutation.key) || HashKey(mutation.key) % lanes != batch.lane_id ||
                !Consume(data, fields) || fields > data.size() / (2 * sizeof(size_t))) {
                return false;
            }
            mutation.kind = static_cast<MetadataMutationKind>(kind);
            for (size_t i = 0; i < fields; ++i) {
                std::string key, value;
                if (!ReadString(data, key) || !ReadString(data, value) ||
                    !mutation.fields.emplace(std::move(key), std::move(value)).second) {
                    return false;
                }
            }
            if (!Consume(data, erase) || erase > data.size() / sizeof(size_t)) {
                return false;
            }
            mutation.erase_fields.resize(erase);
            for (auto &key : mutation.erase_fields) {
                if (!ReadString(data, key)) {
                    return false;
                }
            }
        }
        return true;
    }
    // Decode one bounded block. A partial decode can never be leased.
    bool Refill(std::deque<Batch> &out, size_t lanes, const Options &options) {
        std::string raw;
        size_t count = 0;
        if (!frames.empty()) {
            const auto &f = frames.front();
            std::string encoded(f.size, '\0');
            raw.resize(f.raw_size);
            if (!Transfer(false, encoded.data(), f.size, f.offset) ||
                ZSTD_decompress(raw.data(), raw.size(), encoded.data(), encoded.size()) != raw.size()) {
                return false;
            }
            count = f.batches;
            frames.pop_front();
        } else {
            raw.swap(pending);
            count = std::exchange(pending_count, 0);
        }
        std::string_view data(raw);
        for (size_t i = 0; i < count; ++i) {
            out.emplace_back();
            if (!Decode(data, out.back(), lanes, options)) {
                return false;
            }
        }
        return data.empty();
    }
};

MetadataRecoveryInbox::Options MetadataRecoveryInbox::Options::ForByteBudget(size_t bytes) noexcept {
    Options options;
    // Keep the legacy limit through 256 MiB. Beyond that, allow one more queued change
    // per KiB (one 16 x 64 B location), bounding tiny deletes as well as large writes.
    // Push still charges the actual retained fields and batches, including the active lease.
    if (bytes > options.max_bytes) {
        options.max_records += (bytes - options.max_bytes) / 1024;
    }
    options.max_bytes = bytes;
    return options;
}

MetadataRecoveryInbox::MetadataRecoveryInbox(std::vector<uint64_t> start, Options options)
    : options_(std::move(options)), received_(std::move(start)) {
    if (options_.spill_bytes) {
        failed_ = options_.spill_directory.empty() || options_.spill_directory.front() != '/' ||
                  options_.spill_directory.find('\0') != std::string::npos ||
                  options_.spill_bytes > std::numeric_limits<size_t>::max() - options_.max_bytes;
        if (!failed_) {
            spool_ = std::make_unique<Spool>();
        }
    }
}

MetadataRecoveryInbox::~MetadataRecoveryInbox() = default;

MetadataRecoveryInbox::Stats MetadataRecoveryInbox::GetStats() const {
    std::lock_guard lock(mutex_);
    return {records_, bytes_, peak_records_, peak_bytes_, spool_ ? spool_->written : 0};
}

ErrorCode
MetadataRecoveryInbox::Push(uint32_t lane_id, uint64_t first_sequence, std::vector<MetadataMutation> &&mutations) {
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
                   AddBytes(name.capacity(), max_bytes, bytes) && AddBytes(value.capacity(), max_bytes, bytes) &&
                   AddBytes(name.size(), options_.max_batch_bytes, payload) &&
                   AddBytes(value.size(), options_.max_batch_bytes, payload);
        }
        fits = fits && AddBytes(mutation.EraseFields().capacity() * sizeof(std::string), max_bytes, bytes);
        for (const auto &field : mutation.EraseFields()) {
            fits = fits && AddBytes(field.capacity(), max_bytes, bytes) &&
                   AddBytes(field.size(), options_.max_batch_bytes, payload);
        }
    }
    // Bound a single decoded batch separately from the total queued work.
    const auto logical_limit = max_bytes + options_.spill_bytes;
    if (!fits || bytes > max_bytes || bytes_ > logical_limit - bytes) {
        fprintf(stderr, "recovery_inbox_limit lane=%u records=%zu queued_bytes=%zu batch=%zu payload=%zu "
                        "record_limit=%zu byte_limit=%zu fits=%d\n",
                lane_id, records_, bytes_, bytes, payload, options_.max_records, logical_limit, int(fits));
        failed_ = true;
        return EC_OUT_OF_LIMIT;
    }
    Batch batch;
    batch.lane_id = lane_id;
    batch.first_sequence = received + 1;
    if (mutations.capacity() == count) {
        batch.mutations = std::move(mutations);
    } else {
        // Retain only the charged suffix, including when the caller reserved a larger vector.
        batch.mutations.assign(std::make_move_iterator(mutations.begin() + skip),
                               std::make_move_iterator(mutations.end()));
    }
    batch.bytes = bytes;
    if (spool_) {
        try {
            const auto ec = spool_->Stage(batch, options_);
            if (ec != EC_OK) {
                fprintf(stderr, "recovery_spill_failed code=%d records=%zu queued_bytes=%zu written=%zu limit=%zu\n",
                        int(ec), records_, bytes_, spool_->written, options_.spill_bytes);
                failed_ = true;
                return ec;
            }
        } catch (...) {
            failed_ = true;
            return EC_ERROR;
        }
    } else {
        batches_.push_back(std::move(batch));
    }
    records_ += count;
    bytes_ += bytes;
    peak_records_ = std::max(peak_records_, records_);
    peak_bytes_ = std::max(peak_bytes_, bytes_);
    if (spool_ && (records_ >> 20) != ((records_ - count) >> 20)) {
        fprintf(stderr, "recovery_inbox records=%zu queued_bytes=%zu written=%zu\n", records_, bytes_, spool_->written);
    }
    received_[lane_id] = last_sequence;
    return EC_OK;
}

ErrorCode MetadataRecoveryInbox::CheckPopLocked(uint64_t lease) {
    if (failed_) {
        return EC_MISMATCH;
    }
    if (active_lease_ != 0 || lease != 0) {
        return EC_EXIST;
    }
    if (batches_.empty() && spool_ && records_) {
        try {
            if (!spool_->Refill(batches_, received_.size(), options_) || batches_.empty()) {
                failed_ = true;
                return EC_IO_ERROR;
            }
        } catch (...) {
            failed_ = true;
            return EC_ERROR;
        }
    }
    if (batches_.empty()) {
        return EC_NOENT;
    }
    if (next_lease_ == 0) {
        failed_ = true;
        return EC_OUT_OF_LIMIT;
    }
    return EC_OK;
}

uint64_t MetadataRecoveryInbox::BeginLeaseLocked(size_t records, size_t bytes) {
    active_lease_ = next_lease_++;
    active_records_ = records;
    active_bytes_ = bytes;
    return active_lease_;
}

ErrorCode MetadataRecoveryInbox::Pop(Batch &out) {
    std::lock_guard lock(mutex_);
    if (const auto ec = CheckPopLocked(out.lease); ec != EC_OK) {
        return ec;
    }
    out = std::move(batches_.front());
    batches_.pop_front();
    out.lease = BeginLeaseLocked(out.mutations.size(), out.bytes);
    return EC_OK;
}

ErrorCode MetadataRecoveryInbox::PopGroup(ReplayGroup &out, size_t max_records) {
    if (max_records == 0) {
        return EC_BADARGS;
    }
    std::lock_guard lock(mutex_);
    if (const auto ec = CheckPopLocked(out.lease); ec != EC_OK) {
        return ec;
    }
    if (!out.batches.empty()) {
        return EC_EXIST;
    }
    // Bound work per lease for both tiny batches and large decoded payloads.
    // Always take the first batch whole, even if it alone exceeds a group limit.
    constexpr size_t kMaxBatches = 128;
    constexpr size_t kMaxBytes = 16u << 20;
    size_t count = 0, records = 0, bytes = 0;
    for (const auto &batch : batches_) {
        if (count && (batch.mutations.size() > max_records - records || batch.bytes > kMaxBytes - bytes)) {
            break;
        }
        records += batch.mutations.size();
        bytes += batch.bytes;
        if (++count == kMaxBatches || records >= max_records || bytes >= kMaxBytes) {
            break;
        }
    }
    // Allocate before detaching anything. The remaining transfers cannot throw.
    static_assert(std::is_nothrow_move_assignable_v<Batch>);
    try {
        out.batches.resize(count);
    } catch (...) {
        return EC_ERROR;
    }
    for (auto &batch : out.batches) {
        batch = std::move(batches_.front());
        batches_.pop_front();
    }
    out.lease = BeginLeaseLocked(records, bytes);
    return EC_OK;
}

void MetadataRecoveryInbox::FinishBatch(Batch &batch) {
    const auto lease = batch.lease;
    batch = {};
    FinishLease(lease);
}

void MetadataRecoveryInbox::FinishGroup(ReplayGroup &group) {
    const auto lease = group.lease;
    group = {};
    FinishLease(lease);
}

void MetadataRecoveryInbox::FinishLease(uint64_t lease) {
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
    if (records_ || !batches_.empty() || active_lease_ != 0) {
        return EC_EXIST;
    }
    for (size_t i = 0; i < memory.size(); ++i) {
        if (memory[i] != received_[i] || memory[i] < target[i]) {
            return EC_TIMEOUT;
        }
    }
    if (spool_) {
        fprintf(stderr, "recovery_inbox_complete peak_records=%zu peak_bytes=%zu written=%zu\n",
                peak_records_, peak_bytes_, spool_->written);
        spool_->frames.clear();
        if (spool_->fd >= 0) {
            close(spool_->fd);
            spool_->fd = -1;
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
    spool_.reset();
    batches_.clear();
    records_ = active_records_;
    bytes_ = active_bytes_;
}

} // namespace kv_cache_manager
