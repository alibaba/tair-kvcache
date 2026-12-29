#include "src/master/meta/metadata_replication.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <deque>
#include <iterator>
#include <limits>
#include <list>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {

bool SameOrigin(const MetadataReplicationOrigin &a, const MetadataReplicationOrigin &b) {
    return std::tie(a.group_id,
                    a.source_id,
                    a.history_id,
                    a.instance_id,
                    a.instance_generation,
                    a.baseline_id,
                    a.leader_epoch,
                    a.lane_count,
                    a.hash_version,
                    a.registration_fingerprint) == std::tie(b.group_id,
                                                            b.source_id,
                                                            b.history_id,
                                                            b.instance_id,
                                                            b.instance_generation,
                                                            b.baseline_id,
                                                            b.leader_epoch,
                                                            b.lane_count,
                                                            b.hash_version,
                                                            b.registration_fingerprint);
}

size_t CappedAdd(size_t total, size_t value, size_t limit) { return value > limit - total ? limit : total + value; }

// Upper bounds for the current protobuf layout. The transport also checks the
// serialized size. Never charge reserved string capacity against the RPC limit.
constexpr size_t kDelimitedHeaderBytes = 6; // one tag and a uint32 length
size_t BatchHeaderBytes(const std::string &instance_id) {
    // ApplyBatchRequest: 32-byte session, instance ID, lane and first sequence.
    constexpr size_t overhead = 32 + 2 * kDelimitedHeaderBytes + 6 + 11;
    return CappedAdd(instance_id.size(), overhead, std::numeric_limits<size_t>::max());
}

struct RecordSize {
    size_t memory = sizeof(MetadataReplicationRecord) + 128;
    size_t wire = kDelimitedHeaderBytes + 2 + 11; // repeated mutation, kind and key
};

RecordSize RecordBytes(const MetadataMutation &mutation) {
    RecordSize bytes;
    const auto add = [](size_t &total, size_t value) {
        total = CappedAdd(total, value, std::numeric_limits<size_t>::max());
    };
    for (const auto &[field, value] : mutation.Fields()) {
        add(bytes.memory, sizeof(FieldMap::value_type) + 4 * sizeof(void *));
        add(bytes.memory, field.capacity());
        add(bytes.memory, value.capacity());
        add(bytes.wire, 3 * kDelimitedHeaderBytes);
        add(bytes.wire, field.size());
        add(bytes.wire, value.size());
    }
    add(bytes.memory, mutation.EraseFields().capacity() * sizeof(std::string));
    for (const auto &field : mutation.EraseFields()) {
        add(bytes.memory, field.capacity());
        add(bytes.wire, kDelimitedHeaderBytes);
        add(bytes.wire, field.size());
    }
    return bytes;
}

} // namespace

struct MetadataReplicationBuffer::Impl {
    static constexpr size_t kStripeCount = 64;
    static constexpr uint32_t kMaxConsumerSlots = 5;
    struct Stream;
    struct Entry {
        // Directory or retirement operations retain the Stream until every
        // queued entry is unlinked; retired entries never dereference it.
        Stream *stream = nullptr;
        uint32_t lane_id = 0;
        std::shared_ptr<const MetadataReplicationRecord> record;
        size_t bytes = 0;
        size_t wire_bytes = 0;
    };
    using Entries = std::list<Entry>;
    struct alignas(64) Stripe {
        mutable std::mutex mutex;
        Entries entries;
    };
    struct Consumer {
        ConsumerGeneration generation = 0;
        uint64_t sequence = 0;
        uint64_t offered = 0;
    };
    struct alignas(64) Lane {
        uint64_t published = 0;
        uint64_t acknowledged = 0;
        size_t bytes = 0;
        std::deque<Entries::iterator> entries;
        std::vector<Consumer> consumers;
    };
    struct Stream {
        MetadataReplicationOrigin origin;
        size_t stripe_seed = 0;
        std::atomic<bool> failed{false};
        std::atomic<bool> retired{false};
        std::vector<Lane> lanes;
    };
    struct PreparedRecord {
        std::shared_ptr<MetadataReplicationRecord> record;
        size_t bytes = 0;
        size_t wire_bytes = 0;
        bool gap = false;
    };
    struct Budget {
        size_t records = 0;
        size_t bytes = 0;
    };

    explicit Impl(Options limits) : options(limits) {}

    std::shared_ptr<Stream> Find(const std::string &instance_id) const {
        std::shared_lock lock(directory_mutex);
        const auto it = streams.find(instance_id);
        return stopped.load() || it == streams.end() ? nullptr : it->second;
    }

    size_t StripeIndex(const Stream &stream, uint32_t lane_id) const {
        return (stream.stripe_seed + lane_id) % kStripeCount;
    }

    bool Active(const Stream &stream) const {
        return !stopped.load() && !failed.load() && !stream.failed.load() && !stream.retired.load();
    }

    bool Fits(size_t records, size_t bytes) const {
        return records <= options.max_records - budget.records && bytes <= options.max_bytes - budget.bytes;
    }

    // The caller owns the destination stripe, including while linking a successful reservation.
    // On pressure, one publisher gets first use of reclaimed space. Never wait for another
    // stripe or for the eviction mutex with the budget mutex or a stripe held.
    bool Reserve(const Stream &stream,
                 std::unique_lock<std::mutex> &destination,
                 size_t records,
                 size_t bytes,
                 Entries &retired) {
        std::unique_lock lock(budget_mutex);
        if (evicting || !Fits(records, bytes)) {
            lock.unlock();
            destination.unlock();
            std::lock_guard sweep(eviction_mutex);
            if (!Active(stream)) {
                return false;
            }
            lock.lock();
            evicting = true;
            const bool need_space = !Fits(records, bytes);
            lock.unlock();
            try {
                if (need_space) {
                    EvictFor(records, bytes, retired);
                }
                destination.lock();
            } catch (...) {
                lock.lock();
                evicting = false;
                throw;
            }
            lock.lock();
            evicting = false;
            if (!Active(stream)) {
                return false;
            }
            // A prior reservation is linked or rolled back before its stripe can be
            // visited. Only releases can race this sweep. Each input batch fits alone.
            if (!Fits(records, bytes)) {
                throw std::logic_error("metadata replication window budget accounting mismatch");
            }
        }
        budget.records += records;
        budget.bytes += bytes;
        return true;
    }

    void Release(size_t records, size_t bytes) noexcept {
        std::lock_guard lock(budget_mutex);
        budget.records -= records;
        budget.bytes -= bytes;
    }

    Budget BudgetSnapshot() const {
        std::lock_guard lock(budget_mutex);
        return budget;
    }

    // The caller holds the entry's stripe. Payload destruction is deferred
    // until retired is destroyed after releasing that stripe.
    static void Retire(Stripe &stripe, Entries::iterator entry, Entries &retired) {
        auto &lane = entry->stream->lanes[entry->lane_id];
        lane.bytes -= entry->bytes;
        lane.entries.pop_front();
        retired.splice(retired.end(), stripe.entries, entry);
    }

    static uint64_t FirstAvailable(const Lane &lane) noexcept {
        return lane.entries.empty() ? lane.published + 1 : lane.entries.front()->record->sequence;
    }

    static bool Covers(const Lane &lane, uint64_t after_sequence) noexcept {
        return after_sequence <= lane.published && after_sequence + 1 >= FirstAvailable(lane);
    }

    static Consumer *CurrentConsumer(Lane &lane, uint32_t slot, ConsumerGeneration generation) noexcept {
        if (!generation || slot >= lane.consumers.size() || lane.consumers[slot].generation != generation) {
            return nullptr;
        }
        return &lane.consumers[slot];
    }

    ConsumerGeneration NextConsumerGeneration() noexcept {
        auto generation = consumer_generation.load(std::memory_order_relaxed);
        while (generation != std::numeric_limits<ConsumerGeneration>::max()) {
            if (consumer_generation.compare_exchange_weak(generation, generation + 1, std::memory_order_relaxed)) {
                return generation + 1;
            }
        }
        return 0;
    }

    static Budget TrimPrefix(Stripe &stripe, Lane &lane, uint64_t limit, Entries &retired) {
        Budget removed;
        while (!lane.entries.empty() && lane.entries.front()->record->sequence <= limit) {
            const auto entry = lane.entries.front();
            ++removed.records;
            removed.bytes += entry->bytes;
            Retire(stripe, entry, retired);
        }
        return removed;
    }

    static Budget TrimConsumers(Stripe &stripe, Lane &lane, Entries &retired) {
        auto minimum = std::numeric_limits<uint64_t>::max();
        for (const auto &consumer : lane.consumers) {
            if (consumer.generation) {
                minimum = std::min(minimum, consumer.sequence);
            }
        }
        if (minimum == std::numeric_limits<uint64_t>::max()) {
            lane.acknowledged = 0;
            return {};
        }
        lane.acknowledged = minimum;
        return TrimPrefix(stripe, lane, minimum, retired);
    }

    // Compare only the heads while under pressure. A nearly empty lane can
    // have unacknowledged RPCs even when another lane has a long stalled prefix.
    size_t BackloggedStripe(size_t first) const {
        size_t best = first, largest = 0;
        for (size_t offset = 0; offset < kStripeCount; ++offset) {
            const size_t index = (first + offset) % kStripeCount;
            const auto &stripe = stripes[index];
            std::lock_guard lock(stripe.mutex);
            if (stripe.entries.empty()) {
                continue;
            }
            const auto &head = stripe.entries.front();
            const auto &lane = head.stream->lanes[head.lane_id];
            if (lane.entries.size() > largest) {
                largest = lane.entries.size();
                best = index;
            }
        }
        return best;
    }

    void EvictFor(size_t records, size_t bytes, Entries &retired) {
        size_t first = eviction_cursor;
        if (options.consumer_slots > 1) {
            first = BackloggedStripe(first);
        }
        for (size_t offset = 0; offset < kStripeCount; ++offset) {
            auto &stripe = stripes[(first + offset) % kStripeCount];
            std::lock_guard lock(stripe.mutex);
            if (stripe.entries.empty()) {
                continue;
            }
            // ACKs can free space while we wait. Count their releases before revoking consumers.
            const auto snapshot = BudgetSnapshot();
            const size_t free_records = options.max_records - snapshot.records;
            const size_t free_bytes = options.max_bytes - snapshot.bytes;
            const size_t needed_records = records > free_records ? records - free_records : 0;
            const size_t needed_bytes = bytes > free_bytes ? bytes - free_bytes : 0;
            size_t stripe_records = 0, stripe_bytes = 0;
            while (!stripe.entries.empty() && (stripe_records < needed_records || stripe_bytes < needed_bytes)) {
                const auto entry = stripe.entries.begin();
                auto &lane = entry->stream->lanes[entry->lane_id];
                bool invalidated = false;
                for (auto &consumer : lane.consumers) {
                    if (consumer.generation && consumer.sequence < entry->record->sequence) {
                        consumer = {};
                        invalidated = true;
                    }
                }
                Budget removed{1, entry->bytes};
                Retire(stripe, entry, retired);
                if (invalidated) {
                    const auto acknowledged = TrimConsumers(stripe, lane, retired);
                    removed.records += acknowledged.records;
                    removed.bytes += acknowledged.bytes;
                }
                stripe_records += removed.records;
                stripe_bytes += removed.bytes;
            }
            if (stripe_records) {
                Release(stripe_records, stripe_bytes);
                // Resume after the actual victim, not after the starting
                // position. Otherwise every empty stripe before a live one
                // would repeatedly evict that same lane's newest history.
                eviction_cursor = (first + offset + 1) % kStripeCount;
            }
            if (stripe_records >= needed_records && stripe_bytes >= needed_bytes) {
                return;
            }
        }
    }

    void Clear(const std::shared_ptr<Stream> &stream) noexcept {
        Entries retired;
        for (auto &stripe : stripes) {
            std::lock_guard lock(stripe.mutex);
            size_t records = 0, bytes = 0;
            for (auto entry = stripe.entries.begin(); entry != stripe.entries.end();) {
                auto current = entry++;
                if (current->stream != stream.get()) {
                    continue;
                }
                ++records;
                bytes += current->bytes;
                Retire(stripe, current, retired);
            }
            if (records) {
                Release(records, bytes);
            }
        }
    }

    static MetadataReplicationLaneStats LaneStats(uint32_t index, const Lane &lane) {
        MetadataReplicationLaneStats stats;
        stats.lane_id = index;
        stats.published_sequence = lane.published;
        stats.acknowledged_sequence = lane.acknowledged;
        stats.first_available_sequence = FirstAvailable(lane);
        stats.buffered_records = lane.entries.size();
        stats.buffered_bytes = lane.bytes;
        return stats;
    }

    static void ReadLane(const Lane &lane,
                         uint64_t after_sequence,
                         size_t max_records,
                         size_t max_bytes,
                         MetadataReplicationReadResult &result) {
        result.published_sequence = lane.published;
        result.first_available_sequence = FirstAvailable(lane);
        if (!Covers(lane, after_sequence)) {
            result.status = MetadataReplicationReadStatus::kNeedsBootstrap;
            return;
        }
        if (after_sequence == lane.published) {
            result.status = MetadataReplicationReadStatus::kWait;
            return;
        }
        const auto start = static_cast<size_t>(after_sequence + 1 - result.first_available_sequence);
        size_t bytes = BatchHeaderBytes(result.origin.instance_id);
        for (size_t i = start; i < lane.entries.size() && result.records.size() < max_records; ++i) {
            const auto entry = lane.entries[i];
            if (bytes > max_bytes || entry->wire_bytes > max_bytes - bytes) {
                break;
            }
            result.records.push_back(entry->record);
            bytes += entry->wire_bytes;
        }
        result.status = result.records.empty() ? MetadataReplicationReadStatus::kInvalidArgument
                                               : MetadataReplicationReadStatus::kBatch;
    }

    void Notify(const std::shared_ptr<Stream> &stream, uint32_t lane_id) noexcept {
        try {
            const auto callback = std::atomic_load_explicit(&wake, std::memory_order_acquire);
            if (callback && !stopped.load() && !stream->retired.load()) {
                (*callback)(stream->origin, lane_id);
            }
        } catch (...) {
            // Notifications do not own delivery; the retained window does.
        }
    }

    void Fail(const std::shared_ptr<Stream> &stream) noexcept {
        if (stopped.load() || stream->retired.load() || stream->failed.exchange(true)) {
            return;
        }
        Clear(stream);
        Notify(stream, std::numeric_limits<uint32_t>::max());
    }

    // Keep the published sequence usable as a new checkpoint boundary. A reader
    // still on the old baseline must see a gap, never a silently skipped update.
    bool PublishGap(const std::shared_ptr<Stream> &stream, MetadataReplicationRecord &record) {
        auto &stripe = stripes[StripeIndex(*stream, record.lane_id)];
        Entries retired;
        std::unique_lock lock(stripe.mutex);
        if (!Active(*stream)) {
            return false;
        }
        auto &lane = stream->lanes[record.lane_id];
        if (lane.published == std::numeric_limits<uint64_t>::max() - 1) {
            lock.unlock();
            Fail(stream);
            return false;
        }
        record.sequence = ++lane.published;
        if (!lane.consumers.empty()) {
            std::fill(lane.consumers.begin(), lane.consumers.end(), Consumer{});
            lane.acknowledged = 0;
        }
        const auto bytes = lane.bytes;
        while (!lane.entries.empty()) {
            Retire(stripe, lane.entries.front(), retired);
        }
        if (!retired.empty()) {
            Release(retired.size(), bytes);
        }
        return true;
    }

    bool Publish(const std::shared_ptr<Stream> &stream,
                 size_t stripe_id,
                 const std::vector<PreparedRecord> &records,
                 size_t begin,
                 size_t end,
                 size_t bytes) {
        auto &stripe = stripes[stripe_id];
        Entries retired;
        std::unique_lock lock(stripe.mutex);
        if (!Active(*stream) || !Reserve(*stream, lock, end - begin, bytes, retired)) {
            return false;
        }
        size_t unused_records = end - begin, unused_bytes = bytes;
        try {
            for (size_t i = begin; i < end; ++i) {
                const auto &prepared = records[i];
                const auto &record = prepared.record;
                auto &lane = stream->lanes[record->lane_id];
                if (lane.published == std::numeric_limits<uint64_t>::max() - 1) {
                    Release(unused_records, unused_bytes);
                    lock.unlock();
                    Fail(stream);
                    return false;
                }
                record->sequence = lane.published + 1;
                stripe.entries.push_back(
                    Entry{stream.get(), record->lane_id, record, prepared.bytes, prepared.wire_bytes});
                const auto entry = std::prev(stripe.entries.end());
                try {
                    lane.entries.push_back(entry);
                } catch (...) {
                    stripe.entries.erase(entry);
                    throw;
                }
                lane.published = record->sequence;
                lane.bytes += prepared.bytes;
                --unused_records;
                unused_bytes -= prepared.bytes;
            }
        } catch (...) {
            Release(unused_records, unused_bytes);
            throw;
        }
        return true;
    }

    Options options;
    mutable std::shared_mutex directory_mutex;
    std::unordered_map<std::string, std::shared_ptr<Stream>> streams;
    std::array<Stripe, kStripeCount> stripes;
    mutable std::mutex budget_mutex;
    Budget budget;
    bool evicting = false; // Protected by budget_mutex.
    std::mutex eviction_mutex;
    size_t eviction_cursor = 0; // Protected by eviction_mutex.
    std::atomic<ConsumerGeneration> consumer_generation{0};
    std::atomic<bool> stopped{false};
    std::atomic<bool> failed{false};
    std::shared_ptr<const WakeCallback> wake;
};

MetadataReplicationBuffer::MetadataReplicationBuffer() : MetadataReplicationBuffer(Options{}) {}

MetadataReplicationBuffer::MetadataReplicationBuffer(Options options) : impl_(std::make_unique<Impl>(options)) {}

MetadataReplicationBuffer::~MetadataReplicationBuffer() = default;

ErrorCode MetadataReplicationBuffer::RegisterInstance(const std::string &instance_id,
                                                      const MetadataReplicationOrigin &origin) noexcept {
    try {
        if (instance_id.empty() || origin.instance_id != instance_id || origin.group_id.empty() ||
            origin.source_id.empty() || origin.history_id.empty() || origin.instance_generation.empty() ||
            origin.baseline_id.empty() || origin.leader_epoch == 0 || origin.lane_count == 0 ||
            origin.lane_count > 2048 || origin.hash_version != 1 || impl_->options.max_records == 0 ||
            impl_->options.max_bytes == 0 || impl_->options.max_instances == 0 || impl_->options.max_batch_bytes == 0 ||
            impl_->options.consumer_slots > Impl::kMaxConsumerSlots) {
            return EC_BADARGS;
        }
        std::unique_lock lock(impl_->directory_mutex);
        if (impl_->stopped.load() || impl_->failed.load()) {
            return EC_ERROR;
        }
        const auto found = impl_->streams.find(instance_id);
        if (found != impl_->streams.end()) {
            return !found->second->failed.load() && SameOrigin(found->second->origin, origin) ? EC_OK : EC_MISMATCH;
        }
        if (impl_->streams.size() >= impl_->options.max_instances) {
            return EC_OUT_OF_LIMIT;
        }
        auto stream = std::make_shared<Impl::Stream>();
        stream->origin = origin;
        stream->stripe_seed = std::hash<std::string>{}(instance_id) % Impl::kStripeCount;
        stream->lanes.resize(origin.lane_count);
        impl_->streams.emplace(instance_id, std::move(stream));
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

void MetadataReplicationBuffer::UnregisterInstance(const std::string &instance_id) noexcept {
    std::shared_ptr<Impl::Stream> retired;
    {
        std::unique_lock lock(impl_->directory_mutex);
        const auto found = impl_->streams.find(instance_id);
        if (found == impl_->streams.end()) {
            return;
        }
        retired = found->second;
        retired->retired.store(true);
        impl_->streams.erase(found);
    }
    impl_->Clear(retired);
}

bool MetadataReplicationBuffer::GetOrigin(const std::string &instance_id, MetadataReplicationOrigin &out) const {
    const auto stream = impl_->Find(instance_id);
    if (!stream || !impl_->Active(*stream)) {
        return false;
    }
    out = stream->origin;
    return true;
}

MetadataReplicationReadResult MetadataReplicationBuffer::ReadAfter(const std::string &instance_id,
                                                                   uint32_t lane_id,
                                                                   uint64_t after_sequence,
                                                                   size_t max_records,
                                                                   size_t max_bytes) const {
    MetadataReplicationReadResult result;
    const auto stream = impl_->Find(instance_id);
    if (!stream) {
        return result;
    }
    result.origin = stream->origin;
    if (impl_->failed.load() || stream->failed.load()) {
        result.status = MetadataReplicationReadStatus::kNeedsBootstrap;
        return result;
    }
    if (lane_id >= stream->lanes.size() || max_records == 0 || max_bytes == 0) {
        result.status = MetadataReplicationReadStatus::kInvalidArgument;
        return result;
    }
    auto &stripe = impl_->stripes[impl_->StripeIndex(*stream, lane_id)];
    std::lock_guard lock(stripe.mutex);
    if (impl_->stopped.load() || stream->retired.load()) {
        return result;
    }
    if (impl_->failed.load() || stream->failed.load()) {
        result.status = MetadataReplicationReadStatus::kNeedsBootstrap;
        return result;
    }
    Impl::ReadLane(stream->lanes[lane_id], after_sequence, max_records, max_bytes, result);
    return result;
}

bool MetadataReplicationBuffer::Acknowledge(const std::string &instance_id,
                                            uint32_t lane_id,
                                            uint64_t sequence) noexcept {
    if (impl_->options.consumer_slots != 0) {
        return false;
    }
    const auto stream = impl_->Find(instance_id);
    if (!stream || lane_id >= stream->lanes.size()) {
        return false;
    }
    Impl::Entries retired;
    auto &stripe = impl_->stripes[impl_->StripeIndex(*stream, lane_id)];
    std::lock_guard lock(stripe.mutex);
    if (!impl_->Active(*stream)) {
        return false;
    }
    auto &lane = stream->lanes[lane_id];
    if (sequence > lane.published) {
        return false;
    }
    lane.acknowledged = std::max(lane.acknowledged, sequence);
    const auto removed = Impl::TrimPrefix(stripe, lane, lane.acknowledged, retired);
    if (removed.records) {
        impl_->Release(removed.records, removed.bytes);
    }
    return true;
}

bool MetadataReplicationBuffer::SupportsConsumerSlot(uint32_t slot) const noexcept {
    return slot < impl_->options.consumer_slots;
}

MetadataReplicationBuffer::ConsumerGeneration MetadataReplicationBuffer::RegisterConsumer(
    const std::string &instance_id,
    uint32_t lane_id,
    uint32_t slot,
    uint64_t after_sequence,
    ConsumerGeneration expected_generation) noexcept {
    if (slot >= impl_->options.consumer_slots) {
        return 0;
    }
    try {
        const auto stream = impl_->Find(instance_id);
        if (!stream || lane_id >= stream->lanes.size()) {
            return 0;
        }
        auto &stripe = impl_->stripes[impl_->StripeIndex(*stream, lane_id)];
        std::lock_guard lock(stripe.mutex);
        auto &lane = stream->lanes[lane_id];
        if (!impl_->Active(*stream) || !Impl::Covers(lane, after_sequence)) {
            return 0;
        }
        const auto current_generation = lane.consumers.empty() ? 0 : lane.consumers[slot].generation;
        if (current_generation != expected_generation) {
            return 0;
        }
        if (lane.consumers.empty()) {
            lane.consumers.resize(impl_->options.consumer_slots);
        }
        const auto generation = impl_->NextConsumerGeneration();
        if (generation) {
            lane.consumers[slot] = {generation, after_sequence, after_sequence};
        }
        return generation;
    } catch (...) {
        return 0;
    }
}

MetadataReplicationReadResult MetadataReplicationBuffer::ReadForConsumer(const std::string &instance_id,
                                                                          uint32_t lane_id,
                                                                          uint32_t slot,
                                                                          ConsumerGeneration generation,
                                                                          size_t max_records,
                                                                          size_t max_bytes) {
    MetadataReplicationReadResult result;
    const auto stream = impl_->Find(instance_id);
    if (!stream) {
        return result;
    }
    result.origin = stream->origin;
    if (lane_id >= stream->lanes.size() || slot >= impl_->options.consumer_slots || generation == 0 ||
        max_records == 0 || max_bytes == 0) {
        result.status = MetadataReplicationReadStatus::kInvalidArgument;
        return result;
    }
    auto &stripe = impl_->stripes[impl_->StripeIndex(*stream, lane_id)];
    std::lock_guard lock(stripe.mutex);
    if (impl_->stopped.load() || stream->retired.load()) {
        return result;
    }
    auto &lane = stream->lanes[lane_id];
    auto *consumer = Impl::CurrentConsumer(lane, slot, generation);
    if (!impl_->Active(*stream) || !consumer) {
        result.status = MetadataReplicationReadStatus::kNeedsBootstrap;
        result.published_sequence = lane.published;
        result.first_available_sequence = Impl::FirstAvailable(lane);
        return result;
    }
    Impl::ReadLane(lane, consumer->sequence, max_records, max_bytes, result);
    if (!result.records.empty()) {
        consumer->offered = std::max(consumer->offered, result.records.back()->sequence);
    }
    return result;
}

bool MetadataReplicationBuffer::AcknowledgeConsumer(const std::string &instance_id,
                                                    uint32_t lane_id,
                                                    uint32_t slot,
                                                    ConsumerGeneration generation,
                                                    uint64_t sequence) noexcept {
    const auto stream = impl_->Find(instance_id);
    if (!stream || lane_id >= stream->lanes.size()) {
        return false;
    }
    Impl::Entries retired;
    auto &stripe = impl_->stripes[impl_->StripeIndex(*stream, lane_id)];
    std::lock_guard lock(stripe.mutex);
    auto &lane = stream->lanes[lane_id];
    auto *consumer = Impl::CurrentConsumer(lane, slot, generation);
    if (!impl_->Active(*stream) || !consumer || sequence > consumer->offered) {
        return false;
    }
    consumer->sequence = std::max(consumer->sequence, sequence);
    const auto removed = Impl::TrimConsumers(stripe, lane, retired);
    if (removed.records) {
        impl_->Release(removed.records, removed.bytes);
    }
    return true;
}

bool MetadataReplicationBuffer::RemoveConsumer(const std::string &instance_id,
                                               uint32_t lane_id,
                                               uint32_t slot,
                                               ConsumerGeneration generation) noexcept {
    const auto stream = impl_->Find(instance_id);
    if (!stream || lane_id >= stream->lanes.size()) {
        return false;
    }
    Impl::Entries retired;
    auto &stripe = impl_->stripes[impl_->StripeIndex(*stream, lane_id)];
    std::lock_guard lock(stripe.mutex);
    auto &lane = stream->lanes[lane_id];
    auto *consumer = Impl::CurrentConsumer(lane, slot, generation);
    if (!impl_->Active(*stream) || !consumer) {
        return false;
    }
    *consumer = {};
    const auto removed = Impl::TrimConsumers(stripe, lane, retired);
    if (removed.records) {
        impl_->Release(removed.records, removed.bytes);
    }
    return true;
}

MetadataReplicationWindowStats MetadataReplicationBuffer::Stats(const std::string &instance_id) const {
    MetadataReplicationWindowStats result;
    const auto stream = impl_->Find(instance_id);
    if (!stream || impl_->stopped.load() || stream->retired.load()) {
        return result;
    }
    result.active = true;
    result.capture_failed = impl_->failed.load() || stream->failed.load();
    for (uint32_t i = 0; i < stream->lanes.size(); ++i) {
        auto &stripe = impl_->stripes[impl_->StripeIndex(*stream, i)];
        std::lock_guard lock(stripe.mutex);
        auto lane = Impl::LaneStats(i, stream->lanes[i]);
        result.buffered_records = CappedAdd(result.buffered_records, lane.buffered_records, impl_->options.max_records);
        result.buffered_bytes = CappedAdd(result.buffered_bytes, lane.buffered_bytes, impl_->options.max_bytes);
        result.lanes.push_back(lane);
    }
    return result;
}

MetadataReplicationWindowStats MetadataReplicationBuffer::Stats() const {
    MetadataReplicationWindowStats result;
    const auto budget = impl_->BudgetSnapshot();
    result.active = !impl_->stopped.load();
    result.capture_failed = impl_->failed.load();
    result.buffered_records = budget.records;
    result.buffered_bytes = budget.bytes;
    std::shared_lock lock(impl_->directory_mutex);
    for (const auto &[id, stream] : impl_->streams) {
        result.capture_failed = result.capture_failed || stream->failed.load();
    }
    return result;
}

void MetadataReplicationBuffer::SetWakeCallback(WakeCallback callback) {
    std::shared_ptr<const WakeCallback> owned;
    if (callback) {
        owned = std::make_shared<const WakeCallback>(std::move(callback));
    }
    std::atomic_store_explicit(&impl_->wake, std::move(owned), std::memory_order_release);
}

void MetadataReplicationBuffer::Stop() noexcept {
    decltype(impl_->streams) retired_streams;
    {
        std::unique_lock lock(impl_->directory_mutex);
        if (impl_->stopped.exchange(true)) {
            return;
        }
        for (const auto &[id, stream] : impl_->streams) {
            stream->retired.store(true);
        }
        retired_streams.swap(impl_->streams);
    }
    Impl::Entries retired;
    for (auto &stripe : impl_->stripes) {
        std::lock_guard lock(stripe.mutex);
        size_t records = 0, bytes = 0;
        while (!stripe.entries.empty()) {
            const auto entry = stripe.entries.begin();
            ++records;
            bytes += entry->bytes;
            Impl::Retire(stripe, entry, retired);
        }
        if (records) {
            impl_->Release(records, bytes);
        }
    }
}

void MetadataReplicationBuffer::OnMutations(const std::string &instance_id,
                                            std::vector<MetadataMutation> mutations) noexcept {
    if (mutations.empty() || impl_->stopped.load()) {
        return;
    }
    try {
        PreparedMetadataMutations prepared;
        prepared.reserve(mutations.size());
        for (auto &mutation : mutations) {
            prepared.push_back(std::make_shared<MetadataReplicationRecord>(std::move(mutation)));
        }
        OnPreparedMutations(instance_id, std::move(prepared));
    } catch (...) {
        OnCaptureFailure(instance_id);
    }
}

void MetadataReplicationBuffer::OnPreparedMutations(const std::string &instance_id,
                                                    PreparedMetadataMutations mutations) noexcept {
    if (mutations.empty() || impl_->stopped.load()) {
        return;
    }
    std::shared_ptr<Impl::Stream> stream;
    try {
        stream = impl_->Find(instance_id);
        if (!stream) {
            OnCaptureFailure(instance_id);
            return;
        }
        if (!impl_->Active(*stream)) {
            return;
        }
        std::vector<Impl::PreparedRecord> prepared;
        prepared.reserve(mutations.size());
        std::bitset<2048> changed_lanes;
        size_t first_stripe = Impl::kStripeCount;
        bool single_stripe = true;
        const auto header = BatchHeaderBytes(instance_id);
        for (auto &record : mutations) {
            bool claimed = false;
            if (!record || !record->claimed.compare_exchange_strong(claimed, true)) {
                impl_->Fail(stream);
                return;
            }
            record->lane_id = HashKey(record->mutation.key) % stream->origin.lane_count;
            const auto bytes = RecordBytes(record->mutation);
            const bool gap = bytes.memory > impl_->options.max_bytes || header > impl_->options.max_batch_bytes ||
                             bytes.wire > impl_->options.max_batch_bytes - header;
            if (gap) {
                KVCM_LOG_ERROR("metadata replication record exceeds budget, instance=%s, lane=%u, memory=%zu/%zu, "
                               "wire=%zu+%zu/%zu, checkpoint required",
                               instance_id.c_str(),
                               record->lane_id,
                               bytes.memory,
                               impl_->options.max_bytes,
                               header,
                               bytes.wire,
                               impl_->options.max_batch_bytes);
            }
            changed_lanes.set(record->lane_id);
            const auto stripe = impl_->StripeIndex(*stream, record->lane_id);
            if (first_stripe == Impl::kStripeCount) {
                first_stripe = stripe;
            } else {
                single_stripe = single_stripe && first_stripe == stripe;
            }
            prepared.push_back({std::move(record), bytes.memory, bytes.wire, gap});
        }
        const auto publish = [&](size_t stripe, const std::vector<Impl::PreparedRecord> &records) {
            size_t begin = 0;
            while (begin < records.size()) {
                if (records[begin].gap) {
                    if (!impl_->PublishGap(stream, *records[begin].record)) {
                        return false;
                    }
                    ++begin;
                    continue;
                }
                size_t end = begin, bytes = 0;
                while (end < records.size() && !records[end].gap && end - begin < impl_->options.max_records &&
                       records[end].bytes <= impl_->options.max_bytes - bytes) {
                    bytes += records[end].bytes;
                    ++end;
                }
                if (!impl_->Publish(stream, stripe, records, begin, end, bytes)) {
                    return false;
                }
                begin = end;
            }
            return true;
        };
        if (single_stripe) {
            if (!publish(first_stripe, prepared)) {
                return;
            }
        } else {
            std::array<std::vector<Impl::PreparedRecord>, Impl::kStripeCount> groups;
            std::array<size_t, Impl::kStripeCount> group_counts{};
            for (const auto &record : prepared) {
                ++group_counts[impl_->StripeIndex(*stream, record.record->lane_id)];
            }
            for (size_t stripe = 0; stripe < groups.size(); ++stripe) {
                groups[stripe].reserve(group_counts[stripe]);
            }
            for (auto &record : prepared) {
                groups[impl_->StripeIndex(*stream, record.record->lane_id)].push_back(std::move(record));
            }
            for (size_t stripe = 0; stripe < groups.size(); ++stripe) {
                if (!publish(stripe, groups[stripe])) {
                    return;
                }
            }
        }
        for (uint32_t lane = 0; lane < stream->origin.lane_count; ++lane) {
            if (changed_lanes.test(lane)) {
                impl_->Notify(stream, lane);
            }
        }
    } catch (...) {
        if (stream) {
            impl_->Fail(stream);
        } else {
            OnCaptureFailure(instance_id);
        }
    }
}

void MetadataReplicationBuffer::OnCaptureFailure(const std::string &instance_id) noexcept {
    const auto stream = impl_->Find(instance_id);
    if (stream) {
        impl_->Fail(stream);
    } else if (!impl_->stopped.load()) {
        impl_->failed.store(true);
    }
}

} // namespace kv_cache_manager
