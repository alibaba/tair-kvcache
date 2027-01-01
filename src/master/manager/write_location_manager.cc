#include "src/master/manager/write_location_manager.h"

#include <algorithm>
#include <cassert>

#include "src/master/common/logger.h"
#include "src/master/common/timestamp_util.h"
namespace kv_cache_manager {

namespace {
constexpr int64_t kDefaultExpireLoopSleepTimeUs = 5 * 1000 * 1000;
constexpr int64_t kMinExpireLoopSleepTimeUs = 1000;
} // namespace

WriteLocationManager::SessionIdMap::SessionIdMap(size_t session_shard_count, size_t location_shard_count) {
    Reset(NormalizeShardCount(session_shard_count), NormalizeShardCount(location_shard_count));
}

void WriteLocationManager::SessionIdMap::Reset(size_t session_shard_count, size_t location_shard_count) {
    assert(session_shard_count >= 1 && session_shard_count <= kMaxShardCount &&
           (session_shard_count & (session_shard_count - 1)) == 0);
    assert(location_shard_count >= 1 && location_shard_count <= kMaxShardCount &&
           (location_shard_count & (location_shard_count - 1)) == 0);
    session_shard_count_ = session_shard_count;
    session_shard_mask_ = session_shard_count_ - 1;
    location_shard_count_ = location_shard_count;
    location_shard_mask_ = location_shard_count_ - 1;
    session_shards_ = std::make_unique<SessionShard[]>(session_shard_count_);
    location_shards_ = std::make_unique<LocationShard[]>(location_shard_count_);
}

void WriteLocationManager::SessionIdMap::AddToLocationIndex(const std::vector<std::string> &location_ids) {
    for (const auto &id : location_ids) {
        auto &shard = location_shards_[LocationShardIndex(id)];
        std::lock_guard<std::mutex> lock(shard.mux);
        ++shard.location_id_index[id];
    }
}

void WriteLocationManager::SessionIdMap::RemoveFromLocationIndex(const std::vector<std::string> &location_ids) {
    for (const auto &id : location_ids) {
        auto &shard = location_shards_[LocationShardIndex(id)];
        std::lock_guard<std::mutex> lock(shard.mux);
        if (auto it = shard.location_id_index.find(id); it != shard.location_id_index.end() && --it->second == 0) {
            shard.location_id_index.erase(it);
        }
    }
}

size_t WriteLocationManager::SessionIdMap::Size() const {
    size_t total = 0;
    for (size_t i = 0; i < session_shard_count_; ++i) {
        total += session_shards_[i].size.load(std::memory_order_acquire);
    }
    return total;
}

bool WriteLocationManager::SessionIdMap::Empty() const {
    for (size_t i = 0; i < session_shard_count_; ++i) {
        if (session_shards_[i].size.load(std::memory_order_acquire) != 0) {
            return false;
        }
    }
    return true;
}

bool WriteLocationManager::SessionIdMap::IsLocationIndexEmpty() const {
    for (size_t i = 0; i < location_shard_count_; ++i) {
        std::lock_guard<std::mutex> lock(location_shards_[i].mux);
        if (!location_shards_[i].location_id_index.empty()) {
            return false;
        }
    }
    return true;
}

int64_t WriteLocationManager::SessionIdMap::DropByExpirePoint(int64_t cur_point) {
    std::vector<ExpireUnitPtr> prepare_to_expire_units;
    int64_t min_next_point = 0;
    for (size_t i = 0; i < session_shard_count_; ++i) {
        auto &shard = session_shards_[i];
        std::lock_guard<std::mutex> lock(shard.mux);
        for (auto it = shard.unit_map.begin(); (it != shard.unit_map.end()) && (it->first <= cur_point);) {
            shard.session_id_map_impl.erase(it->second->write_session_id);
            prepare_to_expire_units.push_back(std::move(it->second));
            it = shard.unit_map.erase(it);
        }
        shard.size.store(shard.unit_map.size(), std::memory_order_release);
        if (!shard.unit_map.empty() && (min_next_point == 0 || shard.unit_map.begin()->first < min_next_point)) {
            min_next_point = shard.unit_map.begin()->first;
        }
    }
    for (auto &unit : prepare_to_expire_units) {
        RemoveFromLocationIndex(unit->write_location_info.location_ids);
    }
    for (auto &unit : prepare_to_expire_units) {
        KVCM_LOG_DEBUG("Expiring write_session [%s]", unit->write_session_id.c_str());
        std::unique_ptr<WriteLocationInfo> write_location_info = std::make_unique<WriteLocationInfo>();
        *write_location_info = std::move(unit->write_location_info);
        unit->callback(std::move(write_location_info));
    }
    return min_next_point;
}

void WriteLocationManager::SessionIdMap::DropAll() {
    std::vector<ExpireUnitPtr> prepare_to_expire_units;
    for (size_t i = 0; i < session_shard_count_; ++i) {
        auto &shard = session_shards_[i];
        std::lock_guard<std::mutex> lock(shard.mux);
        for (auto it = shard.unit_map.begin(); it != shard.unit_map.end();) {
            shard.session_id_map_impl.erase(it->second->write_session_id);
            prepare_to_expire_units.push_back(std::move(it->second));
            it = shard.unit_map.erase(it);
        }
        shard.size.store(0, std::memory_order_release);
    }
    for (auto &unit : prepare_to_expire_units) {
        RemoveFromLocationIndex(unit->write_location_info.location_ids);
    }
    for (auto &unit : prepare_to_expire_units) {
        KVCM_LOG_DEBUG("Expiring write_session [%s]", unit->write_session_id.c_str());
        std::unique_ptr<WriteLocationInfo> write_location_info = std::make_unique<WriteLocationInfo>();
        *write_location_info = std::move(unit->write_location_info);
        unit->callback(std::move(write_location_info));
    }
}

void WriteLocationManager::SessionIdMap::Clear() {
    for (size_t i = 0; i < session_shard_count_; ++i) {
        auto &shard = session_shards_[i];
        std::lock_guard<std::mutex> lock(shard.mux);
        shard.unit_map.clear();
        shard.session_id_map_impl.clear();
        shard.size.store(0, std::memory_order_release);
    }
    for (size_t i = 0; i < location_shard_count_; ++i) {
        auto &shard = location_shards_[i];
        std::lock_guard<std::mutex> lock(shard.mux);
        shard.location_id_index.clear();
    }
}

bool WriteLocationManager::SessionIdMap::Put(ExpireUnitPtr unit, OnDuplicate on_duplicate) {
    // Register location IDs before publishing the session so any consumer that
    // takes the session is guaranteed to see refcount >= 1, and HasLocationId
    // conservatively protects in-flight writes.
    AddToLocationIndex(unit->write_location_info.location_ids);
    auto &shard = session_shards_[SessionShardIndex(unit->write_session_id)];
    ExpireUnitPtr replaced;
    {
        std::unique_lock lock(shard.mux);
        auto [session, inserted] = shard.session_id_map_impl.try_emplace(unit->write_session_id);
        if (!inserted) {
            if (on_duplicate == OnDuplicate::REJECT) {
                lock.unlock();
                RemoveFromLocationIndex(unit->write_location_info.location_ids);
                return false;
            }
            auto old = shard.unit_map.find(session->second);
            assert(old != shard.unit_map.end());
            replaced = std::move(old->second);
            shard.unit_map.erase(old);
        }
        while (shard.unit_map.find(unit->expire_point) != shard.unit_map.end()) {
            unit->expire_point++;
        }
        const int64_t expire_point = unit->expire_point;
        session->second = expire_point;
        shard.unit_map[expire_point] = std::move(unit);
        shard.size.store(shard.unit_map.size(), std::memory_order_release);
    }
    if (replaced) {
        RemoveFromLocationIndex(replaced->write_location_info.location_ids);
    }
    return true;
}

WriteLocationManager::TakeResult
WriteLocationManager::SessionIdMap::GetAndDeleteForFinish(const std::string &write_session_id,
                                                          const std::string &instance_id,
                                                          const BlockMask &success_block_mask,
                                                          std::optional<size_t> expected_checksum_count,
                                                          const std::vector<std::string> &location_spec_names,
                                                          WriteLocationInfo &location_info) {
    auto &shard = session_shards_[SessionShardIndex(write_session_id)];
    {
        std::lock_guard<std::mutex> lock(shard.mux);
        auto session_it = shard.session_id_map_impl.find(write_session_id);
        if (session_it == shard.session_id_map_impl.end()) {
            return TakeResult::NOT_FOUND;
        }
        auto unit_it = shard.unit_map.find(session_it->second);
        assert(unit_it != shard.unit_map.end());
        const auto &stored_info = unit_it->second->write_location_info;
        if (stored_info.instance_id != instance_id) {
            return TakeResult::INSTANCE_ID_MISMATCH;
        }
        if (!IsBlockMaskValid(success_block_mask, stored_info.keys.size())) {
            return TakeResult::BLOCK_MASK_MISMATCH;
        }
        if (expected_checksum_count.has_value() && stored_info.keys.size() != *expected_checksum_count) {
            return TakeResult::KEY_COUNT_MISMATCH;
        }
        for (const auto &location_spec_name : location_spec_names) {
            if (stored_info.location_spec_names.count(location_spec_name) == 0) {
                return TakeResult::SPEC_NAME_MISMATCH;
            }
        }
        location_info = std::move(unit_it->second->write_location_info);
        shard.unit_map.erase(unit_it);
        shard.session_id_map_impl.erase(session_it);
        shard.size.store(shard.unit_map.size(), std::memory_order_release);
    }
    RemoveFromLocationIndex(location_info.location_ids);
    return TakeResult::SUCCESS;
}

bool WriteLocationManager::SessionIdMap::GetAndDelete(const std::string &write_session_id,
                                                      WriteLocationInfo &location_info) {
    auto &shard = session_shards_[SessionShardIndex(write_session_id)];
    {
        std::lock_guard<std::mutex> lock(shard.mux);
        auto it_s = shard.session_id_map_impl.find(write_session_id);
        if (it_s == shard.session_id_map_impl.end()) {
            return false;
        }
        auto it_u = shard.unit_map.find(it_s->second);
        assert(it_u != shard.unit_map.end());
        location_info = std::move(it_u->second->write_location_info);
        shard.unit_map.erase(it_u);
        shard.session_id_map_impl.erase(it_s);
        shard.size.store(shard.unit_map.size(), std::memory_order_release);
    }
    RemoveFromLocationIndex(location_info.location_ids);
    return true;
}

WriteLocationManager::WriteLocationManager() : WriteLocationManager(Config{}) {}

WriteLocationManager::WriteLocationManager(const Config &config)
    : session_id_map_(SessionIdMap::NormalizeShardCount(config.session_shard_count),
                      SessionIdMap::NormalizeShardCount(config.location_shard_count)) {
    assert(config.IsValid());
    KVCM_LOG_DEBUG("WriteLocationManager constructed with session_shards=%zu, location_shards=%zu",
                   session_id_map_.session_shard_count(),
                   session_id_map_.location_shard_count());
}

bool WriteLocationManager::Configure(const Config &config) {
    std::lock_guard lifecycle(lifecycle_mutex_);
    if (!config.IsValid()) {
        KVCM_LOG_ERROR("Invalid WriteLocationManager shard config: session_shard_count=%zu location_shard_count=%zu "
                       "(allowed range: [1, %zu])",
                       config.session_shard_count,
                       config.location_shard_count,
                       kMaxShardCount);
        return false;
    }
    if (started_ || expire_thread_.joinable()) {
        KVCM_LOG_ERROR("Cannot configure WriteLocationManager after Start()");
        return false;
    }
    if (!session_id_map_.Empty() || !session_id_map_.IsLocationIndexEmpty()) {
        KVCM_LOG_ERROR("Cannot configure WriteLocationManager while sessions or location index entries are active");
        return false;
    }
    const size_t effective_session = SessionIdMap::NormalizeShardCount(config.session_shard_count);
    const size_t effective_location = SessionIdMap::NormalizeShardCount(config.location_shard_count);
    if (effective_session != session_id_map_.session_shard_count() ||
        effective_location != session_id_map_.location_shard_count()) {
        session_id_map_.Reset(effective_session, effective_location);
    }
    KVCM_LOG_INFO("WriteLocationManager configured with session_shard_count=%zu (configured=%zu), "
                  "location_shard_count=%zu (configured=%zu)",
                  session_id_map_.session_shard_count(),
                  config.session_shard_count,
                  session_id_map_.location_shard_count(),
                  config.location_shard_count);
    return true;
}

WriteLocationManager::~WriteLocationManager() { Stop(); }

void WriteLocationManager::Start() {
    std::lock_guard lifecycle(lifecycle_mutex_);
    if (expire_thread_.joinable()) {
        return;
    }
    stop_.store(false, std::memory_order_relaxed);
    started_ = true;
    expire_thread_ = std::thread([this]() { this->ExpireLoop(); });
}

void WriteLocationManager::Stop() {
    std::lock_guard lifecycle(lifecycle_mutex_);
    {
        std::lock_guard<std::mutex> lock(stop_mutex_);
        stop_.store(true, std::memory_order_relaxed);
    }
    stop_cond_.notify_all();

    if (expire_thread_.joinable()) {
        expire_thread_.join();
    }
}

void WriteLocationManager::DoCleanup() {
    KVCM_LOG_DEBUG("Cleaning up all write sessions");
    session_id_map_.DropAll();
}

void WriteLocationManager::ClearSessionsWithoutCallbacks() { session_id_map_.Clear(); }

bool WriteLocationManager::AdvanceWakeup(int64_t expire_point) {
    int64_t expected = next_wakeup_point_us_.load(std::memory_order_relaxed);
    while (expire_point < expected) {
        if (next_wakeup_point_us_.compare_exchange_weak(expected, expire_point, std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

bool WriteLocationManager::SetExpirationPaused(bool paused) {
    std::lock_guard lock(stop_mutex_);
    if (expiration_paused_ != paused) {
        expiration_paused_ = paused;
        stop_cond_.notify_all();
    }
    return !expiring_;
}

bool WriteLocationManager::DrainExpiration(std::chrono::milliseconds timeout) {
    std::unique_lock lock(stop_mutex_);
    if (!expiration_paused_) {
        expiration_paused_ = true;
        stop_cond_.notify_all();
    }
    if (timeout.count() < 0) {
        stop_cond_.wait(lock, [this] { return !expiring_; });
        return true;
    }
    return stop_cond_.wait_for(lock, timeout, [this] { return !expiring_; });
}

void WriteLocationManager::ExpireLoop() {
    KVCM_LOG_INFO("ExpireLoop started");
    std::unique_lock lock(stop_mutex_);
    while (!stop_.load(std::memory_order_relaxed)) {
        if (expiration_paused_) {
            stop_cond_.wait(lock, [this] { return stop_.load(std::memory_order_relaxed) || !expiration_paused_; });
            continue;
        }
        const int64_t wakeup = next_wakeup_point_us_.load(std::memory_order_relaxed);
        const int64_t sleep_us = std::max(kMinExpireLoopSleepTimeUs, wakeup - TimestampUtil::GetSteadyTimeUs());
        if (stop_cond_.wait_for(lock, std::chrono::microseconds(sleep_us), [this, wakeup] {
                return stop_.load(std::memory_order_relaxed) || expiration_paused_ ||
                       next_wakeup_point_us_.load(std::memory_order_relaxed) < wakeup;
            })) {
            continue;
        }
        expiring_ = true;
        lock.unlock();
        const int64_t cur_point = TimestampUtil::GetSteadyTimeUs();
        // Reset before scanning. A concurrent Put is either seen in its shard or
        // can advance this deadline even if the scan has already passed it.
        next_wakeup_point_us_.store(cur_point + kDefaultExpireLoopSleepTimeUs, std::memory_order_relaxed);
        if (int64_t next_point = session_id_map_.DropByExpirePoint(cur_point); next_point > 0) {
            AdvanceWakeup(next_point);
        }
        lock.lock();
        expiring_ = false;
        stop_cond_.notify_all();
    }
}

void WriteLocationManager::Put(const std::string &write_session_id,
                               std::vector<int64_t> &&keys,
                               std::vector<std::string> &&location_ids,
                               int64_t write_timeout_seconds,
                               CallBack callback) {
    Put(write_session_id, std::move(keys), std::move(location_ids), {}, write_timeout_seconds, std::move(callback));
}

void WriteLocationManager::Put(const std::string &write_session_id,
                               std::vector<int64_t> &&keys,
                               std::vector<std::string> &&location_ids,
                               std::unordered_set<std::string> &&location_spec_names,
                               int64_t write_timeout_seconds,
                               CallBack callback) {
    Put(write_session_id,
        {},
        std::move(keys),
        std::move(location_ids),
        std::move(location_spec_names),
        write_timeout_seconds,
        std::move(callback));
}

void WriteLocationManager::Put(const std::string &write_session_id,
                               std::string instance_id,
                               std::vector<int64_t> &&keys,
                               std::vector<std::string> &&location_ids,
                               std::unordered_set<std::string> &&location_spec_names,
                               int64_t write_timeout_seconds,
                               CallBack callback) {
    WriteLocationInfo info{
        std::move(instance_id), std::move(keys), std::move(location_ids), std::move(location_spec_names)};
    PutImpl(write_session_id, info, write_timeout_seconds, std::move(callback), OnDuplicate::REPLACE);
}

bool WriteLocationManager::TryPut(const std::string &write_session_id,
                                  WriteLocationInfo &info,
                                  int64_t write_timeout_seconds,
                                  CallBack callback) {
    return PutImpl(write_session_id, info, write_timeout_seconds, std::move(callback), OnDuplicate::REJECT);
}

bool WriteLocationManager::PutImpl(const std::string &write_session_id,
                                   WriteLocationInfo &info,
                                   int64_t write_timeout_seconds,
                                   CallBack callback,
                                   OnDuplicate on_duplicate) {
    KVCM_LOG_DEBUG("Putting session %s with %zu keys and %zu location_ids, timeout: %ld seconds",
                   write_session_id.c_str(),
                   info.keys.size(),
                   info.location_ids.size(),
                   write_timeout_seconds);

    ExpireUnitPtr unit_ptr = std::make_shared<ExpireUnit>();
    unit_ptr->write_session_id = write_session_id;
    unit_ptr->expire_point = TimestampUtil::GetSteadyTimeUs() + write_timeout_seconds * 1000 * 1000;
    unit_ptr->callback = std::move(callback);
    unit_ptr->write_location_info = std::move(info);
    if (!session_id_map_.Put(unit_ptr, on_duplicate)) {
        info = std::move(unit_ptr->write_location_info);
        return false;
    }
    if (AdvanceWakeup(unit_ptr->expire_point)) {
        // Synchronize with the transition from checking the predicate to waiting.
        std::lock_guard lock(stop_mutex_);
        stop_cond_.notify_one();
    }
    return true;
}

bool WriteLocationManager::GetAndDelete(const std::string &write_session_id, WriteLocationInfo &location_info) {
    return session_id_map_.GetAndDelete(write_session_id, location_info);
}

WriteLocationManager::TakeResult
WriteLocationManager::GetAndDeleteForFinish(const std::string &write_session_id,
                                            const std::string &instance_id,
                                            const BlockMask &success_block_mask,
                                            std::optional<size_t> expected_checksum_count,
                                            const std::vector<std::string> &location_spec_names,
                                            WriteLocationInfo &location_info) {
    return session_id_map_.GetAndDeleteForFinish(
        write_session_id, instance_id, success_block_mask, expected_checksum_count, location_spec_names, location_info);
}

bool WriteLocationManager::SessionIdMap::HasLocationId(const std::string &location_id) const {
    const auto &shard = location_shards_[LocationShardIndex(location_id)];
    std::lock_guard<std::mutex> lock(shard.mux);
    return shard.location_id_index.find(location_id) != shard.location_id_index.end();
}

bool WriteLocationManager::HasLocationId(const std::string &location_id) const {
    return session_id_map_.HasLocationId(location_id);
}

} // namespace kv_cache_manager
