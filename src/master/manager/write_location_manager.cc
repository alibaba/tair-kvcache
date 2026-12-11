#include "src/master/manager/write_location_manager.h"

#include "src/master/common/logger.h"
#include "src/master/common/timestamp_util.h"
namespace kv_cache_manager {

namespace {
constexpr int kDefaultExpireLoopSleepTimeUs = 5 * 1000 * 1000; // us
};

// caller must hold mux_
void WriteLocationManager::SessionIdMap::AddToLocationIndexUnsafe(const std::vector<std::string> &location_ids) {
    for (const auto &id : location_ids) {
        ++location_id_index_[id];
    }
}

// caller must hold mux_
void WriteLocationManager::SessionIdMap::RemoveFromLocationIndexUnsafe(const std::vector<std::string> &location_ids) {
    for (const auto &id : location_ids) {
        if (auto it = location_id_index_.find(id); it != location_id_index_.end() && --it->second == 0) {
            location_id_index_.erase(it);
        }
    }
}

size_t WriteLocationManager::SessionIdMap::Size() const {
    std::unique_lock lock(mux_);
    return unit_map_.size();
}

bool WriteLocationManager::SessionIdMap::Empty() const {
    std::unique_lock lock(mux_);
    return unit_map_.empty();
}

int64_t WriteLocationManager::SessionIdMap::DropByExpirePoint(int64_t cur_point) {
    std::vector<ExpireUnitPtr> prepare_to_expire_units;
    {
        std::unique_lock lock(mux_);
        for (auto it = unit_map_.begin(); (it != unit_map_.end()) && (it->first <= cur_point);) {
            RemoveFromLocationIndexUnsafe(it->second->write_location_info.location_ids);
            session_id_map_impl_.erase(it->second->write_session_id);
            prepare_to_expire_units.push_back(it->second);
            it = unit_map_.erase(it);
        }
        if (prepare_to_expire_units.empty()) {
            return 0;
        }
    }
    for (auto &unit : prepare_to_expire_units) {
        KVCM_LOG_DEBUG("Expiring write_session [%s]", unit->write_session_id.c_str());
        std::unique_ptr<WriteLocationInfo> write_location_info = std::make_unique<WriteLocationInfo>();
        *write_location_info = std::move(unit->write_location_info);
        unit->callback(std::move(write_location_info));
    }
    {
        std::unique_lock lock(mux_);
        if (unit_map_.empty()) {
            return 0;
        }
        return unit_map_.begin()->first;
    }
}

void WriteLocationManager::SessionIdMap::DropAll() {
    std::vector<ExpireUnitPtr> prepare_to_expire_units;
    {
        std::unique_lock lock(mux_);
        for (auto it = unit_map_.begin(); it != unit_map_.end();) {
            session_id_map_impl_.erase(it->second->write_session_id);
            prepare_to_expire_units.push_back(it->second);
            it = unit_map_.erase(it);
        }
        location_id_index_.clear();
    }
    for (auto &unit : prepare_to_expire_units) {
        KVCM_LOG_DEBUG("Expiring write_session [%s]", unit->write_session_id.c_str());
        std::unique_ptr<WriteLocationInfo> write_location_info = std::make_unique<WriteLocationInfo>();
        *write_location_info = std::move(unit->write_location_info);
        unit->callback(std::move(write_location_info));
    }
}

void WriteLocationManager::SessionIdMap::Put(ExpireUnitPtr unit) {
    std::unique_lock lock(mux_);
    while (unit_map_.find(unit->expire_point) != unit_map_.end()) {
        unit->expire_point++;
    }
    AddToLocationIndexUnsafe(unit->write_location_info.location_ids);
    unit_map_[unit->expire_point] = unit;
    session_id_map_impl_[unit->write_session_id] = unit->expire_point;
}

WriteLocationManager::TakeResult
WriteLocationManager::SessionIdMap::GetAndDeleteForFinish(const std::string &write_session_id,
                                                          const std::string &instance_id,
                                                          const BlockMask &success_block_mask,
                                                          std::optional<size_t> expected_checksum_count,
                                                          const std::vector<std::string> &location_spec_names,
                                                          WriteLocationInfo &location_info,
                                                          const BlockMaskVector *retained_blocks) {
    std::unique_lock lock(mux_);
    auto session_it = session_id_map_impl_.find(write_session_id);
    if (session_it == session_id_map_impl_.end()) {
        return TakeResult::NOT_FOUND;
    }
    auto unit_it = unit_map_.find(session_it->second);
    assert(unit_it != unit_map_.end());
    auto &unit = *unit_it->second;
    auto &stored_info = unit.write_location_info;
    if (stored_info.instance_id != instance_id) {
        return TakeResult::INSTANCE_ID_MISMATCH;
    }
    if (unit.partially_finished) {
        return TakeResult::ALREADY_PARTIALLY_FINISHED;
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
    if (retained_blocks != nullptr) {
        if (retained_blocks->size() != stored_info.keys.size()) {
            return TakeResult::BLOCK_MASK_MISMATCH;
        }
        WriteLocationInfo retained_info;
        retained_info.instance_id = stored_info.instance_id;
        retained_info.location_spec_names = stored_info.location_spec_names;
        std::vector<std::string> settled_location_ids;
        for (size_t index = 0; index < retained_blocks->size(); ++index) {
            if (!(*retained_blocks)[index]) {
                settled_location_ids.push_back(stored_info.location_ids[index]);
                continue;
            }
            if (IsIndexInMaskRange(success_block_mask, index)) {
                return TakeResult::BLOCK_MASK_MISMATCH;
            }
            retained_info.keys.push_back(stored_info.keys[index]);
            retained_info.location_ids.push_back(stored_info.location_ids[index]);
        }
        if (retained_info.keys.empty() || settled_location_ids.empty()) {
            return TakeResult::BLOCK_MASK_MISMATCH;
        }
        RemoveFromLocationIndexUnsafe(settled_location_ids);
        location_info = std::move(stored_info);
        stored_info = std::move(retained_info);
        unit.partially_finished = true;
        return TakeResult::SUCCESS;
    }
    RemoveFromLocationIndexUnsafe(stored_info.location_ids);
    location_info = std::move(stored_info);
    unit_map_.erase(unit_it);
    session_id_map_impl_.erase(session_it);
    return TakeResult::SUCCESS;
}

bool WriteLocationManager::SessionIdMap::GetAndDelete(const std::string &write_session_id,
                                                      WriteLocationInfo &location_info) {
    std::unique_lock lock(mux_);
    auto it_s = session_id_map_impl_.find(write_session_id);
    if (it_s == session_id_map_impl_.end()) {
        return false;
    }
    auto it_u = unit_map_.find(it_s->second);
    assert(it_u != unit_map_.end());
    if (it_u->second->partially_finished) {
        return false;
    }
    RemoveFromLocationIndexUnsafe(it_u->second->write_location_info.location_ids);
    location_info = std::move(it_u->second->write_location_info);
    unit_map_.erase(it_u);
    session_id_map_impl_.erase(it_s);
    return true;
}

WriteLocationManager::WriteLocationManager() {
    next_sleep_time_us_.store(kDefaultExpireLoopSleepTimeUs, std::memory_order_relaxed);
    KVCM_LOG_DEBUG("WriteLocationManager constructed");
}

WriteLocationManager::~WriteLocationManager() { Stop(); }

void WriteLocationManager::Start() {
    expire_thread_ = std::thread([this]() { this->ExpireLoop(); });
}

void WriteLocationManager::Stop() {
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
    next_sleep_time_us_.store(kDefaultExpireLoopSleepTimeUs, std::memory_order_relaxed);
}

void WriteLocationManager::StoreMinNextSleepTimeUs(int64_t next_sleep_time_us) {
    int64_t expected = next_sleep_time_us_.load(std::memory_order_relaxed);
    int64_t desired = std::min(expected, next_sleep_time_us);
    while (!next_sleep_time_us_.compare_exchange_weak(expected, desired, std::memory_order_relaxed)) {
        desired = std::min(expected, desired);
    }
}

void WriteLocationManager::ExpireLoop() {
    KVCM_LOG_INFO("ExpireLoop started");
    while (!stop_.load(std::memory_order_relaxed)) {
        ExpireUnitPtr unit_ptr_to_expire;
        {
            {
                std::unique_lock lock(stop_mutex_);
                stop_cond_.wait_for(lock, std::chrono::microseconds(next_sleep_time_us_), [this]() {
                    return stop_.load(std::memory_order_relaxed);
                });
            }

            if (session_id_map_.Empty()) {
                KVCM_INTERVAL_LOG_DEBUG(100, "expire queue empty");
                continue;
            }
            int64_t cur_point = TimestampUtil::GetSteadyTimeUs();
            if (int64_t next_point = session_id_map_.DropByExpirePoint(cur_point); next_point > 0) {
                StoreMinNextSleepTimeUs(next_point - cur_point);
            } else {
                next_sleep_time_us_.store(kDefaultExpireLoopSleepTimeUs, std::memory_order_relaxed);
            }
        }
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
    KVCM_LOG_DEBUG("Putting session %s with %zu keys and %zu location_ids, timeout: %ld seconds",
                   write_session_id.c_str(),
                   keys.size(),
                   location_ids.size(),
                   write_timeout_seconds);

    ExpireUnitPtr unit_ptr = std::make_shared<ExpireUnit>();
    unit_ptr->write_session_id = write_session_id;
    unit_ptr->expire_point = TimestampUtil::GetSteadyTimeUs() + write_timeout_seconds * 1000 * 1000;
    unit_ptr->callback = std::move(callback);
    unit_ptr->write_location_info.instance_id = std::move(instance_id);
    unit_ptr->write_location_info.keys = std::move(keys);
    unit_ptr->write_location_info.location_ids = std::move(location_ids);
    unit_ptr->write_location_info.location_spec_names = std::move(location_spec_names);
    session_id_map_.Put(unit_ptr);
    StoreMinNextSleepTimeUs(write_timeout_seconds * 1000 * 1000);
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
                                            WriteLocationInfo &location_info,
                                            const BlockMaskVector *retained_blocks) {
    return session_id_map_.GetAndDeleteForFinish(
        write_session_id, instance_id, success_block_mask, expected_checksum_count, location_spec_names, location_info,
        retained_blocks);
}

bool WriteLocationManager::SessionIdMap::HasLocationId(const std::string &location_id) const {
    std::unique_lock lock(mux_);
    return location_id_index_.find(location_id) != location_id_index_.end();
}

bool WriteLocationManager::HasLocationId(const std::string &location_id) const {
    return session_id_map_.HasLocationId(location_id);
}

} // namespace kv_cache_manager
