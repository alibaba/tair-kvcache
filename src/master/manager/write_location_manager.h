#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "src/master/manager/cache_location_view.h"

namespace kv_cache_manager {

class WriteLocationManager {
public:
    WriteLocationManager();
    ~WriteLocationManager();
    struct WriteLocationInfo {
        std::string instance_id;
        std::vector<int64_t> keys;
        std::vector<std::string> location_ids;
        std::unordered_set<std::string> location_spec_names;
    };
    enum class TakeResult {
        SUCCESS,
        NOT_FOUND,
        INSTANCE_ID_MISMATCH,
        BLOCK_MASK_MISMATCH,
        KEY_COUNT_MISMATCH,
        SPEC_NAME_MISMATCH,
        ALREADY_PARTIALLY_FINISHED,
    };
    using CallBack = std::function<void(std::unique_ptr<WriteLocationInfo>)>;
    void Start();
    void Stop();
    void DoCleanup();
    void Put(const std::string &write_session_id,
             std::vector<int64_t> &&keys,
             std::vector<std::string> &&location_ids,
             int64_t write_timeout_seconds,
             CallBack callback);
    void Put(const std::string &write_session_id,
             std::string instance_id,
             std::vector<int64_t> &&keys,
             std::vector<std::string> &&location_ids,
             std::unordered_set<std::string> &&location_spec_names,
             int64_t write_timeout_seconds,
             CallBack callback);
    void Put(const std::string &write_session_id,
             std::vector<int64_t> &&keys,
             std::vector<std::string> &&location_ids,
             std::unordered_set<std::string> &&location_spec_names,
             int64_t write_timeout_seconds,
             CallBack callback);
    bool GetAndDelete(const std::string &write_session_id, WriteLocationInfo &location_info);
    // Validates and consumes a write session under one lock. When a retention
    // mask is supplied, the retained locations stay protected until the original
    // expiry. The returned info still uses the original allocation order.
    TakeResult GetAndDeleteForFinish(const std::string &write_session_id,
                                     const std::string &instance_id,
                                     const BlockMask &success_block_mask,
                                     std::optional<size_t> expected_checksum_count,
                                     const std::vector<std::string> &location_spec_names,
                                     WriteLocationInfo &location_info,
                                     const BlockMaskVector *retained_blocks = nullptr);
    bool HasLocationId(const std::string &location_id) const;
    size_t ExpireSize() const { return session_id_map_.Size(); }

private:
    void ExpireLoop();
    void StoreMinNextSleepTimeUs(int64_t next_sleep_time_us);
    struct ExpireUnit {
        int64_t expire_point;
        std::string write_session_id;
        CallBack callback;
        WriteLocationInfo write_location_info;
        bool partially_finished = false;
    };
    using ExpireUnitPtr = std::shared_ptr<ExpireUnit>;

    class SessionIdMap {
    public:
        size_t Size() const;
        bool Empty() const;
        int64_t DropByExpirePoint(int64_t cur_point); // drop by cur_point, return next expire_point
        void DropAll();
        void Put(ExpireUnitPtr unit);
        bool GetAndDelete(const std::string &write_session_id, WriteLocationInfo &location_info);
        TakeResult GetAndDeleteForFinish(const std::string &write_session_id,
                                         const std::string &instance_id,
                                         const BlockMask &success_block_mask,
                                         std::optional<size_t> expected_checksum_count,
                                         const std::vector<std::string> &location_spec_names,
                                         WriteLocationInfo &location_info,
                                         const BlockMaskVector *retained_blocks);
        bool HasLocationId(const std::string &location_id) const;

    private:
        void AddToLocationIndexUnsafe(const std::vector<std::string> &location_ids);
        void RemoveFromLocationIndexUnsafe(const std::vector<std::string> &location_ids);

        mutable std::mutex mux_;
        std::unordered_map<std::string, int64_t> session_id_map_impl_;
        std::map<int64_t, ExpireUnitPtr> unit_map_;

        // inverted index to enable O(1) HasLocationId lookups:
        // location_id -> refcount (number of sessions referencing it)
        std::unordered_map<std::string, std::size_t> location_id_index_;
    };

    SessionIdMap session_id_map_;
    std::thread expire_thread_;
    std::atomic_bool stop_ = false;
    std::atomic_int64_t next_sleep_time_us_;
    std::mutex stop_mutex_;
    std::condition_variable stop_cond_;
};

} // namespace kv_cache_manager
