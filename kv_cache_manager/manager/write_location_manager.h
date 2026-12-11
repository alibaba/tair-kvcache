#pragma once

#include <array>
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

#include "kv_cache_manager/manager/cache_location_view.h"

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
    // Validates every caller-controlled FinishWrite dimension under the same
    // lock that consumes the session. Any mismatch remains retryable.
    TakeResult GetAndDeleteForFinish(const std::string &write_session_id,
                                     const std::string &instance_id,
                                     const BlockMask &success_block_mask,
                                     std::optional<size_t> expected_checksum_count,
                                     const std::vector<std::string> &location_spec_names,
                                     WriteLocationInfo &location_info);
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
                                         WriteLocationInfo &location_info);
        bool HasLocationId(const std::string &location_id) const;

    private:
        static constexpr size_t kSessionShardCount = 64;
        static constexpr size_t kLocationShardCount = 256;

        struct alignas(64) SessionShard {
            mutable std::mutex mux;
            std::unordered_map<std::string, int64_t> session_id_map_impl;
            std::map<int64_t, ExpireUnitPtr> unit_map;
        };

        struct alignas(64) LocationShard {
            mutable std::mutex mux;
            std::unordered_map<std::string, std::size_t> location_id_index;
        };

        static size_t SessionShardIndex(const std::string &write_session_id) noexcept {
            return std::hash<std::string>{}(write_session_id) & (kSessionShardCount - 1);
        }

        static size_t LocationShardIndex(const std::string &location_id) noexcept {
            return std::hash<std::string>{}(location_id) & (kLocationShardCount - 1);
        }

        void AddToLocationIndex(const std::vector<std::string> &location_ids);
        void RemoveFromLocationIndex(const std::vector<std::string> &location_ids);

        std::array<SessionShard, kSessionShardCount> session_shards_;
        std::array<LocationShard, kLocationShardCount> location_shards_;
        std::atomic<size_t> total_size_{0};
    };

    SessionIdMap session_id_map_;
    std::thread expire_thread_;
    std::atomic_bool stop_ = false;
    std::atomic_int64_t next_sleep_time_us_;
    std::mutex stop_mutex_;
    std::condition_variable stop_cond_;
};

} // namespace kv_cache_manager
