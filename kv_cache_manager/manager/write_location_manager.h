#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "kv_cache_manager/manager/cache_location_view.h"

namespace kv_cache_manager {

struct SubBlockBindingInfo {
    int64_t main_block_key{0};
    int32_t sub_block_len{0};
    int64_t sub_block_key{0};
};

class WriteLocationManager {
public:
    static constexpr size_t kDefaultSessionShardCount = 128;
    static constexpr size_t kDefaultLocationShardCount = 512;
    static constexpr size_t kMaxShardCount = 4096;

    // Shard counts in [1, kMaxShardCount]; non-power-of-2 values are rounded up
    // to the next power of 2 internally for bitmask indexing.
    struct Config {
        size_t session_shard_count = kDefaultSessionShardCount;
        size_t location_shard_count = kDefaultLocationShardCount;

        bool IsValid() const noexcept {
            return session_shard_count >= 1 && session_shard_count <= kMaxShardCount && location_shard_count >= 1 &&
                   location_shard_count <= kMaxShardCount;
        }
    };

    WriteLocationManager();
    explicit WriteLocationManager(const Config &config);
    ~WriteLocationManager();
    // Must be called on a single thread before Start() and before any
    // concurrent Put/GetAndDelete/HasLocationId access.
    bool Configure(const Config &config);
    size_t session_shard_count() const noexcept { return session_id_map_.session_shard_count(); }
    size_t location_shard_count() const noexcept { return session_id_map_.location_shard_count(); }

    struct WriteLocationInfo {
        std::string instance_id;
        std::vector<int64_t> keys;
        enum class WriteKeyOrigin : uint8_t {
            Other = 0,
            Prefill = 1,
            Decode = 2,
        };
        struct WriteKeyMetricInfo {
            uint64_t bytes{0};
            WriteKeyOrigin origin{WriteKeyOrigin::Other};
            bool is_sub_block{false};
        };
        std::vector<WriteKeyMetricInfo> key_metrics;
        std::vector<std::string> location_ids;
        std::unordered_set<std::string> location_spec_names;
        std::vector<SubBlockBindingInfo> sub_block_bindings;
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
             std::string instance_id,
             std::vector<int64_t> &&keys,
             std::vector<std::string> &&location_ids,
             std::unordered_set<std::string> &&location_spec_names,
             std::vector<SubBlockBindingInfo> &&sub_block_bindings,
             int64_t write_timeout_seconds,
             CallBack callback);
    void Put(const std::string &write_session_id,
             std::string instance_id,
             std::vector<int64_t> &&keys,
             std::vector<std::string> &&location_ids,
             std::unordered_set<std::string> &&location_spec_names,
             std::vector<SubBlockBindingInfo> &&sub_block_bindings,
             std::vector<WriteLocationInfo::WriteKeyMetricInfo> &&key_metrics,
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
    // Approximate count under concurrency (lock-free sum across session shards);
    // intended for observability/metrics rather than synchronization decisions.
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
        static size_t NormalizeShardCount(size_t count) noexcept {
            if (count <= 1) {
                return 1;
            }
            if (count >= kMaxShardCount) {
                return kMaxShardCount;
            }
            size_t power = 1;
            while (power < count) {
                power <<= 1;
            }
            return power;
        }

        explicit SessionIdMap(size_t session_shard_count = kDefaultSessionShardCount,
                              size_t location_shard_count = kDefaultLocationShardCount);
        // Expects already-normalized power-of-2 shard counts in [1, kMaxShardCount].
        void Reset(size_t session_shard_count, size_t location_shard_count);
        size_t session_shard_count() const noexcept { return session_shard_count_; }
        size_t location_shard_count() const noexcept { return location_shard_count_; }
        size_t Size() const;
        bool Empty() const;
        bool IsLocationIndexEmpty() const;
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
        struct alignas(64) SessionShard {
            mutable std::mutex mux;
            std::unordered_map<std::string, int64_t> session_id_map_impl;
            std::map<int64_t, ExpireUnitPtr> unit_map;
            // Updated only under mux with release store; read lock-free by Size()/Empty().
            // Fits in the existing 64B alignment padding with zero extra memory.
            std::atomic<size_t> size{0};
        };

        struct alignas(64) LocationShard {
            mutable std::mutex mux;
            // inverted index to enable O(1) HasLocationId lookups:
            // location_id -> refcount (number of sessions referencing it)
            std::unordered_map<std::string, std::size_t> location_id_index;
        };

        static size_t MixHash(size_t h) noexcept { return h ^ (h >> 32); }

        size_t SessionShardIndex(const std::string &write_session_id) const noexcept {
            return MixHash(std::hash<std::string>{}(write_session_id)) & session_shard_mask_;
        }

        size_t LocationShardIndex(const std::string &location_id) const noexcept {
            return MixHash(std::hash<std::string>{}(location_id)) & location_shard_mask_;
        }

        void AddToLocationIndex(const std::vector<std::string> &location_ids);
        void RemoveFromLocationIndex(const std::vector<std::string> &location_ids);

        size_t session_shard_count_ = 0;
        size_t session_shard_mask_ = 0;
        size_t location_shard_count_ = 0;
        size_t location_shard_mask_ = 0;
        std::unique_ptr<SessionShard[]> session_shards_;
        std::unique_ptr<LocationShard[]> location_shards_;
    };

    SessionIdMap session_id_map_;
    std::thread expire_thread_;
    bool started_ = false;
    std::atomic_bool stop_ = false;
    alignas(64) std::atomic_int64_t next_sleep_time_us_;
    std::mutex stop_mutex_;
    std::condition_variable stop_cond_;
};

} // namespace kv_cache_manager
