#pragma once

#include <array>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "kv_cache_manager/manager/meta_searcher.h"

namespace kv_cache_manager {

// SERVING/WRITING deletes all compete in CAS because an earlier caller may
// abort. They register before CAS so GC cannot take over a fresh DELETING location.
// DELETING -> DELETING CAS can succeed more than once, so only a caller that
// finds no outstanding references may take over an already DELETING location.
class ActiveDeleteTracker {
    struct Slot {
        std::string id;
        uint32_t count = 0;
        bool occupied() const { return count != 0; }
    };
    struct Block {
        Slot first;
        // Keep slot addresses stable while a different replica is added or removed.
        std::vector<std::unique_ptr<Slot>> extra;

        Slot *Find(const std::string &id);
        Slot &Insert(const std::string &id);
        void Erase(Slot *slot);
    };
    using Blocks = std::unordered_map<int64_t, Block>;
    struct Shard {
        std::mutex mutex;
        std::unordered_map<std::string, Blocks> instances;
    };
    static constexpr size_t kShards = 64;
    static size_t ShardIndex(const std::string &instance, int64_t key);
    std::array<Shard, kShards> shards_;

public:
    bool Active(const std::string &instance, int64_t key, const std::string &id);
    // Only used after RemoveInstance has detached the indexer.
    bool HasActiveDeletes(const std::string &instance);

    class Lease {
    public:
        Lease(ActiveDeleteTracker &tracker, const std::string &instance);
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        ~Lease();

        // Filter occupied replay slots before CAS, preserving the parallel batch shape.
        size_t Acquire(KeyVector &keys,
                       std::vector<std::vector<MetaSearcher::LocationCASTask>> &tasks,
                       std::vector<const CacheLocationMap *> *snapshots = nullptr);
        // Keep only the locations whose CAS succeeded.
        void RetainSuccessful(const std::vector<std::vector<ErrorCode>> &results);

    private:
        struct Row {
            int64_t key;
            size_t index;
            size_t first;
            size_t count;
            size_t next;
        };
        static constexpr size_t kEnd = SIZE_MAX;
        // Link rows by shard so each phase locks each occupied shard once.
        template <class F>
        void VisitShards(F visit);
        void Release(const std::vector<std::vector<ErrorCode>> *keep);
        ActiveDeleteTracker &tracker_;
        std::string instance_;
        std::array<size_t, kShards> heads_;
        std::vector<Row> rows_;
        std::vector<Slot *> refs_;
    };
};

} // namespace kv_cache_manager
