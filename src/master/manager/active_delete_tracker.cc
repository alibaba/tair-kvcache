#include "src/master/manager/active_delete_tracker.h"

#include <algorithm>

namespace kv_cache_manager {

size_t ActiveDeleteTracker::ShardIndex(const std::string &instance, int64_t key) {
    // Mix high bits too: block keys can have aligned low bits.
    uint64_t hash = static_cast<uint64_t>(key) ^ std::hash<std::string>{}(instance);
    hash = (hash ^ (hash >> 33)) * 0xff51afd7ed558ccdULL;
    return (hash ^ (hash >> 33)) & (kShards - 1);
}

ActiveDeleteTracker::Slot *ActiveDeleteTracker::Block::Find(const std::string &id) {
    if (first.id == id && first.occupied()) {
        return &first;
    }
    for (auto &slot : extra) {
        if (slot->id == id) {
            return slot.get();
        }
    }
    return nullptr;
}

ActiveDeleteTracker::Slot &ActiveDeleteTracker::Block::Insert(const std::string &id) {
    auto &slot = first.occupied() ? *extra.emplace_back(std::make_unique<Slot>()) : first;
    slot.id = id;
    return slot;
}

void ActiveDeleteTracker::Block::Erase(Slot *slot) {
    if (slot == &first) {
        first.id.clear();
    } else {
        extra.erase(std::find_if(extra.begin(), extra.end(), [slot](const auto &p) { return p.get() == slot; }));
    }
}

bool ActiveDeleteTracker::Active(const std::string &instance, int64_t key, const std::string &id) {
    auto &shard = shards_[ShardIndex(instance, key)];
    std::lock_guard<std::mutex> lock(shard.mutex);
    const auto it = shard.instances.find(instance);
    if (it == shard.instances.end()) {
        return false;
    }
    const auto block = it->second.find(key);
    return block != it->second.end() && block->second.Find(id);
}

bool ActiveDeleteTracker::HasActiveDeletes(const std::string &instance) {
    for (auto &shard : shards_) {
        std::lock_guard<std::mutex> lock(shard.mutex);
        if (shard.instances.count(instance)) {
            return true;
        }
    }
    return false;
}

ActiveDeleteTracker::Lease::Lease(ActiveDeleteTracker &tracker, const std::string &instance)
    : tracker_(tracker), instance_(instance) {
    heads_.fill(kEnd);
}

ActiveDeleteTracker::Lease::~Lease() { Release(nullptr); }

template <class F>
void ActiveDeleteTracker::Lease::VisitShards(F visit) {
    for (size_t i = 0; i < heads_.size(); ++i) {
        if (heads_[i] == kEnd) {
            continue;
        }
        auto &shard = tracker_.shards_[i];
        std::lock_guard<std::mutex> lock(shard.mutex);
        auto &blocks = shard.instances[instance_];
        bool retained = false;
        for (size_t j = heads_[i]; j != kEnd; j = rows_[j].next) {
            visit(blocks, rows_[j]);
            retained |= rows_[j].count != 0;
        }
        if (blocks.empty()) {
            shard.instances.erase(instance_);
        }
        if (!retained) {
            heads_[i] = kEnd;
        }
    }
}

size_t ActiveDeleteTracker::Lease::Acquire(KeyVector &keys,
                                           std::vector<std::vector<MetaSearcher::LocationCASTask>> &tasks,
                                           std::vector<const CacheLocationMap *> *snapshots) {
    size_t total = 0;
    rows_.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        auto &head = heads_[ShardIndex(instance_, keys[i])];
        rows_.push_back({keys[i], i, total, 0, head});
        head = i;
        total += tasks[i].size();
    }
    refs_.resize(total);
    size_t conflicts = 0;
    VisitShards([&](Blocks &blocks, Row &row) {
        auto &candidates = tasks[row.index];
        if (candidates.empty()) {
            return;
        }
        auto &block = blocks[row.key];
        for (size_t j = 0; j < candidates.size(); ++j) {
            auto &task = candidates[j];
            const bool preparing = task.old_status != CLS_DELETING;
            auto *slot = block.Find(task.location_id);
            if (slot && !preparing) {
                ++conflicts;
                continue;
            }
            if (!slot) {
                slot = &block.Insert(task.location_id);
            }
            if (preparing) {
                ++slot->preparing_count;
            } else {
                ++slot->deleting_count;
            }
            if (row.count != j) {
                candidates[row.count] = std::move(task);
            }
            refs_[row.first + row.count++] = {slot, preparing};
        }
        candidates.resize(row.count);
    });
    if (conflicts) {
        size_t out = 0;
        for (auto &row : rows_) {
            if (!row.count) {
                continue;
            }
            if (out != row.index) {
                keys[out] = row.key;
                tasks[out] = std::move(tasks[row.index]);
                if (snapshots) {
                    (*snapshots)[out] = (*snapshots)[row.index];
                }
            }
            row.index = out++;
        }
        keys.resize(out);
        tasks.resize(out);
        if (snapshots) {
            snapshots->resize(out);
        }
    }
    return conflicts;
}

void ActiveDeleteTracker::Lease::RetainSuccessful(const std::vector<std::vector<ErrorCode>> &results) {
    Release(&results);
    size_t index = 0;
    for (auto &row : rows_) {
        if (row.count) {
            row.index = index++;
        }
    }
}

void ActiveDeleteTracker::Lease::Release(const std::vector<std::vector<ErrorCode>> *keep) {
    VisitShards([&](Blocks &blocks, Row &row) {
        size_t retained = 0;
        for (size_t j = 0; j < row.count; ++j) {
            const auto ref = refs_[row.first + j];
            auto &slot = *ref.slot;
            if (ref.preparing) {
                --slot.preparing_count;
            }
            if (keep && (*keep)[row.index][j] == EC_OK) {
                // Promote the winner without exposing an idle slot to concurrent GC.
                if (ref.preparing) {
                    ++slot.deleting_count;
                }
                refs_[row.first + retained++] = {ref.slot, false};
                continue;
            }
            if (!ref.preparing) {
                --slot.deleting_count;
            }
            if (!slot.occupied()) {
                const auto it = blocks.find(row.key);
                it->second.Erase(ref.slot);
                if (!it->second.first.occupied() && it->second.extra.empty()) {
                    blocks.erase(it);
                }
            }
        }
        row.count = retained;
    });
}

} // namespace kv_cache_manager
