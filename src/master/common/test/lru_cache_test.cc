//  Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).

#include <memory>
#include <string>
#include <vector>

#include "src/master/common/cache/lru_cache.h"
#include "src/master/common/unittest.h"

namespace kv_cache_manager {

class LRUCacheTest : public TESTBASE {
public:
    LRUCacheTest() = default;
    ~LRUCacheTest() override { DeleteCache(); }

    void DeleteCache() {
        if (cache_ != nullptr) {
            cache_->~LRUCacheShard();
            port::cacheline_aligned_free(cache_);
            cache_ = nullptr;
        }
    }

    void NewCache(size_t capacity,
                  double high_pri_pool_ratio = 0.0,
                  double low_pri_pool_ratio = 1.0,
                  bool use_adaptive_mutex = kDefaultToAdaptiveMutex) {
        DeleteCache();
        cache_ = static_cast<LRUCacheShard *>(port::cacheline_aligned_alloc(sizeof(LRUCacheShard)));
        new (cache_) LRUCacheShard(capacity,
                                   /*strict_capacity_limit=*/false,
                                   /*no_evict_on_insert=*/false,
                                   high_pri_pool_ratio,
                                   low_pri_pool_ratio,
                                   use_adaptive_mutex,
                                   kDontChargeCacheMetadata,
                                   /*max_upper_hash_bits=*/24,
                                   /*allocator*/ nullptr,
                                   &eviction_callback_);
    }

    void Insert(const std::string &key, Cache::Priority priority = Cache::Priority::LOW, size_t charge = 1) {
        ASSERT_EQ(EC_OK,
                  cache_->Insert(
                      key, 0 /*hash*/, nullptr /*value*/, &kNoopCacheItemHelper, charge, nullptr /*handle*/, priority));
    }

    void Insert(char key, Cache::Priority priority = Cache::Priority::LOW) { Insert(std::string(1, key), priority); }

    bool Lookup(const std::string &key) {
        auto handle = cache_->Lookup(key, 0 /*hash*/, nullptr, nullptr, Cache::Priority::LOW, nullptr);
        if (handle) {
            cache_->Release(handle, true /*useful*/, false /*erase*/);
            return true;
        }
        return false;
    }

    bool Lookup(char key) { return Lookup(std::string(1, key)); }

    void Erase(const std::string &key) { cache_->Erase(key, 0 /*hash*/); }

    std::vector<std::string> ScanNextOldest(size_t count) {
        std::vector<std::string> keys;
        cache_->ApplyToNextOldestEntries(
            count, [&keys](const std::string_view &key, Cache::ObjectPtr, size_t, const Cache::CacheItemHelper *) {
                keys.emplace_back(key);
            });
        return keys;
    }

    void ValidateLRUList(std::vector<std::string> keys,
                         size_t num_high_pri_pool_keys = 0,
                         size_t num_low_pri_pool_keys = 0,
                         size_t num_bottom_pri_pool_keys = 0) {
        LRUHandle *lru;
        LRUHandle *lru_low_pri;
        LRUHandle *lru_bottom_pri;
        cache_->TEST_GetLRUList(&lru, &lru_low_pri, &lru_bottom_pri);

        LRUHandle *iter = lru;

        bool in_low_pri_pool = false;
        bool in_high_pri_pool = false;

        size_t high_pri_pool_keys = 0;
        size_t low_pri_pool_keys = 0;
        size_t bottom_pri_pool_keys = 0;

        if (iter == lru_bottom_pri) {
            in_low_pri_pool = true;
            in_high_pri_pool = false;
        }
        if (iter == lru_low_pri) {
            in_low_pri_pool = false;
            in_high_pri_pool = true;
        }

        for (const auto &key : keys) {
            iter = iter->next;
            ASSERT_NE(lru, iter);
            ASSERT_EQ(key, std::string(iter->key()));
            ASSERT_EQ(in_high_pri_pool, iter->InHighPriPool());
            ASSERT_EQ(in_low_pri_pool, iter->InLowPriPool());
            if (in_high_pri_pool) {
                ASSERT_FALSE(iter->InLowPriPool());
                high_pri_pool_keys++;
            } else if (in_low_pri_pool) {
                ASSERT_FALSE(iter->InHighPriPool());
                low_pri_pool_keys++;
            } else {
                bottom_pri_pool_keys++;
            }
            if (iter == lru_bottom_pri) {
                ASSERT_FALSE(in_low_pri_pool);
                ASSERT_FALSE(in_high_pri_pool);
                in_low_pri_pool = true;
                in_high_pri_pool = false;
            }
            if (iter == lru_low_pri) {
                ASSERT_TRUE(in_low_pri_pool);
                ASSERT_FALSE(in_high_pri_pool);
                in_low_pri_pool = false;
                in_high_pri_pool = true;
            }
        }
        ASSERT_EQ(lru, iter->next);
        ASSERT_FALSE(in_low_pri_pool);
        ASSERT_TRUE(in_high_pri_pool);
        ASSERT_EQ(num_high_pri_pool_keys, high_pri_pool_keys);
        ASSERT_EQ(num_low_pri_pool_keys, low_pri_pool_keys);
        ASSERT_EQ(num_bottom_pri_pool_keys, bottom_pri_pool_keys);
    }

protected:
    LRUCacheShard *cache_ = nullptr;

private:
    Cache::EvictionCallback eviction_callback_;
};

namespace {

std::string FindKeyOnDifferentShard(LRUCache &cache, const std::string &first_key) {
    const uint32_t shard_mask = cache.GetNumShards() - 1;
    const uint32_t first_shard =
        LRUCacheShard::HashPieceForSharding(LRUCacheShard::ComputeHash(first_key, cache.GetHashSeed())) & shard_mask;
    for (size_t i = 1; i < 1000; ++i) {
        std::string candidate = "key_" + std::to_string(i);
        const uint32_t shard =
            LRUCacheShard::HashPieceForSharding(LRUCacheShard::ComputeHash(candidate, cache.GetHashSeed())) &
            shard_mask;
        if (shard != first_shard) {
            return candidate;
        }
    }
    return {};
}

} // namespace

TEST_F(LRUCacheTest, BasicLRU) {
    NewCache(5);
    for (char ch = 'a'; ch <= 'e'; ch++) {
        Insert(ch);
    }
    ValidateLRUList({"a", "b", "c", "d", "e"}, 0, 5);
    for (char ch = 'x'; ch <= 'z'; ch++) {
        Insert(ch);
    }
    ValidateLRUList({"d", "e", "x", "y", "z"}, 0, 5);
    ASSERT_FALSE(Lookup("b"));
    ValidateLRUList({"d", "e", "x", "y", "z"}, 0, 5);
    ASSERT_TRUE(Lookup("e"));
    ValidateLRUList({"d", "x", "y", "z", "e"}, 0, 5);
    ASSERT_TRUE(Lookup("z"));
    ValidateLRUList({"d", "x", "y", "e", "z"}, 0, 5);
    Erase("x");
    ValidateLRUList({"d", "y", "e", "z"}, 0, 4);
    ASSERT_TRUE(Lookup("d"));
    ValidateLRUList({"y", "e", "z", "d"}, 0, 4);
    Insert("u");
    ValidateLRUList({"y", "e", "z", "d", "u"}, 0, 5);
    Insert("v");
    ValidateLRUList({"e", "z", "d", "u", "v"}, 0, 5);
}

TEST_F(LRUCacheTest, OldestSamplingCursorAdvancesAndWrapsWithoutChangingLruOrder) {
    NewCache(5);
    for (char ch = 'a'; ch <= 'e'; ++ch) {
        Insert(ch);
    }

    EXPECT_EQ((std::vector<std::string>{"a", "b"}), ScanNextOldest(2));
    ValidateLRUList({"a", "b", "c", "d", "e"}, 0, 5);
    EXPECT_EQ((std::vector<std::string>{"c", "d"}), ScanNextOldest(2));
    EXPECT_EQ((std::vector<std::string>{"e", "a"}), ScanNextOldest(2));
    EXPECT_EQ((std::vector<std::string>{"b", "c"}), ScanNextOldest(2));
    EXPECT_EQ((std::vector<std::string>{"d", "e", "a", "b", "c"}), ScanNextOldest(10));
    ValidateLRUList({"a", "b", "c", "d", "e"}, 0, 5);
}

TEST_F(LRUCacheTest, OldestSamplingCursorAdvancesWhenNextEntryIsRemoved) {
    NewCache(5);
    for (char ch = 'a'; ch <= 'e'; ++ch) {
        Insert(ch);
    }

    EXPECT_EQ((std::vector<std::string>{"a"}), ScanNextOldest(1));
    Erase("b");
    EXPECT_EQ((std::vector<std::string>{"c", "d"}), ScanNextOldest(2));
    ValidateLRUList({"a", "c", "d", "e"}, 0, 4);
}

TEST_F(LRUCacheTest, BatchLookupAndReleasePreserveReferencesAndLruOrder) {
    NewCache(5);
    Insert("a");
    Insert("b");
    Insert("c");

    const std::string_view keys[] = {"c", "missing", "a", "c"};
    const uint32_t hashes[] = {0, 0, 0, 0};
    const size_t indices[] = {0, 1, 2, 3};
    Cache::Handle *handles[4] = {};
    cache_->LookupBatch(keys, hashes, indices, 4, handles);
    ASSERT_NE(nullptr, handles[0]);
    EXPECT_EQ(nullptr, handles[1]);
    ASSERT_NE(nullptr, handles[2]);
    EXPECT_EQ(handles[0], handles[3]);
    // Referenced entries are temporarily absent from the eviction list.
    ValidateLRUList({"b"}, 0, 1);

    cache_->ReleaseBatch(handles, indices, 4);
    // Release order is the request order. The duplicate c handle is inserted
    // only when its final reference is released.
    ValidateLRUList({"b", "a", "c"}, 0, 3);
}

TEST_F(LRUCacheTest, CanSampleUsageWhileReplacingAnEntryUnderTheShardLock) {
    NewCache(100);
    Insert("a", Cache::Priority::LOW, 20);
    // Tail changes run under mutex_. Only check the final charge after the replacement completes.
    size_t samples = 0;
    cache_->SetTailChangeCallback(0, [&](uint32_t, Cache::ObjectPtr) {
        EXPECT_LE(cache_->SampleUsage(), 20u + 30u);
        ++samples;
    });
    samples = 0; // Ignore the initial notification.
    Insert("a", Cache::Priority::LOW, 30);
    cache_->SetTailChangeCallback(0, nullptr);
    EXPECT_GT(samples, 0u);
    EXPECT_EQ(30u, cache_->SampleUsage());
    Erase("a");
    EXPECT_EQ(0u, cache_->SampleUsage());
}

TEST_F(LRUCacheTest, SampledUsageIncludesEvictionsEvenWhenAdmissionFails) {
    NewCache(10);
    cache_->SetStrictCapacityLimit(true);
    Insert("a", Cache::Priority::LOW, 5);
    LRUHandle *handle = nullptr;
    EXPECT_EQ(EC_NOSPC,
              cache_->Insert("b", 0, nullptr, &kNoopCacheItemHelper, 11, &handle, Cache::Priority::LOW));
    EXPECT_EQ(0u, cache_->SampleUsage());

    ASSERT_EQ(EC_OK,
              cache_->InsertIfAbsent("a", 0, nullptr, &kNoopCacheItemHelper, 5, nullptr, Cache::Priority::LOW));
    EXPECT_EQ(5u, cache_->SampleUsage());
    EXPECT_EQ(nullptr, cache_->CreateStandalone("b", 0, nullptr, &kNoopCacheItemHelper, 11, false));
    EXPECT_EQ(0u, cache_->SampleUsage());
}

TEST_F(LRUCacheTest, SampledUsageTracksPinnedAndEvictableCharges) {
    NewCache(100);
    auto *standalone = cache_->CreateStandalone("standalone", 0, nullptr, &kNoopCacheItemHelper, 10, false);
    ASSERT_NE(nullptr, standalone);
    EXPECT_EQ(10u, cache_->SampleUsage());
    EXPECT_TRUE(cache_->Release(standalone, true, false));
    EXPECT_EQ(0u, cache_->SampleUsage());

    LRUHandle *handle = nullptr;
    ASSERT_EQ(EC_OK, cache_->Insert("pinned", 0, nullptr, &kNoopCacheItemHelper, 10, &handle, Cache::Priority::LOW));
    ASSERT_NE(nullptr, handle);
    cache_->AdjustCharge(handle, 5);
    EXPECT_EQ(15u, cache_->SampleUsage());
    cache_->AdjustCharge(handle, -3);
    EXPECT_EQ(12u, cache_->SampleUsage());
    Insert("a", Cache::Priority::LOW, 30);
    Insert("b", Cache::Priority::LOW, 20);
    cache_->SetCapacity(40);
    EXPECT_EQ(32u, cache_->SampleUsage());
    cache_->EraseUnRefEntries();
    EXPECT_EQ(12u, cache_->SampleUsage());
    EXPECT_TRUE(cache_->Release(handle, true, true));
    EXPECT_EQ(0u, cache_->SampleUsage());
}

TEST_F(LRUCacheTest, BatchReleaseFreesEntryErasedWhilePinned) {
    NewCache(5);
    Insert("a");
    Insert("b");

    const std::string_view keys[] = {"a", "b"};
    const uint32_t hashes[] = {0, 0};
    const size_t indices[] = {0, 1};
    Cache::Handle *handles[2] = {};
    cache_->LookupBatch(keys, hashes, indices, 2, handles);
    ASSERT_NE(nullptr, handles[0]);
    ASSERT_NE(nullptr, handles[1]);
    cache_->Erase("a", 0);
    EXPECT_EQ(2u, cache_->SampleUsage());
    cache_->ReleaseBatch(handles, indices, 2);
    EXPECT_EQ(1u, cache_->SampleUsage());

    EXPECT_FALSE(Lookup("a"));
    EXPECT_TRUE(Lookup("b"));
    ValidateLRUList({"b"}, 0, 1);
}

TEST_F(LRUCacheTest, ApplyToEntryNoTouchKeepsUnpinnedPoolChargeConsistent) {
    NewCache(100, /* high_pri_pool_ratio */ 0.50, /* low_pri_pool_ratio */ 0.50);
    Insert("a", Cache::Priority::HIGH, 20);
    ASSERT_EQ(20u, cache_->GetUsage());
    ASSERT_EQ(0u, cache_->GetPinnedUsage());
    ValidateLRUList({"a"}, 1, 0, 0);

    ASSERT_TRUE(cache_->ApplyToEntryNoTouch(
        "a", 0, [](Cache::ObjectPtr, size_t, const Cache::CacheItemHelper *) { return -10; }));
    EXPECT_EQ(10u, cache_->GetUsage());
    EXPECT_EQ(10u, cache_->SampleUsage());
    EXPECT_EQ(0u, cache_->GetPinnedUsage());
    ValidateLRUList({"a"}, 1, 0, 0);

    ASSERT_TRUE(cache_->ApplyToEntryNoTouch(
        "a", 0, [](Cache::ObjectPtr, size_t, const Cache::CacheItemHelper *) { return 20; }));
    EXPECT_EQ(30u, cache_->GetUsage());
    EXPECT_EQ(30u, cache_->SampleUsage());
    EXPECT_EQ(0u, cache_->GetPinnedUsage());
    ValidateLRUList({"a"}, 1, 0, 0);

    // A later insertion exercises MaintainPoolSize and LRU_Remove using the
    // adjusted charge; stale pool counters would corrupt these transitions.
    Insert("b", Cache::Priority::HIGH, 30);
    EXPECT_EQ(60u, cache_->GetUsage());
    EXPECT_EQ(0u, cache_->GetPinnedUsage());
    ValidateLRUList({"a", "b"}, 1, 1, 0);
}

TEST(LRUCacheResizeTest, SharesFreeBytesAcrossLoadedAndEmptyShards) {
    LRUCacheOptions opts(200, 1, true, true, 0.0);
    opts.metadata_charge_policy = kDontChargeCacheMetadata;
    LRUCache cache(opts);
    const std::string hot = "hot";
    const auto cold = FindKeyOnDifferentShard(cache, hot);
    ASSERT_FALSE(cold.empty());
    ASSERT_EQ(EC_OK, cache.Insert(hot, nullptr, &kNoopCacheItemHelper, 80));
    cache.SetCapacityWithoutEviction(100);
    EXPECT_EQ(100u, cache.GetCapacity());
    EXPECT_EQ(80u, cache.GetUsage());
    EXPECT_TRUE(cache.Exists(hot));
    EXPECT_EQ(10u, cache.GetAvailableCapacity(hot));
    EXPECT_EQ(10u, cache.GetAvailableCapacity(cold));

    // The previously empty shard can use its entire share. Recompute from live usage on growth.
    ASSERT_EQ(EC_OK, cache.Insert(cold, nullptr, &kNoopCacheItemHelper, 10));
    ASSERT_TRUE(cache.Exists(cold));
    EXPECT_EQ(0u, cache.GetAvailableCapacity(cold));
    cache.SetCapacityWithoutEviction(151);
    const auto hot_free = cache.GetAvailableCapacity(hot);
    const auto cold_free = cache.GetAvailableCapacity(cold);
    EXPECT_EQ(61u, hot_free + cold_free);
    EXPECT_GE(hot_free, 30u);
    EXPECT_GE(cold_free, 30u);

    cache.SetCapacityWithoutEviction(90);
    EXPECT_EQ(0u, cache.GetAvailableCapacity(hot));
    EXPECT_EQ(0u, cache.GetAvailableCapacity(cold));
    Cache::Handle *handle = nullptr;
    EXPECT_EQ(EC_NOSPC, cache.Insert("new", nullptr, &kNoopCacheItemHelper, 1, &handle));
    EXPECT_EQ(nullptr, handle);
    EXPECT_TRUE(cache.Exists(hot));
    EXPECT_TRUE(cache.Exists(cold));
    EXPECT_EQ(90u, cache.GetUsage());
    EXPECT_EQ(90u, cache.SampleUsage());

    // With no spare bytes an empty shard receives zero until the next resize.
    ASSERT_TRUE(cache.Erase(cold));
    cache.SetCapacityWithoutEviction(80);
    EXPECT_EQ(0u, cache.GetAvailableCapacity(cold));
    cache.SetCapacityWithoutEviction(100);
    ASSERT_EQ(EC_OK, cache.Insert(cold, nullptr, &kNoopCacheItemHelper, 10, &handle));
    ASSERT_NE(nullptr, handle);
    cache.Release(handle);
    EXPECT_TRUE(cache.Exists(hot));
}

TEST(LRUCacheResizeTest, InFlightGrowthCanExceedTheValidatedLimitWithoutEviction) {
    LRUCacheOptions opts(200, 1, true, true, 0.0);
    opts.metadata_charge_policy = kDontChargeCacheMetadata;
    LRUCache cache(opts);
    const std::string hot = "hot";
    const auto cold = FindKeyOnDifferentShard(cache, hot);
    ASSERT_FALSE(cold.empty());
    Cache::Handle *handle = nullptr;
    ASSERT_EQ(EC_OK, cache.Insert(hot, nullptr, &kNoopCacheItemHelper, 60, &handle));
    ASSERT_NE(nullptr, handle);
    ASSERT_EQ(EC_OK, cache.Insert(cold, nullptr, &kNoopCacheItemHelper, 40));
    ASSERT_EQ(100u, cache.GetUsage());
    cache.AdjustCharge(handle, 60);
    cache.SetCapacityWithoutEviction(100);
    cache.Release(handle);
    EXPECT_EQ(100u, cache.GetCapacity());
    EXPECT_EQ(160u, cache.GetUsage());
    EXPECT_EQ(0u, cache.GetAvailableCapacity(hot));
    EXPECT_EQ(0u, cache.GetAvailableCapacity(cold));
    EXPECT_TRUE(cache.Erase(hot));
    EXPECT_TRUE(cache.Erase(cold));
    EXPECT_EQ(75u, cache.GetAvailableCapacity(hot));
    EXPECT_EQ(25u, cache.GetAvailableCapacity(cold));
}

TEST(LRUCacheBatchTest, ExpandingNoEvictCachePreservesAnOverfullShard) {
    auto cache = NewLRUCache(4096, 0, true, true);
    Cache::Handle *handle = nullptr;
    ASSERT_EQ(EC_OK, cache->Insert("active", nullptr, &kNoopCacheItemHelper, 128, &handle));
    ASSERT_NE(nullptr, handle);
    cache->AdjustCharge(handle, 8192);
    cache->Release(handle);
    const auto used = cache->GetUsage();
    ASSERT_GT(used, 8192u);
    cache->SetCapacity(8192);
    EXPECT_EQ(used, cache->GetUsage());
    cache->SetCapacity(4096);
    EXPECT_EQ(0u, cache->GetUsage());
}

TEST(LRUCacheBatchTest, SmallBatchScratchScalesWithActiveShards) {
    auto cache = NewLRUCache(1024 * 1024,
                             /*num_shard_bits=*/10,
                             /*strict_capacity_limit=*/false,
                             /*no_evict_on_insert=*/false);
    auto *lru_cache = dynamic_cast<LRUCache *>(cache.get());
    ASSERT_NE(nullptr, lru_cache);

    std::vector<std::string> owned_keys = {"key_0", FindKeyOnDifferentShard(*lru_cache, "key_0")};
    ASSERT_FALSE(owned_keys.back().empty());
    for (const auto &key : owned_keys) {
        ASSERT_EQ(EC_OK, cache->Insert(key, nullptr, &kNoopCacheItemHelper, 1));
    }

    Cache::BatchOperationScratch scratch;
    cache->PrepareBatchOperationScratch(owned_keys.size(), &scratch);
    EXPECT_LE(scratch.shard_offsets.capacity(), owned_keys.size() + 1);

    const std::string_view keys[] = {owned_keys[0], owned_keys[1]};
    Cache::Handle *handles[2] = {};
    cache->LookupBatchWithScratch(keys, 2, handles, &scratch);
    ASSERT_NE(nullptr, handles[0]);
    ASSERT_NE(nullptr, handles[1]);
    EXPECT_EQ(3u, scratch.shard_offsets.size());
    cache->ReleaseBatchWithScratch(handles, 2, &scratch);

    Cache::BatchOperationScratch singleton_scratch;
    cache->PrepareBatchOperationScratch(1, &singleton_scratch);
    EXPECT_LE(singleton_scratch.shard_offsets.capacity(), 2u);
    Cache::Handle *singleton_handle = nullptr;
    cache->LookupBatchWithScratch(keys, 1, &singleton_handle, &singleton_scratch);
    ASSERT_NE(nullptr, singleton_handle);
    EXPECT_TRUE(singleton_scratch.shard_offsets.empty());
    cache->ReleaseBatchWithScratch(&singleton_handle, 1, &singleton_scratch);

    for (const auto &key : owned_keys) {
        auto *handle = cache->Lookup(key);
        ASSERT_NE(nullptr, handle);
        cache->Release(handle);
    }
}

TEST(LRUCacheBatchTest, ReleaseReusesLookupShardRuns) {
    for (const int num_shard_bits : {10, 2}) {
        SCOPED_TRACE(num_shard_bits);
        auto cache = NewLRUCache(1024 * 1024,
                                 num_shard_bits,
                                 /*strict_capacity_limit=*/false,
                                 /*no_evict_on_insert=*/false);
        ASSERT_EQ(EC_OK, cache->Insert("hit", nullptr, &kNoopCacheItemHelper, 1));

        const std::string_view keys[] = {"hit", "miss"};
        Cache::Handle *handles[2] = {};
        Cache::BatchOperationScratch scratch;
        cache->PrepareBatchOperationScratch(2, &scratch);
        cache->LookupBatchWithScratch(keys, 2, handles, &scratch);
        ASSERT_NE(nullptr, handles[0]);
        ASSERT_EQ(nullptr, handles[1]);
        const auto lookup_order = scratch.ordered_indices;
        const auto lookup_offsets = scratch.shard_offsets;

        cache->ReleaseBatchWithScratch(handles, 2, &scratch);

        EXPECT_EQ(lookup_order, scratch.ordered_indices);
        EXPECT_EQ(lookup_offsets, scratch.shard_offsets);
        cache->Erase("hit");
        EXPECT_EQ(0u, cache->GetUsage());
    }
}

TEST(LRUCacheBatchTest, ReleaseFallsBackWhenHandlesNoLongerMatchLookupShards) {
    auto cache = NewLRUCache(1024 * 1024,
                             /*num_shard_bits=*/1,
                             /*strict_capacity_limit=*/false,
                             /*no_evict_on_insert=*/false);
    auto *lru_cache = dynamic_cast<LRUCache *>(cache.get());
    ASSERT_NE(nullptr, lru_cache);

    std::vector<std::string> owned_keys = {"key_0", FindKeyOnDifferentShard(*lru_cache, "key_0")};
    ASSERT_FALSE(owned_keys.back().empty());
    ASSERT_EQ(EC_OK, cache->Insert(owned_keys[0], nullptr, &kNoopCacheItemHelper, 8));
    ASSERT_EQ(EC_OK, cache->Insert(owned_keys[1], nullptr, &kNoopCacheItemHelper, 1));

    const std::string_view keys[] = {owned_keys[0], owned_keys[1]};
    Cache::Handle *handles[2] = {};
    Cache::BatchOperationScratch scratch;
    cache->PrepareBatchOperationScratch(2, &scratch);
    cache->LookupBatchWithScratch(keys, 2, handles, &scratch);
    ASSERT_NE(nullptr, handles[0]);
    ASSERT_NE(nullptr, handles[1]);
    cache->Erase(owned_keys[0]);
    cache->Erase(owned_keys[1]);
    std::swap(handles[0], handles[1]);

    cache->ReleaseBatchWithScratch(handles, 2, &scratch);

    EXPECT_EQ(0u, cache->GetUsage());
}

TEST_F(LRUCacheTest, CapacityProbeDoesNotTouchLruOrder) {
    NewCache(2, 0.0, 1.0, kDefaultToAdaptiveMutex);
    cache_->SetStrictCapacityLimit(true);
    EXPECT_EQ(2u, cache_->GetAvailableCapacity());
    Insert("older", Cache::Priority::LOW, 1);
    EXPECT_EQ(1u, cache_->GetAvailableCapacity());
    Insert("newer", Cache::Priority::LOW, 1);
    EXPECT_EQ(0u, cache_->GetAvailableCapacity());
    Insert("third", Cache::Priority::LOW, 1);
    EXPECT_FALSE(Lookup("older"));
    EXPECT_TRUE(Lookup("newer"));
    EXPECT_TRUE(Lookup("third"));
    cache_->SetStrictCapacityLimit(false);
    EXPECT_EQ(SIZE_MAX, cache_->GetAvailableCapacity());
}

TEST_F(LRUCacheTest, LowPriorityMidpointInsertion) {
    // Allocate 2 cache entries to high-pri pool and 3 to low-pri pool.
    NewCache(5, /* high_pri_pool_ratio */ 0.40, /* low_pri_pool_ratio */ 0.60);

    Insert("a", Cache::Priority::LOW);
    Insert("b", Cache::Priority::LOW);
    Insert("c", Cache::Priority::LOW);
    Insert("x", Cache::Priority::HIGH);
    Insert("y", Cache::Priority::HIGH);
    ValidateLRUList({"a", "b", "c", "x", "y"}, 2, 3);

    // Low-pri entries inserted to the tail of low-pri list (the midpoint).
    // After lookup, it will move to the tail of the full list.
    Insert("d", Cache::Priority::LOW);
    ValidateLRUList({"b", "c", "d", "x", "y"}, 2, 3);
    ASSERT_TRUE(Lookup("d"));
    ValidateLRUList({"b", "c", "x", "y", "d"}, 2, 3);

    // High-pri entries will be inserted to the tail of full list.
    Insert("z", Cache::Priority::HIGH);
    ValidateLRUList({"c", "x", "y", "d", "z"}, 2, 3);
}

TEST_F(LRUCacheTest, BottomPriorityMidpointInsertion) {
    // Allocate 2 cache entries to high-pri pool and 2 to low-pri pool.
    NewCache(6, /* high_pri_pool_ratio */ 0.35, /* low_pri_pool_ratio */ 0.35);

    Insert("a", Cache::Priority::BOTTOM);
    Insert("b", Cache::Priority::BOTTOM);
    Insert("i", Cache::Priority::LOW);
    Insert("j", Cache::Priority::LOW);
    Insert("x", Cache::Priority::HIGH);
    Insert("y", Cache::Priority::HIGH);
    ValidateLRUList({"a", "b", "i", "j", "x", "y"}, 2, 2, 2);

    // Low-pri entries will be inserted to the tail of low-pri list (the
    // midpoint). After lookup, 'k' will move to the tail of the full list, and
    // 'x' will spill over to the low-pri pool.
    Insert("k", Cache::Priority::LOW);
    ValidateLRUList({"b", "i", "j", "k", "x", "y"}, 2, 2, 2);
    ASSERT_TRUE(Lookup("k"));
    ValidateLRUList({"b", "i", "j", "x", "y", "k"}, 2, 2, 2);

    // High-pri entries will be inserted to the tail of full list. Although y was
    // inserted with high priority, it got spilled over to the low-pri pool. As
    // a result, j also got spilled over to the bottom-pri pool.
    Insert("z", Cache::Priority::HIGH);
    ValidateLRUList({"i", "j", "x", "y", "k", "z"}, 2, 2, 2);
    Erase("x");
    ValidateLRUList({"i", "j", "y", "k", "z"}, 2, 1, 2);
    Erase("y");
    ValidateLRUList({"i", "j", "k", "z"}, 2, 0, 2);

    // Bottom-pri entries will be inserted to the tail of bottom-pri list.
    Insert("c", Cache::Priority::BOTTOM);
    ValidateLRUList({"i", "j", "c", "k", "z"}, 2, 0, 3);
    Insert("d", Cache::Priority::BOTTOM);
    ValidateLRUList({"i", "j", "c", "d", "k", "z"}, 2, 0, 4);
    Insert("e", Cache::Priority::BOTTOM);
    ValidateLRUList({"j", "c", "d", "e", "k", "z"}, 2, 0, 4);

    // Low-pri entries will be inserted to the tail of low-pri list (the
    // midpoint).
    Insert("l", Cache::Priority::LOW);
    ValidateLRUList({"c", "d", "e", "l", "k", "z"}, 2, 1, 3);
    Insert("m", Cache::Priority::LOW);
    ValidateLRUList({"d", "e", "l", "m", "k", "z"}, 2, 2, 2);

    Erase("k");
    ValidateLRUList({"d", "e", "l", "m", "z"}, 1, 2, 2);
    Erase("z");
    ValidateLRUList({"d", "e", "l", "m"}, 0, 2, 2);

    // Bottom-pri entries will be inserted to the tail of bottom-pri list.
    Insert("f", Cache::Priority::BOTTOM);
    ValidateLRUList({"d", "e", "f", "l", "m"}, 0, 2, 3);
    Insert("g", Cache::Priority::BOTTOM);
    ValidateLRUList({"d", "e", "f", "g", "l", "m"}, 0, 2, 4);

    // High-pri entries will be inserted to the tail of full list.
    Insert("o", Cache::Priority::HIGH);
    ValidateLRUList({"e", "f", "g", "l", "m", "o"}, 1, 2, 3);
    Insert("p", Cache::Priority::HIGH);
    ValidateLRUList({"f", "g", "l", "m", "o", "p"}, 2, 2, 2);
}

TEST_F(LRUCacheTest, EntriesWithPriority) {
    // Allocate 2 cache entries to high-pri pool and 2 to low-pri pool.
    NewCache(6, /* high_pri_pool_ratio */ 0.35, /* low_pri_pool_ratio */ 0.35);

    Insert("a", Cache::Priority::LOW);
    Insert("b", Cache::Priority::LOW);
    ValidateLRUList({"a", "b"}, 0, 2, 0);
    // Low-pri entries can overflow to bottom-pri pool.
    Insert("c", Cache::Priority::LOW);
    ValidateLRUList({"a", "b", "c"}, 0, 2, 1);

    // Bottom-pri entries can take high-pri pool capacity if available
    Insert("t", Cache::Priority::LOW);
    Insert("u", Cache::Priority::LOW);
    ValidateLRUList({"a", "b", "c", "t", "u"}, 0, 2, 3);
    Insert("v", Cache::Priority::LOW);
    ValidateLRUList({"a", "b", "c", "t", "u", "v"}, 0, 2, 4);
    Insert("w", Cache::Priority::LOW);
    ValidateLRUList({"b", "c", "t", "u", "v", "w"}, 0, 2, 4);

    Insert("X", Cache::Priority::HIGH);
    Insert("Y", Cache::Priority::HIGH);
    ValidateLRUList({"t", "u", "v", "w", "X", "Y"}, 2, 2, 2);

    // After lookup, the high-pri entry 'X' got spilled over to the low-pri pool.
    // The low-pri entry 'v' got spilled over to the bottom-pri pool.
    Insert("Z", Cache::Priority::HIGH);
    ValidateLRUList({"u", "v", "w", "X", "Y", "Z"}, 2, 2, 2);

    // Low-pri entries will be inserted to head of low-pri pool.
    Insert("a", Cache::Priority::LOW);
    ValidateLRUList({"v", "w", "X", "a", "Y", "Z"}, 2, 2, 2);

    // After lookup, the high-pri entry 'Y' got spilled over to the low-pri pool.
    // The low-pri entry 'X' got spilled over to the bottom-pri pool.
    ASSERT_TRUE(Lookup("v"));
    ValidateLRUList({"w", "X", "a", "Y", "Z", "v"}, 2, 2, 2);

    // After lookup, the high-pri entry 'Z' got spilled over to the low-pri pool.
    // The low-pri entry 'a' got spilled over to the bottom-pri pool.
    ASSERT_TRUE(Lookup("X"));
    ValidateLRUList({"w", "a", "Y", "Z", "v", "X"}, 2, 2, 2);

    // After lookup, the low pri entry 'Z' got promoted back to high-pri pool. The
    // high-pri entry 'v' got spilled over to the low-pri pool.
    ASSERT_TRUE(Lookup("Z"));
    ValidateLRUList({"w", "a", "Y", "v", "X", "Z"}, 2, 2, 2);

    Erase("Y");
    ValidateLRUList({"w", "a", "v", "X", "Z"}, 2, 1, 2);
    Erase("X");
    ValidateLRUList({"w", "a", "v", "Z"}, 1, 1, 2);

    Insert("d", Cache::Priority::LOW);
    Insert("e", Cache::Priority::LOW);
    ValidateLRUList({"w", "a", "v", "d", "e", "Z"}, 1, 2, 3);

    Insert("f", Cache::Priority::LOW);
    Insert("g", Cache::Priority::LOW);
    ValidateLRUList({"v", "d", "e", "f", "g", "Z"}, 1, 2, 3);
    ASSERT_TRUE(Lookup("d"));
    ValidateLRUList({"v", "e", "f", "g", "Z", "d"}, 2, 2, 2);

    // Erase some entries.
    Erase("e");
    Erase("f");
    Erase("Z");
    ValidateLRUList({"v", "g", "d"}, 1, 1, 1);

    // Bottom-pri entries can take low- and high-pri pool capacity if available
    Insert("o", Cache::Priority::BOTTOM);
    ValidateLRUList({"v", "o", "g", "d"}, 1, 1, 2);
    Insert("p", Cache::Priority::BOTTOM);
    ValidateLRUList({"v", "o", "p", "g", "d"}, 1, 1, 3);
    Insert("q", Cache::Priority::BOTTOM);
    ValidateLRUList({"v", "o", "p", "q", "g", "d"}, 1, 1, 4);

    // High-pri entries can overflow to low-pri pool, and bottom-pri entries will
    // be evicted.
    Insert("x", Cache::Priority::HIGH);
    ValidateLRUList({"o", "p", "q", "g", "d", "x"}, 2, 1, 3);
    Insert("y", Cache::Priority::HIGH);
    ValidateLRUList({"p", "q", "g", "d", "x", "y"}, 2, 2, 2);
    Insert("z", Cache::Priority::HIGH);
    ValidateLRUList({"q", "g", "d", "x", "y", "z"}, 2, 2, 2);

    // 'g' is bottom-pri before this lookup, it will be inserted to head of
    // high-pri pool after lookup.
    ASSERT_TRUE(Lookup("g"));
    ValidateLRUList({"q", "d", "x", "y", "z", "g"}, 2, 2, 2);

    // High-pri entries will be inserted to head of high-pri pool after lookup.
    ASSERT_TRUE(Lookup("z"));
    ValidateLRUList({"q", "d", "x", "y", "g", "z"}, 2, 2, 2);

    // Bottom-pri entries will be inserted to head of high-pri pool after lookup.
    ASSERT_TRUE(Lookup("d"));
    ValidateLRUList({"q", "x", "y", "g", "z", "d"}, 2, 2, 2);

    // Bottom-pri entries will be inserted to the tail of bottom-pri list.
    Insert("m", Cache::Priority::BOTTOM);
    ValidateLRUList({"x", "m", "y", "g", "z", "d"}, 2, 2, 2);

    // Bottom-pri entries will be inserted to head of high-pri pool after lookup.
    ASSERT_TRUE(Lookup("m"));
    ValidateLRUList({"x", "y", "g", "z", "d", "m"}, 2, 2, 2);
}

TEST_F(LRUCacheTest, ApplyToOldestKeyValuesInShardPreservesOrderAndHandlesBounds) {
    NewCache(10, 0.0, 1.0);
    int v1 = 101;
    int v2 = 202;
    int v3 = 303;
    ASSERT_EQ(EC_OK, cache_->Insert("k1", 0, &v1, &kNoopCacheItemHelper, 1, nullptr, Cache::Priority::LOW));
    ASSERT_EQ(EC_OK, cache_->Insert("k2", 0, &v2, &kNoopCacheItemHelper, 1, nullptr, Cache::Priority::LOW));
    ASSERT_EQ(EC_OK, cache_->Insert("k3", 0, &v3, &kNoopCacheItemHelper, 1, nullptr, Cache::Priority::LOW));
    ASSERT_TRUE(Lookup("k1")); // order from oldest to newest: k2, k3, k1

    EXPECT_EQ(0u, cache_->ApplyToOldestKeyValues(0, [](const std::string_view &, Cache::ObjectPtr) {}));
    EXPECT_EQ(0u, cache_->ApplyToOldestKeyValues(2, nullptr));

    std::vector<std::pair<std::string, int>> visited;
    const size_t n = cache_->ApplyToOldestKeyValues(2, [&visited](const std::string_view &key, Cache::ObjectPtr value) {
        visited.emplace_back(std::string(key), *static_cast<int *>(value));
    });
    EXPECT_EQ(2u, n);
    ASSERT_EQ(2u, visited.size());
    EXPECT_EQ("k2", visited[0].first);
    EXPECT_EQ(202, visited[0].second);
    EXPECT_EQ("k3", visited[1].first);
    EXPECT_EQ(303, visited[1].second);
    // Visiting oldest entries must not promote them in the LRU list.
    ValidateLRUList({"k2", "k3", "k1"}, 0, 3, 0);

    // Exercise LRUCache + CacheWrapper forwarding and out-of-range shard_id.
    LRUCacheOptions opts;
    opts.capacity = 4096;
    opts.num_shard_bits = 1;
    auto shared_cache = opts.MakeSharedCache();
    ASSERT_NE(nullptr, shared_cache);
    class TestCacheWrapper final : public CacheWrapper {
    public:
        explicit TestCacheWrapper(std::shared_ptr<Cache> target) : CacheWrapper(std::move(target)) {}
        const char *Name() const override { return "TestCacheWrapper"; }
    };
    TestCacheWrapper wrapper(shared_cache);

    int w1 = 42;
    ASSERT_EQ(EC_OK, wrapper.Insert("wk1", &w1, &kNoopCacheItemHelper, 1));
    EXPECT_EQ(0u, wrapper.ApplyToOldestKeyValuesInShard(99, 1, [](const std::string_view &, Cache::ObjectPtr) {}));
    EXPECT_EQ(0u, wrapper.ApplyToOldestKeyValuesInShard(0, 0, [](const std::string_view &, Cache::ObjectPtr) {}));
    EXPECT_EQ(0u, wrapper.ApplyToOldestKeyValuesInShard(0, 1, nullptr));

    size_t total_found = 0;
    for (uint32_t s = 0; s < (1u << opts.num_shard_bits); ++s) {
        total_found += wrapper.ApplyToOldestKeyValuesInShard(
            s, 4, [&w1](const std::string_view &key, Cache::ObjectPtr value) {
                EXPECT_EQ("wk1", key);
                EXPECT_EQ(&w1, value);
            });
    }
    EXPECT_EQ(1u, total_found);
}

} // namespace kv_cache_manager
