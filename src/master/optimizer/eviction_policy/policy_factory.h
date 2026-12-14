#pragma once
#include <memory>
#include <string>

#include "src/master/optimizer/config/types.h"
#include "src/master/optimizer/eviction_policy/base.h"
#include "src/master/optimizer/eviction_policy/leaf_aware_lru.h"
#include "src/master/optimizer/eviction_policy/lru.h"
#include "src/master/optimizer/eviction_policy/random_lru.h"
#include "src/master/optimizer/eviction_policy/ttl.h"
namespace kv_cache_manager {

class EvictionPolicyFactory {
public:
    static std::shared_ptr<EvictionPolicy> CreatePolicy(EvictionPolicyType type,
                                                        const std::string &name,
                                                        const int32_t eviction_batch_size_per_instance,
                                                        EvictionPolicyParam param);
};

} // namespace kv_cache_manager