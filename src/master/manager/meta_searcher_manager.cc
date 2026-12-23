#include "src/master/manager/meta_searcher_manager.h"

#include "src/master/common/logger.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/registry_manager.h"
#include "src/master/meta/meta_indexer_manager.h"

namespace kv_cache_manager {

MetaSearcherManager::MetaSearcherManager(std::shared_ptr<RegistryManager> registry_manager,
                                         std::shared_ptr<MetaIndexerManager> meta_indexer_manager)
    : registry_manager_(registry_manager), meta_indexer_manager_(meta_indexer_manager) {
    assert(registry_manager_);
    assert(meta_indexer_manager_);
}

MetaSearcherManager::~MetaSearcherManager() = default;

std::shared_ptr<MetaSearcher> MetaSearcherManager::TryCreateMetaSearcher(RequestContext *request_context,
                                                                         const std::string &instance_id,
                                                                         CheckLocDataExistFunc check_loc_data_exist,
                                                                         SubmitDelReqFunc submit_del_req,
                                                                         ErrorCode *failure) {
    auto instance_mutex = GetInstanceMutex(instance_id);
    std::unique_lock instance_guard(*instance_mutex);
    auto meta_searcher = GetMetaSearcher(instance_id);
    if (meta_searcher) {
        return meta_searcher;
    }
    auto ec = CreateRegisteredIndexer(request_context, instance_id, /*removing=*/false);
    auto indexer = ec == EC_OK ? meta_indexer_manager_->GetMetaIndexer(instance_id) : nullptr;
    if (ec == EC_OK && indexer) {
        auto created = CreateMetaSearcher(indexer, check_loc_data_exist, submit_del_req);
        if (created) {
            std::scoped_lock write_guard(mutex_);
            auto [it, inserted] = meta_searcher_map_.emplace(instance_id, std::move(created));
            return it->second;
        }
        ec = EC_ERROR;
    }
    if (failure) {
        *failure = ec == EC_BADARGS ? EC_BADARGS : EC_ERROR;
    }
    request_context->error_tracer()->AddErrorMsg("create meta indexer failed");
    KVCM_LOG_ERROR("create meta searcher fail, error code [%d]", ec);
    return nullptr;
}

ErrorCode MetaSearcherManager::CreateRegisteredIndexer(RequestContext *request_context,
                                                        const std::string &instance_id,
                                                        bool removing) {
    std::shared_ptr<const InstanceInfo> instance;
    std::shared_ptr<const InstanceGroup> group;
    auto ec = registry_manager_->PrepareIndexCreation(request_context, instance_id, instance, group, removing);
    if (ec != EC_OK) {
        return ec;
    }
    const auto &boundaries = group->revisit_interval_buckets();
    // A published indexer stays bound to its group even if searcher construction fails later.
    const auto release_if_unpublished = [&] {
        if (!meta_indexer_manager_->GetMetaIndexer(instance_id)) {
            registry_manager_->ReleaseFailedIndex(instance);
        }
    };
    try {
        ec = meta_indexer_manager_->CreateMetaIndexer(instance_id, instance->runtime_index_config(), boundaries, instance);
    } catch (...) {
        release_if_unpublished();
        throw;
    }
    if (ec != EC_OK) {
        release_if_unpublished();
    }
    if (ec == EC_EXIST && !removing) {
        // Only reuse an initialized indexer belonging to this registration with unchanged configuration.
        std::shared_ptr<MetaIndexer> indexer;
        return meta_indexer_manager_->GetMetaIndexerForReuse(
            instance_id, group->cache_config()->meta_indexer_config(), boundaries, instance, indexer);
    }
    return ec;
}

std::shared_ptr<MetaSearcher> MetaSearcherManager::CreateMetaSearcher(const std::shared_ptr<MetaIndexer> &indexer,
                                                                      const CheckLocDataExistFunc &check_loc_data_exist,
                                                                      const SubmitDelReqFunc &submit_del_req) {
    return std::make_shared<MetaSearcher>(indexer, check_loc_data_exist, submit_del_req);
}

std::shared_ptr<std::mutex> MetaSearcherManager::GetInstanceMutex(const std::string &instance_id) {
    std::scoped_lock write_guard(mutex_);
    for (auto it = instance_mutexes_.begin(); it != instance_mutexes_.end();) {
        if (it->second.expired()) {
            it = instance_mutexes_.erase(it);
        } else {
            ++it;
        }
    }
    auto &weak_mutex = instance_mutexes_[instance_id];
    auto instance_mutex = weak_mutex.lock();
    if (!instance_mutex) {
        instance_mutex = std::make_shared<std::mutex>();
        weak_mutex = instance_mutex;
    }
    return instance_mutex;
}

std::shared_ptr<MetaSearcher> MetaSearcherManager::GetMetaSearcher(const std::string &instance_id) const {
    std::shared_lock read_guard(mutex_);
    return GetMetaSearcherUnsafe(instance_id);
}

std::shared_ptr<MetaSearcher> MetaSearcherManager::ExtractMetaSearcher(const std::string &instance_id) {
    auto instance_mutex = GetInstanceMutex(instance_id);
    std::unique_lock instance_guard(*instance_mutex);
    decltype(meta_searcher_map_)::node_type node;
    {
        std::scoped_lock write_guard(mutex_);
        node = meta_searcher_map_.extract(instance_id);
        if (node.empty()) {
            node = retiring_meta_searcher_map_.extract(instance_id);
        }
    }
    return node.empty() ? nullptr : std::move(node.mapped());
}

void MetaSearcherManager::RestoreMetaSearcher(const std::string &instance_id,
                                              const std::shared_ptr<MetaSearcher> &searcher) {
    std::scoped_lock guard(mutex_);
    meta_searcher_map_.emplace(instance_id, searcher);
}

void MetaSearcherManager::RestoreRetiringMetaSearcher(const std::string &instance_id,
                                                      std::shared_ptr<MetaSearcher> searcher) {
    auto instance_mutex = GetInstanceMutex(instance_id);
    std::unique_lock instance_guard(*instance_mutex);
    std::scoped_lock write_guard(mutex_);
    retiring_meta_searcher_map_.emplace(instance_id, std::move(searcher));
}

void MetaSearcherManager::DoCleanup() {
    std::scoped_lock write_guard(mutex_);
    meta_searcher_map_.clear();
    retiring_meta_searcher_map_.clear();
    instance_mutexes_.clear();
}

std::shared_ptr<MetaSearcher> MetaSearcherManager::GetMetaSearcherUnsafe(const std::string &instance_id) const {
    auto it = meta_searcher_map_.find(instance_id);
    if (it != meta_searcher_map_.end()) {
        KVCM_LOG_DEBUG("meta searcher [%s] exist", instance_id.c_str());
        return it->second;
    }
    return nullptr;
}

} // namespace kv_cache_manager
