#pragma once

#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>

#include "src/master/common/error_code.h"
#include "src/master/manager/meta_searcher.h"

namespace kv_cache_manager {
class RegistryManager;
class MetaIndexerManager;
class RequestContext;

class MetaSearcherManager {
public:
    MetaSearcherManager(std::shared_ptr<RegistryManager> registry_manager,
                        std::shared_ptr<MetaIndexerManager> meta_indexer_manager);
    virtual ~MetaSearcherManager();
    std::shared_ptr<MetaSearcher> TryCreateMetaSearcher(RequestContext *request_context,
                                                        const std::string &instance_id,
                                                        CheckLocDataExistFunc check_loc_data_exist,
                                                        SubmitDelReqFunc submit_del_req,
                                                        ErrorCode *failure = nullptr);
    // Serialize new registrations and index creation for the same instance only.
    std::shared_ptr<std::mutex> GetInstanceMutex(const std::string &instance_id);
    // Caller serializes creation with registration or removal of this instance.
    ErrorCode CreateRegisteredIndexer(RequestContext *request_context, const std::string &instance_id, bool removing);
    std::shared_ptr<MetaSearcher> GetMetaSearcher(const std::string &instance_id) const;
    std::shared_ptr<MetaSearcher> ExtractMetaSearcher(const std::string &instance_id);
    void RestoreMetaSearcher(const std::string &instance_id, const std::shared_ptr<MetaSearcher> &searcher);
    void RestoreRetiringMetaSearcher(const std::string &instance_id, std::shared_ptr<MetaSearcher> searcher);
    // Callers drain creation and instance management before cleanup.
    void DoCleanup();

protected:
    virtual std::shared_ptr<MetaSearcher> CreateMetaSearcher(const std::shared_ptr<MetaIndexer> &indexer,
                                                             const CheckLocDataExistFunc &check_loc_data_exist,
                                                             const SubmitDelReqFunc &submit_del_req);

private:
    std::shared_ptr<MetaSearcher> GetMetaSearcherUnsafe(const std::string &instance_id) const;

    // 需要清理 - 释放所有meta searcher
    std::unordered_map<std::string, std::shared_ptr<MetaSearcher>> meta_searcher_map_;
    // Timed-out removals retain their old searcher without making it available to new requests.
    std::unordered_map<std::string, std::shared_ptr<MetaSearcher>> retiring_meta_searcher_map_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<MetaIndexerManager> meta_indexer_manager_;
    mutable std::shared_mutex mutex_;
    // Lock order: instance -> map; initialize outside the map lock.
    // Operations retain the mutex; the next lookup removes expired entries.
    std::unordered_map<std::string, std::weak_ptr<std::mutex>> instance_mutexes_;
};

} // namespace kv_cache_manager
