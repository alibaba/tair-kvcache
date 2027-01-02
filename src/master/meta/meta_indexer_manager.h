#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/meta/metadata_replication.h"

namespace kv_cache_manager {

class MetaIndexerConfig;
class InstanceInfo;
class MetaIndexer;
class MetricsRegistry;
class QueryExecutor;
struct MetadataStoreRuntime;

class MetaIndexerManager {
public:
    MetaIndexerManager() = default;

    virtual ~MetaIndexerManager() = default;

    // Set histogram configuration for revisit interval tracking.
    // Waits for in-flight creation before changing defaults for future indexers.
    void SetRevisitHistogramConfig(std::shared_ptr<MetricsRegistry> registry, const std::vector<double> &boundaries);

    // Configures the single process-level executor shared by every indexer.
    // Must be called before CreateMetaIndexer. worker_count == 1 keeps the
    // exact serial behavior while preserving the same code path.
    bool ConfigureQueryExecutor(std::size_t worker_count, std::size_t parallel_threshold, std::size_t chunk_size);

    // Initialization is serialized per instance, without holding the map lock.
    ErrorCode CreateMetaIndexer(const std::string &instance_id,
                                const std::shared_ptr<MetaIndexerConfig> &config,
                                const std::vector<double> &boundaries,
                                std::shared_ptr<const InstanceInfo> instance_info);

    // Does not publish service readiness or establish Redis leadership.
    ErrorCode AdoptHotMetaIndexer(const std::shared_ptr<MetaIndexerConfig> &config,
                                  const std::vector<double> &boundaries,
                                  std::shared_ptr<const InstanceInfo> instance_info,
                                  MetadataStoreRuntime &runtime);

    std::shared_ptr<MetaIndexer> GetMetaIndexer(const std::string &instance_id) const;

    // Reuse only an indexer initialized for the same registry registration and configuration.
    // Unlike CreateMetaIndexer's EC_EXIST, this explicitly checks compatibility.
    ErrorCode GetMetaIndexerForReuse(const std::string &instance_id,
                                     const std::shared_ptr<MetaIndexerConfig> &config,
                                     const std::vector<double> &boundaries,
                                     const std::shared_ptr<const InstanceInfo> &instance_info,
                                     std::shared_ptr<MetaIndexer> &out_indexer) const;

    // Only a registry-fenced retirement can keep the fixed source history of surviving instances.
    std::shared_ptr<MetaIndexer> ExtractMetaIndexer(const std::string &instance_id, bool retain_history = false);
    bool RestoreMetaIndexer(const std::string &instance_id,
                            std::shared_ptr<MetaIndexer> indexer,
                            bool retain_history = false);

    void RecordReplicationRecoveryOrigins() noexcept;
    size_t GetIndexerSize();

    std::map<std::string, std::shared_ptr<MetaIndexer>> GetIndexers() const;
    // Do not delay removal of unrelated instances while sampling engine properties.
    std::map<std::string, std::weak_ptr<MetaIndexer>> TryGetWeakIndexers() const;
    using StorageBackendConfigs = std::map<std::string, std::pair<std::string, std::string>>;
    // Copy only configuration, without retaining indexers or waiting for recovery.
    std::optional<StorageBackendConfigs> TryGetStorageBackendConfigs() const;

    static std::string RegistrationFingerprint(const InstanceInfo &instance, const MetaIndexerConfig &config);
    static bool MatchesRegistration(const InstanceInfo &instance,
                                    const MetaIndexerConfig &config,
                                    const std::string &fingerprint);

    // The caller keeps business admission closed until source preparation ends.
    ErrorCode PrepareReplicationSource(const MetadataReplicationOrigin &base,
                                       const std::shared_ptr<MetadataReplicationBuffer> &buffer,
                                       std::vector<MetadataReplicationOrigin> &origins);
    using AddStream = std::function<bool(const MetadataReplicationOrigin &)>;
    ErrorCode PrepareHotReplicationSource(const MetadataReplicationOrigin &base,
                                          const std::shared_ptr<MetadataReplicationBuffer> &buffer,
                                          std::vector<MetadataReplicationOrigin> &origins,
                                          AddStream add_stream = {});

    // Waits for creation/extraction/restoration, then clears the managed indexers.
    // Callers still drain traffic and coordinate cross-manager instance operations.
    void DoCleanup();

protected:
    // Allows tests to block initialization without holding the map lock.
    virtual ErrorCode InitMetaIndexer(const std::shared_ptr<MetaIndexer> &indexer,
                                      const std::string &instance_id,
                                      const std::shared_ptr<MetaIndexerConfig> &config);

private:
    static std::string LegacyRegistrationFingerprint(const InstanceInfo &instance, const MetaIndexerConfig &config);
    std::shared_ptr<MetaIndexer> GetMetaIndexerUnsafe(const std::string &instance_id) const;
    std::shared_ptr<std::mutex> GetInstanceMutex(const std::string &instance_id) const;

private:
    // instance_id -> MetaIndexer
    std::map<std::string, std::shared_ptr<MetaIndexer>> meta_indexers_;
    mutable std::shared_mutex mutex_;
    // Lock order: lifecycle -> instance -> map. Slow initialization holds no map lock.
    // Configuration and cleanup exclude creation/extraction/restoration/reuse.
    mutable std::shared_mutex lifecycle_mutex_;
    mutable std::unordered_map<std::string, std::weak_ptr<std::mutex>> instance_mutexes_;

    // Histogram configuration (shared across all indexers)
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::vector<double> revisit_boundaries_;
    std::shared_ptr<QueryExecutor> query_executor_;
    std::shared_ptr<MetadataReplicationBuffer> replication_buffer_;
    std::vector<std::string> replication_instances_;
    std::mutex catalog_mutex_;
    MetadataReplicationOrigin replication_base_;
    AddStream add_stream_;
    bool AttachNewStream(MetaIndexer &indexer);
    static MetadataReplicationOrigin InstanceOrigin(const MetadataReplicationOrigin &base, const MetaIndexer &indexer);
    ErrorCode InstallReplicationSource(const MetadataReplicationOrigin &base,
                                       const std::shared_ptr<MetadataReplicationBuffer> &buffer,
                                       std::vector<MetadataReplicationOrigin> &origins);

    void InvalidateReplicationCatalog() noexcept;
};

} // namespace kv_cache_manager
