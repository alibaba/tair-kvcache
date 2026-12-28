#include "manager_message_proto_util.h"

#include <limits>
#include <type_traits>

#include "src/master/common/logger.h"

namespace kv_cache_manager {
void ProtoConvert::StorageConfigToProto(const StorageConfig &storage_config,
                                        proto::admin::StorageConfig *proto_storage_config) {
    // 设置global_unique_name
    proto_storage_config->set_global_unique_name(storage_config.global_unique_name());
    proto_storage_config->set_check_storage_available_when_open(storage_config.check_storage_available_when_open());
    auto type = storage_config.type();
    // 根据实际存储类型设置global_unique_name
    if (type == DataStorageType::DATA_STORAGE_TYPE_HF3FS) {
        const auto &three_fs_storage = *std::dynamic_pointer_cast<ThreeFSStorageSpec>(storage_config.storage_spec());
        auto *threefs = proto_storage_config->mutable_threefs();
        threefs->set_cluster_name(three_fs_storage.cluster_name());
        threefs->set_mountpoint(three_fs_storage.mountpoint());
        threefs->set_root_dir(three_fs_storage.root_dir());
        threefs->set_key_count_per_file(three_fs_storage.key_count_per_file());
        threefs->set_touch_file_when_create(three_fs_storage.touch_file_when_create());
    } else if (type == DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS) {
        const auto &vcns_threefs_storage =
            *std::dynamic_pointer_cast<VcnsThreeFSStorageSpec>(storage_config.storage_spec());
        auto *vcns_threefs = proto_storage_config->mutable_vcnsthreefs();
        vcns_threefs->set_cluster_name(vcns_threefs_storage.cluster_name());
        vcns_threefs->set_mountpoint(vcns_threefs_storage.mountpoint());
        vcns_threefs->set_root_dir(vcns_threefs_storage.root_dir());
        vcns_threefs->set_key_count_per_file(vcns_threefs_storage.key_count_per_file());
        vcns_threefs->set_touch_file_when_create(vcns_threefs_storage.touch_file_when_create());
        vcns_threefs->set_remote_host(vcns_threefs_storage.remote_host());
        vcns_threefs->set_remote_port(vcns_threefs_storage.remote_port());
        vcns_threefs->set_meta_storage_uri(vcns_threefs_storage.meta_storage_uri());
    } else if (type == DataStorageType::DATA_STORAGE_TYPE_MOONCAKE) {
        const auto &mooncake_storage = *std::dynamic_pointer_cast<MooncakeStorageSpec>(storage_config.storage_spec());
        // proto_storage_config->set_global_unique_name(mooncake_storage.get_global_unique_name());
        auto *mooncake = proto_storage_config->mutable_mooncake();
        mooncake->set_local_hostname(mooncake_storage.local_hostname());
        mooncake->set_metadata_connstring(mooncake_storage.metadata_connstring());
        mooncake->set_protocol(mooncake_storage.protocol());
        mooncake->set_rdma_device(mooncake_storage.rdma_device());
        mooncake->set_master_service_entry(mooncake_storage.master_server_entry());
    } else if (IsTairMempoolStorageType(type)) {
        const auto &tair_mem_pool_storage =
            *std::dynamic_pointer_cast<TairMemPoolStorageSpec>(storage_config.storage_spec());
        // proto_storage_config->set_global_unique_name(tair_mem_pool_storage.get_global_unique_name());
        auto *tair_mem_pool = proto_storage_config->mutable_tair_mem_pool();
        tair_mem_pool->set_domain(tair_mem_pool_storage.domain());
        tair_mem_pool->set_timeout(tair_mem_pool_storage.timeout());
        tair_mem_pool->set_health_check_timeout(tair_mem_pool_storage.health_check_timeout());
        tair_mem_pool->set_allocate_concurrency(tair_mem_pool_storage.allocate_concurrency());
        tair_mem_pool->set_service_discovery_url(tair_mem_pool_storage.service_discovery_url());
        tair_mem_pool->set_media_type(tair_mem_pool_storage.media_type());
        tair_mem_pool->set_skip_confirmed_missing_backend_delete(
            tair_mem_pool_storage.skip_confirmed_missing_backend_delete());
        proto::admin::StorageType proto_storage_type = proto::admin::ST_UNSPECIFIED;
        ProtoConvert::DataStorageTypeToProto(type, &proto_storage_type);
        proto_storage_config->set_storage_type(proto_storage_type);
    } else if (type == DataStorageType::DATA_STORAGE_TYPE_NFS) {
        const auto &nfs_storage = *std::dynamic_pointer_cast<NfsStorageSpec>(storage_config.storage_spec());
        auto *nfs = proto_storage_config->mutable_nfs();
        nfs->set_root_path(nfs_storage.root_path());
        nfs->set_key_count_per_file(nfs_storage.key_count_per_file());
    } else if (type == DataStorageType::DATA_STORAGE_TYPE_DUMMY) {
        const auto &dummy_storage = *std::dynamic_pointer_cast<DummyStorageSpec>(storage_config.storage_spec());
        auto *dummy = proto_storage_config->mutable_dummy();
        dummy->set_root_path(dummy_storage.root_path());
        dummy->set_key_count_per_file(dummy_storage.key_count_per_file());
    } else if (IsEventReportStorageType(type)) {
        const auto &er_spec = *std::dynamic_pointer_cast<EventReportStorageSpec>(storage_config.storage_spec());
        proto::admin::EventReportStorageSpec *spec = proto_storage_config->mutable_event_report();
        proto::admin::StorageType proto_storage_type = proto::admin::ST_UNSPECIFIED;
        ProtoConvert::DataStorageTypeToProto(type, &proto_storage_type);
        proto_storage_config->set_storage_type(proto_storage_type);
        spec->set_heartbeat_timeout_ms(er_spec.heartbeat_timeout_ms());
        spec->set_cleanup_grace_ms(er_spec.cleanup_grace_ms());
        spec->set_liveness_check_interval_ms(er_spec.liveness_check_interval_ms());
        spec->set_snapshot_min_interval_ms(er_spec.snapshot_min_interval_ms());
        spec->set_snapshot_delta_drain_timeout_ms(er_spec.snapshot_delta_drain_timeout_ms());
    }
}

void ProtoConvert::StorageFromProto(const proto::admin::StorageConfig *proto_storage_config,
                                    StorageConfig &storage_config) {
    // 设置global_unique_name
    storage_config.set_global_unique_name(proto_storage_config->global_unique_name());
    storage_config.set_check_storage_available_when_open(proto_storage_config->check_storage_available_when_open());
    // 根据proto中的storage_type_case设置对应的存储类型
    switch (proto_storage_config->storage_spec_case()) {
    case proto::admin::StorageConfig::kThreefs: {
        ThreeFSStorageSpec spec;
        spec.set_cluster_name(proto_storage_config->threefs().cluster_name());
        spec.set_mountpoint(proto_storage_config->threefs().mountpoint());
        spec.set_root_dir(proto_storage_config->threefs().root_dir());
        spec.set_key_count_per_file(proto_storage_config->threefs().key_count_per_file());
        spec.set_touch_file_when_create(proto_storage_config->threefs().touch_file_when_create());
        storage_config.set_storage_spec(std::make_shared<ThreeFSStorageSpec>(spec));
        storage_config.set_type(DataStorageType::DATA_STORAGE_TYPE_HF3FS);
        break;
    }
    case proto::admin::StorageConfig::kVcnsthreefs: {
        VcnsThreeFSStorageSpec spec;
        spec.set_cluster_name(proto_storage_config->vcnsthreefs().cluster_name());
        spec.set_mountpoint(proto_storage_config->vcnsthreefs().mountpoint());
        spec.set_root_dir(proto_storage_config->vcnsthreefs().root_dir());
        spec.set_key_count_per_file(proto_storage_config->vcnsthreefs().key_count_per_file());
        spec.set_touch_file_when_create(proto_storage_config->vcnsthreefs().touch_file_when_create());
        spec.set_remote_host(proto_storage_config->vcnsthreefs().remote_host());
        spec.set_remote_port(proto_storage_config->vcnsthreefs().remote_port());
        spec.set_meta_storage_uri(proto_storage_config->vcnsthreefs().meta_storage_uri());
        storage_config.set_storage_spec(std::make_shared<VcnsThreeFSStorageSpec>(spec));
        storage_config.set_type(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS);
        break;
    }
    case proto::admin::StorageConfig::kMooncake: {
        MooncakeStorageSpec spec;
        spec.set_local_hostname(proto_storage_config->mooncake().local_hostname());
        spec.set_metadata_connstring(proto_storage_config->mooncake().metadata_connstring());
        spec.set_protocol(proto_storage_config->mooncake().protocol());
        spec.set_rdma_device(proto_storage_config->mooncake().rdma_device());
        spec.set_master_server_entry(proto_storage_config->mooncake().master_service_entry());
        storage_config.set_storage_spec(std::make_shared<MooncakeStorageSpec>(spec));
        storage_config.set_type(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE);
        break;
    }
    case proto::admin::StorageConfig::kTairMemPool: {
        TairMemPoolStorageSpec spec;
        spec.set_domain(proto_storage_config->tair_mem_pool().domain());
        spec.set_timeout(proto_storage_config->tair_mem_pool().timeout());
        if (proto_storage_config->tair_mem_pool().health_check_timeout() != 0) {
            spec.set_health_check_timeout(proto_storage_config->tair_mem_pool().health_check_timeout());
        }
        spec.set_allocate_concurrency(proto_storage_config->tair_mem_pool().allocate_concurrency());
        spec.set_service_discovery_url(proto_storage_config->tair_mem_pool().service_discovery_url());
        spec.set_skip_confirmed_missing_backend_delete(
            proto_storage_config->tair_mem_pool().skip_confirmed_missing_backend_delete());
        const int32_t media_type = proto_storage_config->tair_mem_pool().media_type();
        spec.set_media_type(media_type < 0 || media_type > std::numeric_limits<uint16_t>::max()
                                ? std::numeric_limits<uint16_t>::max()
                                : static_cast<uint16_t>(media_type));
        storage_config.set_storage_spec(std::make_shared<TairMemPoolStorageSpec>(spec));
        switch (proto_storage_config->storage_type()) {
        case proto::admin::ST_UNSPECIFIED:
        case proto::admin::ST_TAIRMEMPOOL:
            storage_config.set_type(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL);
            break;
        case proto::admin::ST_TAIRMEMPOOL_SSD:
            storage_config.set_type(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD);
            break;
        default:
            storage_config.set_type(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN);
            KVCM_LOG_WARN("tair_mem_pool storage has incompatible storage_type [%d]",
                          static_cast<int>(proto_storage_config->storage_type()));
            break;
        }
        break;
    }
    case proto::admin::StorageConfig::kNfs: {
        NfsStorageSpec spec;
        spec.set_root_path(proto_storage_config->nfs().root_path());
        spec.set_key_count_per_file(proto_storage_config->nfs().key_count_per_file());
        storage_config.set_storage_spec(std::make_shared<NfsStorageSpec>(spec));
        storage_config.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
        break;
    }
    case proto::admin::StorageConfig::kDummy: {
        DummyStorageSpec spec;
        spec.set_root_path(proto_storage_config->dummy().root_path());
        spec.set_key_count_per_file(proto_storage_config->dummy().key_count_per_file());
        storage_config.set_storage_spec(std::make_shared<DummyStorageSpec>(spec));
        storage_config.set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        break;
    }
    case proto::admin::StorageConfig::kEventReport: {
        EventReportStorageSpec spec;
        const auto &v = proto_storage_config->event_report();
        // Proto3 scalar zero means "not supplied" for backward
        // compatibility. Preserve any non-zero value so negative inputs reach
        // StorageConfig validation instead of silently falling back to a
        // valid-looking default.
        if (v.heartbeat_timeout_ms() != 0)
            spec.set_heartbeat_timeout_ms(v.heartbeat_timeout_ms());
        if (v.cleanup_grace_ms() != 0)
            spec.set_cleanup_grace_ms(v.cleanup_grace_ms());
        if (v.liveness_check_interval_ms() != 0)
            spec.set_liveness_check_interval_ms(v.liveness_check_interval_ms());
        if (v.snapshot_min_interval_ms() != 0)
            spec.set_snapshot_min_interval_ms(v.snapshot_min_interval_ms());
        if (v.snapshot_delta_drain_timeout_ms() != 0)
            spec.set_snapshot_delta_drain_timeout_ms(v.snapshot_delta_drain_timeout_ms());
        storage_config.set_storage_spec(std::make_shared<EventReportStorageSpec>(spec));
        DataStorageType event_report_type = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
        ProtoConvert::DataStorageTypeFromProto(proto_storage_config->storage_type(), event_report_type);
        if (!IsEventReportStorageType(event_report_type)) {
            KVCM_LOG_WARN("event_report storage requires storage_type ST_EVENT_REPORT_L1P5 or "
                          "ST_EVENT_REPORT_L2");
            event_report_type = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
        }
        storage_config.set_type(event_report_type);
        break;
    }
    default:
        storage_config.set_type(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN);
        KVCM_LOG_WARN("Unknown storage type in request proto: storage_type should be : threefs, mooncake, "
                      "tair_mem_pool, nfs or dummy");
        break;
    }
}

void ProtoConvert::CacheConfigToProto(const CacheConfig &cache_config_info,
                                      proto::admin::CacheConfig *proto_cache_config) {
    // 转换reclaim_strategy
    auto *reclaim_strategy = proto_cache_config->mutable_reclaim_strategy();
    reclaim_strategy->set_storage_unique_name(cache_config_info.reclaim_strategy()->storage_unique_name());
    reclaim_strategy->set_reclaim_policy(
        static_cast<proto::admin::ReclaimPolicy>(cache_config_info.reclaim_strategy()->reclaim_policy()));

    // 转换trigger_strategy
    auto *trigger_strategy = reclaim_strategy->mutable_trigger_strategy();
    trigger_strategy->set_used_size(cache_config_info.reclaim_strategy()->trigger_strategy().used_size());
    trigger_strategy->set_used_percentage(cache_config_info.reclaim_strategy()->trigger_strategy().used_percentage());

    reclaim_strategy->set_trigger_period_seconds(cache_config_info.reclaim_strategy()->trigger_period_seconds());
    reclaim_strategy->set_reclaim_step_size(cache_config_info.reclaim_strategy()->reclaim_step_size());
    reclaim_strategy->set_reclaim_step_percentage(cache_config_info.reclaim_strategy()->reclaim_step_percentage());
    reclaim_strategy->set_delay_before_delete_ms(cache_config_info.reclaim_strategy()->delay_before_delete_ms());
    reclaim_strategy->set_instance_reclaim_budget_policy(static_cast<proto::admin::InstanceReclaimBudgetPolicy>(
        cache_config_info.reclaim_strategy()->instance_reclaim_budget_policy()));
    reclaim_strategy->set_group_lru_location_read_batch_size(
        cache_config_info.reclaim_strategy()->group_lru_location_read_batch_size());
    reclaim_strategy->set_max_slices_per_group(cache_config_info.reclaim_strategy()->max_slices_per_group());

    // 转换data_storage_strategy (cache_prefer_strategy)
    proto_cache_config->set_data_storage_strategy(
        static_cast<proto::admin::CachePreferStrategy>(cache_config_info.cache_prefer_strategy()));

    // 转换meta_indexer_config
    auto origin_meta_indexer_config = cache_config_info.meta_indexer_config();
    if (cache_config_info.meta_indexer_config()) {
        auto *meta_indexer_config = proto_cache_config->mutable_meta_indexer_config();
        meta_indexer_config->set_max_key_count(origin_meta_indexer_config->GetMaxKeyCount());
        meta_indexer_config->set_mutex_shard_num(origin_meta_indexer_config->GetMutexShardNum());
        meta_indexer_config->set_batch_key_size(origin_meta_indexer_config->GetBatchKeySize());
        meta_indexer_config->mutable_persist_metadata_interval_time_ms()->set_value(
            origin_meta_indexer_config->GetPersistMetaDataIntervalTimeMs());

        // 转换meta_storage_backend_config
        auto origin_meta_storage_backend_config = origin_meta_indexer_config->GetMetaStorageBackendConfig();
        if (cache_config_info.meta_indexer_config()->GetMetaStorageBackendConfig()) {
            auto *meta_storage_backend_config = meta_indexer_config->mutable_meta_storage_backend_config();
            meta_storage_backend_config->set_storage_type(origin_meta_storage_backend_config->GetStorageType());
            meta_storage_backend_config->set_storage_uri(origin_meta_storage_backend_config->GetStorageUri());
            meta_storage_backend_config->set_memory_primary(origin_meta_storage_backend_config->GetMemoryPrimary());
            meta_storage_backend_config->mutable_force_deleting_async_enqueue()->set_value(
                origin_meta_storage_backend_config->GetForceDeletingAsyncEnqueue());
        }

        // Preserve only the values compared by legacy bootstrap; search cache remains disabled.
        proto::admin::MetaCachePolicyConfig *legacy_policy = meta_indexer_config->mutable_meta_cache_policy_config();
        legacy_policy->set_type("LRU");
        legacy_policy->set_capacity(origin_meta_indexer_config->GetLegacySearchCacheCapacity());
        legacy_policy->set_cache_shard_bits(origin_meta_indexer_config->GetLegacySearchCacheShardBits());
        legacy_policy->set_high_pri_pool_ratio(0.0);
    }

    // 转换migration_config
    auto *migration_config = proto_cache_config->mutable_migration_config();
    migration_config->mutable_copy_max_concurrency()->set_value(cache_config_info.migration_copy_max_concurrency());
    migration_config->mutable_async_copy_max_concurrency()->set_value(
        cache_config_info.migration_async_copy_max_concurrency());
    migration_config->set_mark_clear_policy(
        static_cast<proto::admin::MigrationMarkClearPolicy>(cache_config_info.migration_mark_clear_policy()));
    migration_config->set_copy_execution_mode(
        static_cast<proto::admin::MigrationCopyExecutionMode>(cache_config_info.migration_copy_execution_mode()));
    migration_config->mutable_copy_max_inflight_bytes()->set_value(
        cache_config_info.migration_copy_max_inflight_bytes());
    migration_config->mutable_copy_operation_deadline_ms()->set_value(
        cache_config_info.migration_copy_operation_deadline_ms());
    migration_config->mutable_copy_poll_initial_interval_ms()->set_value(
        cache_config_info.migration_copy_poll_initial_interval_ms());
    migration_config->mutable_copy_poll_max_interval_ms()->set_value(
        cache_config_info.migration_copy_poll_max_interval_ms());
    migration_config->mutable_copy_connect_timeout_ms()->set_value(
        cache_config_info.migration_copy_connect_timeout_ms());
    migration_config->mutable_copy_submit_timeout_ms()->set_value(
        cache_config_info.migration_copy_submit_timeout_ms());
    migration_config->mutable_copy_query_timeout_ms()->set_value(
        cache_config_info.migration_copy_query_timeout_ms());
    for (const auto &migration_strategy : cache_config_info.migration_strategies()) {
        if (migration_strategy == nullptr) {
            continue;
        }
        auto *proto_migration_strategy = migration_config->add_strategies();
        proto_migration_strategy->set_source_storage_name(migration_strategy->source_storage_name());
        proto_migration_strategy->set_target_storage_name(migration_strategy->target_storage_name());
        proto_migration_strategy->set_trigger_threshold(migration_strategy->trigger_threshold());
        auto *method_configs = proto_migration_strategy->mutable_method_configs();
        method_configs->mutable_copy()->set_enabled(migration_strategy->methods().copy().enabled());
        method_configs->mutable_mark()->set_enabled(migration_strategy->methods().mark().enabled());
        method_configs->mutable_mark()->mutable_timeout_ms()->set_value(
            migration_strategy->methods().mark().timeout_ms());
        proto_migration_strategy->set_retention(
            static_cast<proto::admin::MigrationRetention>(migration_strategy->retention()));
    }
}

void ProtoConvert::CacheConfigFromProto(const proto::admin::CacheConfig *proto_cache_config,
                                        CacheConfig &cache_config_info) {
    // 转换reclaim_strategy
    std::shared_ptr<CacheReclaimStrategy> reclaim_strategy = std::make_shared<CacheReclaimStrategy>();
    reclaim_strategy->set_storage_unique_name(proto_cache_config->reclaim_strategy().storage_unique_name());
    reclaim_strategy->set_reclaim_policy(
        static_cast<ReclaimPolicy>(proto_cache_config->reclaim_strategy().reclaim_policy()));

    // 转换trigger_strategy
    TriggerStrategy trigger_strategy;
    trigger_strategy.set_used_size(proto_cache_config->reclaim_strategy().trigger_strategy().used_size());
    trigger_strategy.set_used_percentage(proto_cache_config->reclaim_strategy().trigger_strategy().used_percentage());
    reclaim_strategy->set_trigger_strategy(trigger_strategy);

    reclaim_strategy->set_trigger_period_seconds(proto_cache_config->reclaim_strategy().trigger_period_seconds());
    reclaim_strategy->set_reclaim_step_size(proto_cache_config->reclaim_strategy().reclaim_step_size());
    reclaim_strategy->set_reclaim_step_percentage(proto_cache_config->reclaim_strategy().reclaim_step_percentage());
    reclaim_strategy->set_delay_before_delete_ms(proto_cache_config->reclaim_strategy().delay_before_delete_ms());
    reclaim_strategy->set_group_lru_location_read_batch_size(
        proto_cache_config->reclaim_strategy().group_lru_location_read_batch_size());
    reclaim_strategy->set_max_slices_per_group(proto_cache_config->reclaim_strategy().max_slices_per_group());
    if (proto_cache_config->reclaim_strategy().instance_reclaim_budget_policy_presence_case() ==
        proto::admin::CacheReclaimStrategy::kInstanceReclaimBudgetPolicy) {
        reclaim_strategy->set_instance_reclaim_budget_policy(static_cast<InstanceReclaimBudgetPolicy>(
            proto_cache_config->reclaim_strategy().instance_reclaim_budget_policy()));
    }

    cache_config_info.set_reclaim_strategy(reclaim_strategy);

    // 转换data_storage_strategy (cache_prefer_strategy)
    cache_config_info.set_cache_prefer_strategy(
        static_cast<CachePreferStrategy>(proto_cache_config->data_storage_strategy()));
    const auto &proto_migration_config = proto_cache_config->migration_config();
    if (proto_migration_config.has_copy_max_concurrency()) {
        cache_config_info.set_migration_copy_max_concurrency(proto_migration_config.copy_max_concurrency().value());
    } else {
        cache_config_info.set_migration_copy_max_concurrency(CacheConfig::kDefaultMigrationCopyMaxConcurrency);
    }
    cache_config_info.set_migration_async_copy_max_concurrency(
        proto_migration_config.has_async_copy_max_concurrency()
            ? proto_migration_config.async_copy_max_concurrency().value()
            : MigrationConfig::kDefaultAsyncCopyMaxConcurrency);
    cache_config_info.set_migration_mark_clear_policy(
        static_cast<MigrationMarkClearPolicy>(proto_migration_config.mark_clear_policy()));
    cache_config_info.set_migration_copy_execution_mode(
        static_cast<MigrationCopyExecutionMode>(proto_migration_config.copy_execution_mode()));
    cache_config_info.set_migration_copy_max_inflight_bytes(
        proto_migration_config.has_copy_max_inflight_bytes()
            ? proto_migration_config.copy_max_inflight_bytes().value()
            : MigrationConfig::kDefaultCopyMaxInflightBytes);
    cache_config_info.set_migration_copy_operation_deadline_ms(
        proto_migration_config.has_copy_operation_deadline_ms()
            ? proto_migration_config.copy_operation_deadline_ms().value()
            : MigrationConfig::kDefaultCopyOperationDeadlineMs);
    cache_config_info.set_migration_copy_poll_initial_interval_ms(
        proto_migration_config.has_copy_poll_initial_interval_ms()
            ? proto_migration_config.copy_poll_initial_interval_ms().value()
            : MigrationConfig::kDefaultCopyPollInitialIntervalMs);
    cache_config_info.set_migration_copy_poll_max_interval_ms(
        proto_migration_config.has_copy_poll_max_interval_ms()
            ? proto_migration_config.copy_poll_max_interval_ms().value()
            : MigrationConfig::kDefaultCopyPollMaxIntervalMs);
    cache_config_info.set_migration_copy_connect_timeout_ms(
        proto_migration_config.has_copy_connect_timeout_ms()
            ? proto_migration_config.copy_connect_timeout_ms().value()
            : MigrationConfig::kDefaultCopyConnectTimeoutMs);
    cache_config_info.set_migration_copy_submit_timeout_ms(
        proto_migration_config.has_copy_submit_timeout_ms()
            ? proto_migration_config.copy_submit_timeout_ms().value()
            : MigrationConfig::kDefaultCopySubmitTimeoutMs);
    cache_config_info.set_migration_copy_query_timeout_ms(
        proto_migration_config.has_copy_query_timeout_ms()
            ? proto_migration_config.copy_query_timeout_ms().value()
            : MigrationConfig::kDefaultCopyQueryTimeoutMs);

    // 转换meta_indexer_config
    auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
    meta_indexer_config->SetMaxKeyCount(proto_cache_config->meta_indexer_config().max_key_count());
    meta_indexer_config->SetMutexShardNum(proto_cache_config->meta_indexer_config().mutex_shard_num());
    meta_indexer_config->SetBatchKeySize(proto_cache_config->meta_indexer_config().batch_key_size());
    if (proto_cache_config->meta_indexer_config().has_persist_metadata_interval_time_ms()) {
        meta_indexer_config->SetPersistMetaDataIntervalTimeMs(
            proto_cache_config->meta_indexer_config().persist_metadata_interval_time_ms().value());
    }

    // 转换meta_storage_backend_config
    const auto &proto_meta_storage_backend_config =
        proto_cache_config->meta_indexer_config().meta_storage_backend_config();
    auto meta_storage_backend_config = std::make_shared<MetaStorageBackendConfig>();
    meta_storage_backend_config->SetStorageType(proto_meta_storage_backend_config.storage_type());
    meta_storage_backend_config->SetStorageUri(proto_meta_storage_backend_config.storage_uri());
    meta_storage_backend_config->SetMemoryPrimary(proto_meta_storage_backend_config.memory_primary());
    if (proto_meta_storage_backend_config.has_force_deleting_async_enqueue()) {
        meta_storage_backend_config->SetForceDeletingAsyncEnqueue(
            proto_meta_storage_backend_config.force_deleting_async_enqueue().value());
    }
    meta_indexer_config->SetMetaStorageBackendConfig(meta_storage_backend_config);

    if (proto_cache_config->meta_indexer_config().has_meta_cache_policy_config()) {
        const proto::admin::MetaCachePolicyConfig &legacy =
            proto_cache_config->meta_indexer_config().meta_cache_policy_config();
        meta_indexer_config->SetLegacySearchCacheCapacity(legacy.capacity());
        meta_indexer_config->SetLegacySearchCacheShardBits(legacy.cache_shard_bits());
    }

    cache_config_info.set_meta_indexer_config(meta_indexer_config);

    // 转换migration_config.strategies
    std::vector<std::shared_ptr<MigrationStrategy>> migration_strategies;
    migration_strategies.reserve(proto_migration_config.strategies_size());
    for (const auto &proto_migration_strategy : proto_migration_config.strategies()) {
        auto migration_strategy = std::make_shared<MigrationStrategy>();
        migration_strategy->set_source_storage_name(proto_migration_strategy.source_storage_name());
        migration_strategy->set_target_storage_name(proto_migration_strategy.target_storage_name());
        migration_strategy->set_trigger_threshold(proto_migration_strategy.trigger_threshold());
        MigrationMethods methods;
        methods.mutable_copy().set_enabled(proto_migration_strategy.method_configs().copy().enabled());
        methods.mutable_mark().set_enabled(proto_migration_strategy.method_configs().mark().enabled());
        if (proto_migration_strategy.method_configs().mark().has_timeout_ms()) {
            methods.mutable_mark().set_timeout_ms(
                proto_migration_strategy.method_configs().mark().timeout_ms().value());
        } else {
            methods.mutable_mark().set_timeout_ms(MigrationMarkMethod::kDefaultTimeoutMs);
        }
        migration_strategy->set_methods(methods);
        migration_strategy->set_retention(static_cast<MigrationRetention>(proto_migration_strategy.retention()));
        migration_strategies.push_back(migration_strategy);
    }
    cache_config_info.set_migration_strategies(migration_strategies);
}

void ProtoConvert::InstanceGroupToProto(const InstanceGroup &instance_group_info,
                                        proto::admin::InstanceGroup *proto_instance_group) {
    proto_instance_group->set_name(instance_group_info.name());
    for (const auto &candidate : instance_group_info.storage_candidates()) {
        proto_instance_group->add_storage_candidates(candidate);
    }
    proto_instance_group->set_global_quota_group_name(instance_group_info.global_quota_group_name());
    proto_instance_group->set_max_instance_count(instance_group_info.max_instance_count());

    auto *quota = proto_instance_group->mutable_quota();
    quota->set_capacity(instance_group_info.quota().capacity());

    // 处理quota_config - proto中是repeated字段
    const auto &quota_configs = instance_group_info.quota().quota_config();
    for (const auto &quota_config : quota_configs) {
        auto *proto_quota_config = quota->add_quota_config();
        proto_quota_config->set_storage_type(static_cast<proto::admin::StorageType>(quota_config.storage_spec()));
        proto_quota_config->set_capacity(quota_config.capacity());
        if (quota_config.automatic()) {
            proto_quota_config->set_mode(quota_config.mode());
            proto_quota_config->set_ratio(quota_config.ratio());
        }
    }

    // 处理cache_config
    if (instance_group_info.cache_config()) {
        auto *cache_config = proto_instance_group->mutable_cache_config();
        CacheConfigToProto(*instance_group_info.cache_config(), cache_config);
    }

    proto_instance_group->set_user_data(instance_group_info.user_data());
    proto_instance_group->set_version(instance_group_info.version());
    proto_instance_group->set_extra_info(instance_group_info.extra_info());
    for (const auto &candidate : instance_group_info.event_report_storage_candidates()) {
        proto_instance_group->add_event_report_storage_candidates(candidate);
    }
    proto_instance_group->set_revisit_interval_buckets(instance_group_info.revisit_interval_buckets_raw());
    proto_instance_group->mutable_empty_instance_idle_timeout_seconds()->set_value(
        instance_group_info.empty_instance_idle_timeout_seconds());
    proto_instance_group->set_adaptive_reclaim_locations_scale(instance_group_info.adaptive_reclaim_locations_scale());
    proto_instance_group->set_adaptive_reclaim_bytes_scale(instance_group_info.adaptive_reclaim_bytes_scale());
    proto_instance_group->set_adaptive_reclaim_decay_factor(instance_group_info.adaptive_reclaim_decay_factor());
    proto_instance_group->set_adaptive_reclaim_enabled(instance_group_info.adaptive_reclaim_enabled());
    proto_instance_group->set_gc_deleting_cleanup_enabled(instance_group_info.gc_deleting_cleanup_enabled());
}
void ProtoConvert::InstanceGroupFromProto(const proto::admin::InstanceGroup *proto_instance_group,
                                          InstanceGroup &instance_group_info) {
    instance_group_info.set_name(proto_instance_group->name());
    std::vector<std::string> storage_candidates(proto_instance_group->storage_candidates().begin(),
                                                proto_instance_group->storage_candidates().end());
    instance_group_info.set_storage_candidates(storage_candidates);
    instance_group_info.set_global_quota_group_name(proto_instance_group->global_quota_group_name());
    instance_group_info.set_max_instance_count(proto_instance_group->max_instance_count());

    InstanceGroupQuota quota;
    quota.set_capacity(proto_instance_group->quota().capacity());

    // 处理quota_config - proto中是repeated字段
    std::vector<QuotaConfig> quota_configs;
    for (const auto &proto_quota_config : proto_instance_group->quota().quota_config()) {
        QuotaConfig quota_config;
        DataStorageType data_storage_type;
        auto storage_type = proto_quota_config.storage_type();
        DataStorageTypeFromProto(storage_type, data_storage_type);
        quota_config.set_storage_type(data_storage_type);
        quota_config.set_capacity(proto_quota_config.capacity());
        quota_config.set_mode(proto_quota_config.mode().empty() ? "fixed" : proto_quota_config.mode());
        quota_config.set_ratio(proto_quota_config.ratio());
        quota_configs.push_back(quota_config);
    }
    quota.set_quota_config(quota_configs);

    instance_group_info.set_quota(quota);

    // 处理cache_config
    if (proto_instance_group->has_cache_config()) {
        auto cache_config = std::make_shared<CacheConfig>();
        CacheConfigFromProto(&proto_instance_group->cache_config(), *cache_config);
        instance_group_info.set_cache_config(cache_config);
    }

    instance_group_info.set_user_data(proto_instance_group->user_data());
    instance_group_info.set_version(proto_instance_group->version());
    instance_group_info.set_extra_info(proto_instance_group->extra_info());
    std::vector<std::string> event_report_storage_candidates(
        proto_instance_group->event_report_storage_candidates().begin(),
        proto_instance_group->event_report_storage_candidates().end());
    instance_group_info.set_event_report_storage_candidates(event_report_storage_candidates);
    instance_group_info.set_revisit_interval_buckets(proto_instance_group->revisit_interval_buckets());
    if (proto_instance_group->has_empty_instance_idle_timeout_seconds()) {
        instance_group_info.set_empty_instance_idle_timeout_seconds(
            proto_instance_group->empty_instance_idle_timeout_seconds().value());
    }
    instance_group_info.set_adaptive_reclaim_locations_scale(proto_instance_group->adaptive_reclaim_locations_scale());
    instance_group_info.set_adaptive_reclaim_bytes_scale(proto_instance_group->adaptive_reclaim_bytes_scale());
    instance_group_info.set_adaptive_reclaim_decay_factor(proto_instance_group->adaptive_reclaim_decay_factor());
    instance_group_info.set_adaptive_reclaim_enabled(
        proto_instance_group->adaptive_reclaim_enabled_presence_case() ==
                proto::admin::InstanceGroup::kAdaptiveReclaimEnabled
            ? proto_instance_group->adaptive_reclaim_enabled()
            : true);
    instance_group_info.set_gc_deleting_cleanup_enabled(
        proto_instance_group->gc_deleting_cleanup_enabled_presence_case() ==
                proto::admin::InstanceGroup::kGcDeletingCleanupEnabled
            ? proto_instance_group->gc_deleting_cleanup_enabled()
            : true);
}

void ProtoConvert::AccountFromProto(const proto::admin::Account *proto_account, Account &account_info) {
    account_info.set_user_name(proto_account->user_name());
    switch (proto_account->role()) {
    case proto::admin::ROLE_USER:
        account_info.set_role(AccountRole::ROLE_USER);
        break;
    case proto::admin::ROLE_ADMIN:
        account_info.set_role(AccountRole::ROLE_ADMIN);
        break;
    default:
        account_info.set_role(AccountRole::ROLE_USER); // 默认值
        break;
    }
}
void ProtoConvert::AccountToProto(const Account &account_info, proto::admin::Account *proto_account) {
    proto_account->set_user_name(account_info.user_name());
    switch (account_info.role()) {
    case AccountRole::ROLE_USER:
        proto_account->set_role(proto::admin::ROLE_USER);
        break;
    case AccountRole::ROLE_ADMIN:
        proto_account->set_role(proto::admin::ROLE_ADMIN);
        break;
    default:
        proto_account->set_role(proto::admin::ROLE_USER); // 默认值
        break;
    }
}
} // namespace kv_cache_manager
