import argparse
import math
from ..common.json_data import *
from ..common.common_args import *


class StorageQuota(JsonData):
    def __init__(self,
                 s_type: str,
                 capacity: int = 0,
                 mode: str = "fixed",
                 ratio: float = None):
        self._type = s_type
        self._capacity = capacity
        self._mode = mode
        self._ratio = ratio
        self.check()

    def to_json_data(self) -> dict:
        if self._mode == "auto":
            return {"storage_type": self._type, "mode": "auto", "ratio": self._ratio}
        return {"storage_type": self._type, "capacity": self._capacity}

    def check(self) -> bool:
        _type = self._type.upper()
        supported_types = [
            "ST_3FS",
            "ST_VCNS_3FS",
            "ST_MOONCAKE",
            "ST_DUMMY",
            "ST_TAIRMEMPOOL",
            "ST_TAIRMEMPOOL_SSD",
            "ST_NFS",
            "ST_EVENT_REPORT_L1P5",
            "ST_EVENT_REPORT_L2",
        ]
        if _type not in supported_types:
            raise RuntimeError(
                f"storage type {self._type} invalid, support {'|'.join(supported_types)}")
        self._type = _type
        if self._mode not in ("fixed", "auto"):
            raise RuntimeError("StorageQuota mode must be fixed or auto")
        if self._mode == "auto" and (type(self._ratio) not in (int, float) or not 0 < self._ratio <= 1):
            raise RuntimeError("StorageQuota ratio must be in (0, 1]")
        return True

    @classmethod
    def from_json_data(cls, json_data: dict):
        if JsonData.expect_exist("storage_type", json_data, str):
            s_type = json_data["storage_type"]
        capacity = int(json_data.get("capacity", 0))
        return cls(s_type, capacity, json_data.get("mode") or "fixed", json_data.get("ratio"))


def split_storage_quotas_value(value: str):
    storage_quota_strs = split_strs(value, ';')
    result = []
    for storage_quota_str in storage_quota_strs:
        storage_quota_str_split = split_strs(storage_quota_str)
        if len(storage_quota_str_split) not in (2, 3):
            raise argparse.ArgumentTypeError(f"Invalid storage_quota format: expected 'type,capacity', got '{value}'")
        s_type, capacity_str = storage_quota_str_split[:2]
        if capacity_str == "auto":
            if len(storage_quota_str_split) != 3:
                raise argparse.ArgumentTypeError("auto quota expects type,auto,ratio")
            result.append(StorageQuota(s_type, mode="auto", ratio=float(storage_quota_str_split[2])))
        else:
            if len(storage_quota_str_split) != 2:
                raise argparse.ArgumentTypeError("fixed quota expects type,capacity")
            capacity = int(capacity_str)
            if capacity < 0:
                raise argparse.ArgumentTypeError("fixed storage quota capacity must be non-negative")
            result.append(StorageQuota(s_type, capacity))
    return result


class InstanceGroupQuota(JsonData):
    def __init__(self,
                 capacity: int,
                 storage_qoutas):
        self._capacity = capacity
        self._storage_qoutas = storage_qoutas
        self.check()

    def to_json_data(self) -> dict:
        quota_configs = []
        for storage_quota in self._storage_qoutas:
            quota_configs.append(storage_quota.to_json_data())
        return {
            "capacity": self._capacity,
            "quota_config": quota_configs
        }

    def check(self) -> bool:
        if self._capacity < -1:
            raise RuntimeError("InstanceGroupQuota capacity must be >= -1")
        for storage_qouta in self._storage_qoutas:
            storage_qouta.check()
        return True

    @classmethod
    def from_json_data(cls, json_data: dict):
        capacity = int(json_data.get("capacity", 0))
        storage_qoutas = [StorageQuota.from_json_data(item) for item in json_data.get("quota_config", [])]
        return cls(capacity, storage_qoutas)


class ReclaimStrategy(JsonData):
    def __init__(self,
                 storage_unique_name: str = "",
                 reclaim_policy: str = "POLICY_LRU",  # POLICY_LRU|POLICY_LFU|POLICY_TTL
                 trigger_used_percentage: float = 0.8,
                 trigger_used_size: int = 0,
                 trigger_period_seconds: int = 0,
                 reclaim_step_size: int = 0,
                 reclaim_step_percentage: float = 0.0,
                 delay_before_delete_ms: int = 1000,
                 instance_reclaim_budget_policy: str = "GROUP_LRU",
                 group_lru_location_read_batch_size: int = 0,
                 max_slices_per_group: int = 0,
                 ):
        self._storage_unique_name = storage_unique_name
        self._reclaim_policy = reclaim_policy
        self._trigger_used_percentage = trigger_used_percentage
        self._trigger_used_size = trigger_used_size
        self._trigger_period_seconds = trigger_period_seconds
        self._reclaim_step_size = reclaim_step_size
        self._reclaim_step_percentage = reclaim_step_percentage
        self._delay_before_delete_ms = delay_before_delete_ms
        self._instance_reclaim_budget_policy = instance_reclaim_budget_policy
        self._group_lru_location_read_batch_size = group_lru_location_read_batch_size
        self._max_slices_per_group = max_slices_per_group
        self.check()

    def to_json_data(self) -> dict:
        data = {
            "storage_unique_name": self._storage_unique_name,
            "reclaim_policy": self._reclaim_policy,
            "trigger_strategy": {
                "used_size": self._trigger_used_size,
                "used_percentage": self._trigger_used_percentage
            },
            "trigger_period_seconds": self._trigger_period_seconds,
            "reclaim_step_size": self._reclaim_step_size,
            "reclaim_step_percentage": self._reclaim_step_percentage,
            "delay_before_delete_ms": self._delay_before_delete_ms,
            "instance_reclaim_budget_policy": self._instance_reclaim_budget_policy,
        }
        if self._group_lru_location_read_batch_size:
            data["group_lru_location_read_batch_size"] = self._group_lru_location_read_batch_size
        if self._max_slices_per_group:
            data["max_slices_per_group"] = self._max_slices_per_group
        return data

    def check(self) -> bool:
        _reclaim_policy = self._reclaim_policy.upper()
        if _reclaim_policy not in ["POLICY_UNSPECIFIED", "POLICY_LRU", "POLICY_LFU", "POLICY_TTL"]:
            raise RuntimeError(f"reclaim_policy {_reclaim_policy} invalid")
        self._reclaim_policy = _reclaim_policy
        if not isinstance(self._instance_reclaim_budget_policy, str):
            raise RuntimeError("instance_reclaim_budget_policy must be a string")
        self._instance_reclaim_budget_policy = self._instance_reclaim_budget_policy.strip().upper()
        if self._instance_reclaim_budget_policy not in ("USAGE_PROPORTIONAL", "FIXED_PER_INSTANCE", "GROUP_LRU"):
            raise RuntimeError(
                "instance_reclaim_budget_policy must be USAGE_PROPORTIONAL, FIXED_PER_INSTANCE or GROUP_LRU")
        if (self._instance_reclaim_budget_policy == "GROUP_LRU" and
                self._reclaim_policy not in ("POLICY_UNSPECIFIED", "POLICY_LRU")):
            raise RuntimeError("GROUP_LRU requires POLICY_LRU or POLICY_UNSPECIFIED")
        size = self._group_lru_location_read_batch_size
        if type(size) is not int or not 0 <= size <= 65536:
            raise RuntimeError("group_lru_location_read_batch_size must be an integer in [0, 65536]")
        if type(self._max_slices_per_group) is not int or not 0 <= self._max_slices_per_group <= 64:
            raise RuntimeError("max_slices_per_group must be an integer in [0, 64]")
        return True

    @classmethod
    def from_json_data(cls, json_data: dict):
        if JsonData.expect_exist("storage_unique_name", json_data, str):
            storage_unique_name = json_data["storage_unique_name"]
        if JsonData.expect_exist("reclaim_policy", json_data, str):
            reclaim_policy = json_data["reclaim_policy"]
        if JsonData.expect_exist("trigger_strategy", json_data, dict):
            trigger_strategy = json_data["trigger_strategy"]
            if JsonData.expect_exist("used_percentage", trigger_strategy, (float, int)):
                trigger_used_percentage = float(trigger_strategy["used_percentage"])
            if JsonData.expect_exist("used_size", trigger_strategy, (str, int)):
                trigger_used_size = int(trigger_strategy["used_size"])
        if JsonData.expect_exist("trigger_period_seconds", json_data, (str, int)):
            trigger_period_seconds = int(json_data["trigger_period_seconds"])
        if JsonData.expect_exist("reclaim_step_size", json_data, (str, int)):
            reclaim_step_size = int(json_data["reclaim_step_size"])
        if JsonData.expect_exist("reclaim_step_percentage", json_data, (float, int)):
            reclaim_step_percentage = float(json_data["reclaim_step_percentage"])
        if JsonData.expect_exist("delay_before_delete_ms", json_data, (str, int)):
            delay_before_delete_ms = int(json_data["delay_before_delete_ms"])
        instance_reclaim_budget_policy = "GROUP_LRU"
        if JsonData.maybe_exist("instance_reclaim_budget_policy", json_data, str):
            instance_reclaim_budget_policy = json_data["instance_reclaim_budget_policy"]
        return cls(
            storage_unique_name,
            reclaim_policy,
            trigger_used_percentage,
            trigger_used_size,
            trigger_period_seconds,
            reclaim_step_size,
            reclaim_step_percentage,
            delay_before_delete_ms,
            instance_reclaim_budget_policy,
            json_data.get("group_lru_location_read_batch_size", 0),
            json_data.get("max_slices_per_group", 0))


def instance_reclaim_budget_policy_value(value: str) -> str:
    if not isinstance(value, str):
        raise argparse.ArgumentTypeError("instance_reclaim_budget_policy must be a string")
    normalized = value.strip().upper()
    if normalized in ("USAGE_PROPORTIONAL", "FIXED_PER_INSTANCE", "GROUP_LRU"):
        return normalized
    raise argparse.ArgumentTypeError(
        "instance_reclaim_budget_policy must be USAGE_PROPORTIONAL, FIXED_PER_INSTANCE or GROUP_LRU")


class MetaStorageBackendConfig(JsonData):
    def __init__(self,
                 storage_type: str = "local",  # local|redis|cached
                 storage_uri: str = "",  # if set empty, no persistence
                 memory_primary: bool = False,
                 force_deleting_async_enqueue: bool = True):
        self._storage_type = storage_type
        self._storage_uri = storage_uri
        self._memory_primary = memory_primary
        self._force_deleting_async_enqueue = force_deleting_async_enqueue
        self.check()

    def to_json_data(self) -> dict:
        return {
            "storage_type": self._storage_type,
            "storage_uri": self._storage_uri,
            "memory_primary": self._memory_primary,
            "force_deleting_async_enqueue": self._force_deleting_async_enqueue
        }

    def check(self) -> bool:
        _storage_type = self._storage_type.lower()
        if not isinstance(self._memory_primary, bool):
            raise RuntimeError("memory_primary must be a boolean")
        if not isinstance(self._force_deleting_async_enqueue, bool):
            raise RuntimeError("force_deleting_async_enqueue must be a boolean")
        if _storage_type not in ["local", "redis", "cached"]:
            raise RuntimeError(f"MetaStorageBackendConfig type {_storage_type} invalid, support local|redis|cached")
        self._storage_type = _storage_type

    @classmethod
    def from_json_data(cls, json_data: dict):
        if JsonData.expect_exist("storage_type", json_data, str):
            storage_type = json_data["storage_type"]
        if JsonData.expect_exist("storage_uri", json_data, str):
            storage_uri = json_data["storage_uri"]
        return cls(storage_type,
                   storage_uri,
                   json_data.get("memory_primary", False),
                   json_data.get("force_deleting_async_enqueue", True))


def meta_storage_backend_config_value(value: str):
    config_strs = split_strs(value)
    if len(config_strs) == 1:
        return MetaStorageBackendConfig(config_strs[0])
    if len(config_strs) == 2:
        return MetaStorageBackendConfig(config_strs[0], config_strs[1])
    if len(config_strs) == 3 and config_strs[2].lower() in ("true", "false"):
        return MetaStorageBackendConfig(config_strs[0], config_strs[1], config_strs[2].lower() == "true")
    if (len(config_strs) == 4 and config_strs[2].lower() in ("true", "false")
            and config_strs[3].lower() in ("true", "false")):
        return MetaStorageBackendConfig(config_strs[0],
                                        config_strs[1],
                                        config_strs[2].lower() == "true",
                                        config_strs[3].lower() == "true")
    raise argparse.ArgumentTypeError(
        "Invalid config value, expect 'type', 'type,uri', 'type,uri,true|false' or "
        f"'type,uri,true|false,true|false', got '{value}'")


class MetaIndexerConfig(JsonData):
    def __init__(self,
                 max_key_count: int = 1 * 1000 * 1000 * 1000,
                 mutex_shard_num: int = 512,
                 batch_key_size: int = 128,
                 meta_storage_backend_config: MetaStorageBackendConfig = MetaStorageBackendConfig()):
        self._max_key_count = max_key_count
        self._mutex_shard_num = mutex_shard_num
        self._batch_key_size = batch_key_size
        self._meta_storage_backend_config = meta_storage_backend_config
        self._legacy_search_cache_capacity = 10 * 1024
        self._legacy_search_cache_shard_bits = 6
        self.check()

    def to_json_data(self) -> dict:
        return {
            "max_key_count": self._max_key_count,
            "mutex_shard_num": self._mutex_shard_num,
            "batch_key_size": self._batch_key_size,
            "meta_storage_backend_config": self._meta_storage_backend_config.to_json_data(),
            "meta_cache_policy_config": {
                "type": "LRU",
                "capacity": self._legacy_search_cache_capacity,
                "cache_shard_bits": self._legacy_search_cache_shard_bits,
                "high_pri_pool_ratio": 0.0,
            }
        }

    def check(self) -> bool:
        self._meta_storage_backend_config.check()

    @classmethod
    def from_json_data(cls, json_data: dict):
        if JsonData.expect_exist("max_key_count", json_data, (str, int)):
            max_key_count = int(json_data["max_key_count"])
        if JsonData.expect_exist("mutex_shard_num", json_data, (str, int)):
            mutex_shard_num = int(json_data["mutex_shard_num"])
        if JsonData.expect_exist("batch_key_size", json_data, (str, int)):
            batch_key_size = int(json_data["batch_key_size"])
        if JsonData.expect_exist("meta_storage_backend_config", json_data, dict):
            meta_storage_backend_config = MetaStorageBackendConfig.from_json_data(
                json_data["meta_storage_backend_config"])
        config = cls(
            max_key_count,
            mutex_shard_num,
            batch_key_size,
            meta_storage_backend_config)
        legacy = json_data.get("meta_cache_policy_config") or {}
        config._legacy_search_cache_capacity = int(legacy.get("capacity", config._legacy_search_cache_capacity))
        config._legacy_search_cache_shard_bits = int(legacy.get("cache_shard_bits", config._legacy_search_cache_shard_bits))
        return config


class CacheConfig(JsonData):
    def __init__(self,
                 data_storage_strategy: str = "CPS_PREFER_3FS",
                 reclaim_strategy: ReclaimStrategy = ReclaimStrategy(),
                 meta_indexer_config: MetaIndexerConfig = MetaIndexerConfig(),
                 migration_config: dict = None):
        self._data_storage_strategy = data_storage_strategy
        self._reclaim_strategy = reclaim_strategy
        self._meta_indexer_config = meta_indexer_config
        # UpdateInstanceGroup replaces the whole group. Keep migration settings opaque to the CLI.
        self._migration_config = migration_config
        self.check()

    def to_json_data(self) -> dict:
        data = {
            "reclaim_strategy": self._reclaim_strategy.to_json_data(),
            "data_storage_strategy": self._data_storage_strategy,
            "meta_indexer_config": self._meta_indexer_config.to_json_data()
        }
        if self._migration_config is not None:
            data["migration_config"] = self._migration_config
        return data

    def check(self) -> bool:
        _data_storage_strategy = self._data_storage_strategy.upper()
        valid_strategies = [
            "CPS_ALWAYS_3FS", "CPS_PREFER_3FS",
            "CPS_ALWAYS_TAIR_MEMPOOL", "CPS_PREFER_TAIR_MEMPOOL",
            "CPS_ALWAYS_TAIR_MEMPOOL_SSD", "CPS_PREFER_TAIR_MEMPOOL_SSD",
            "CPS_ALWAYS_VCNS_3FS", "CPS_PREFER_VCNS_3FS",
        ]
        if _data_storage_strategy not in valid_strategies:
            raise RuntimeError(
                f"data_storage_strategy {_data_storage_strategy} invalid, support { '|'.join(valid_strategies) }")
        self._data_storage_strategy = _data_storage_strategy
        self._reclaim_strategy.check()
        self._meta_indexer_config.check()

    @classmethod
    def from_json_data(cls, json_data: dict):
        if JsonData.expect_exist("data_storage_strategy", json_data, str):
            data_storage_strategy = json_data["data_storage_strategy"]
        if JsonData.expect_exist("reclaim_strategy", json_data, dict):
            reclaim_strategy = ReclaimStrategy.from_json_data(json_data["reclaim_strategy"])
        if JsonData.expect_exist("meta_indexer_config", json_data, dict):
            meta_indexer_config = MetaIndexerConfig.from_json_data(json_data["meta_indexer_config"])
        return cls(data_storage_strategy, reclaim_strategy, meta_indexer_config, json_data.get("migration_config"))


# Aligned with server-side StringUtil::ParseBucketBoundaries: comma separated,
# each token must fully parse to a finite positive number, strictly ascending.
def parse_bucket_boundaries(value: str):
    boundaries = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            raise ValueError(f"empty token in bucket boundaries: '{value}'")
        try:
            number = float(token)
        except ValueError as exc:
            raise ValueError(f"invalid number '{token}' in bucket boundaries: '{value}'") from exc
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"bucket boundary '{token}' must be a finite positive number: '{value}'")
        if boundaries and number <= boundaries[-1]:
            raise ValueError(f"bucket boundaries must be strictly ascending: '{value}'")
        boundaries.append(number)
    return boundaries


def revisit_interval_buckets_value(value: str) -> str:
    if value == "":
        return ""  # empty means server-side default buckets
    try:
        parse_bucket_boundaries(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid revisit_interval_buckets: {exc}") from exc
    return ",".join(token.strip() for token in value.split(","))


def idle_timeout_seconds_value(value):
    if isinstance(value, str):
        value = int(value)
    if type(value) is not int or not 0 <= value <= (1 << 63) - 1:
        raise ValueError("idle timeout must be a non-negative int64")
    return value


class InstanceGroup(JsonData):
    def __init__(self,
                 name: str,
                 storage_candidates,
                 instance_group_quota: InstanceGroupQuota,
                 quota_group_name: str,
                 max_instance_count: int = 100,
                 cache_config: CacheConfig = CacheConfig(),
                 user_data: str = "",
                 version: int = 1,
                 extra_info: str = "",
                 event_report_storage_candidates=None,
                 revisit_interval_buckets: str = "",
                 adaptive_reclaim_enabled: bool = True,
                 adaptive_reclaim_locations_scale: float = 0.0,
                 adaptive_reclaim_bytes_scale: float = 0.0,
                 adaptive_reclaim_decay_factor: float = 0.0,
                 empty_instance_idle_timeout_seconds=None,
                 gc_deleting_cleanup_enabled: bool = True,
                 ):
        self._name = name
        self._storage_candidates = storage_candidates
        self._instance_group_quota = instance_group_quota
        self._quota_group_name = quota_group_name
        self._max_instance_count = max_instance_count
        self._cache_config = cache_config
        self._user_data = user_data
        self._version = version
        self._extra_info = extra_info
        self._event_report_storage_candidates = event_report_storage_candidates or []
        self._revisit_interval_buckets = revisit_interval_buckets
        self._empty_instance_idle_timeout_seconds = empty_instance_idle_timeout_seconds
        self._adaptive_reclaim_enabled = adaptive_reclaim_enabled
        self._adaptive_reclaim_locations_scale = adaptive_reclaim_locations_scale
        self._adaptive_reclaim_bytes_scale = adaptive_reclaim_bytes_scale
        self._adaptive_reclaim_decay_factor = adaptive_reclaim_decay_factor
        self._gc_deleting_cleanup_enabled = gc_deleting_cleanup_enabled
        self.check()

    def check(self):
        if not is_list_of_str(self._storage_candidates):
            raise RuntimeError(f"storage_candidates expect List[Str], real '{type(self._storage_candidates)}'")
        if self._extra_info:
            import json
            try:
                json.loads(self._extra_info)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"extra_info must be valid JSON, got: '{self._extra_info}'") from exc
        if not isinstance(self._adaptive_reclaim_enabled, bool):
            raise RuntimeError("adaptive_reclaim_enabled must be a boolean")
        if not isinstance(self._gc_deleting_cleanup_enabled, bool):
            raise RuntimeError("gc_deleting_cleanup_enabled must be a boolean")
        import math
        for name in ("adaptive_reclaim_locations_scale", "adaptive_reclaim_bytes_scale"):
            value = getattr(self, "_" + name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise RuntimeError(f"{name} must be a non-negative finite number")
        decay = self._adaptive_reclaim_decay_factor
        if (isinstance(decay, bool) or not isinstance(decay, (int, float)) or not math.isfinite(decay)
                or (decay != 0 and not 0.5 <= decay <= 1.0)):
            raise RuntimeError("adaptive_reclaim_decay_factor must be 0 or a finite number in [0.5, 1.0]")
        if self._revisit_interval_buckets:
            try:
                parse_bucket_boundaries(self._revisit_interval_buckets)
            except ValueError as exc:
                raise RuntimeError(f"revisit_interval_buckets invalid: {exc}") from exc
        if self._empty_instance_idle_timeout_seconds is not None:
            self._empty_instance_idle_timeout_seconds = idle_timeout_seconds_value(
                self._empty_instance_idle_timeout_seconds)
        self._instance_group_quota.check()
        self._cache_config.check()

    def to_json_data(self) -> dict:
        data = {
            "name": self._name,
            "storage_candidates": self._storage_candidates,
            "global_quota_group_name": self._quota_group_name,
            "max_instance_count": self._max_instance_count,
            "quota": self._instance_group_quota.to_json_data(),
            "cache_config": self._cache_config.to_json_data(),
            "user_data": self._user_data,
            "version": self._version,
            "extra_info": self._extra_info,
            "revisit_interval_buckets": self._revisit_interval_buckets,
        }
        data["adaptive_reclaim_enabled"] = self._adaptive_reclaim_enabled
        data["gc_deleting_cleanup_enabled"] = self._gc_deleting_cleanup_enabled
        if self._adaptive_reclaim_locations_scale > 0:
            data["adaptive_reclaim_locations_scale"] = float(self._adaptive_reclaim_locations_scale)
        if self._adaptive_reclaim_bytes_scale > 0:
            data["adaptive_reclaim_bytes_scale"] = float(self._adaptive_reclaim_bytes_scale)
        if self._adaptive_reclaim_decay_factor > 0:
            data["adaptive_reclaim_decay_factor"] = float(self._adaptive_reclaim_decay_factor)
        if self._event_report_storage_candidates:
            data["event_report_storage_candidates"] = self._event_report_storage_candidates
        if self._empty_instance_idle_timeout_seconds is not None:
            data["empty_instance_idle_timeout_seconds"] = str(self._empty_instance_idle_timeout_seconds)
        return data

    @classmethod
    def from_json_data(cls, json_data: dict):
        if JsonData.expect_exist("name", json_data, str):
            name = json_data["name"]
        if JsonData.expect_exist("storage_candidates", json_data, list):
            storage_candidates = json_data["storage_candidates"]
        if JsonData.expect_exist("global_quota_group_name", json_data, str):
            quota_group_name = json_data["global_quota_group_name"]
        if JsonData.expect_exist("max_instance_count", json_data, (str, int)):
            max_instance_count = int(json_data["max_instance_count"])
        if JsonData.expect_exist("quota", json_data, dict):
            instance_group_quota = InstanceGroupQuota.from_json_data(json_data["quota"])
        if JsonData.expect_exist("cache_config", json_data, dict):
            cache_config = CacheConfig.from_json_data(json_data["cache_config"])
        if JsonData.expect_exist("user_data", json_data, str):
            user_data = json_data["user_data"]
        if JsonData.expect_exist("version", json_data, (str, int)):
            version = int(json_data["version"])
        extra_info = json_data.get("extra_info", "")
        event_report_storage_candidates = json_data.get("event_report_storage_candidates", [])
        revisit_interval_buckets = json_data.get("revisit_interval_buckets", "")
        return cls(name, storage_candidates, instance_group_quota, quota_group_name, max_instance_count,
                   cache_config, user_data, version, extra_info, event_report_storage_candidates,
                   revisit_interval_buckets, json_data.get("adaptive_reclaim_enabled", True),
                   float(json_data.get("adaptive_reclaim_locations_scale", 0.0)),
                   float(json_data.get("adaptive_reclaim_bytes_scale", 0.0)),
                   float(json_data.get("adaptive_reclaim_decay_factor", 0.0)),
                   json_data.get("empty_instance_idle_timeout_seconds"),
                   json_data.get("gc_deleting_cleanup_enabled", True))

# create or update


def parse_instance_group_args(is_create: bool):
    common_parser = create_common_parser()
    method = "create_instance_group" if is_create else "update_instance_group"
    parser = argparse.ArgumentParser(
        prog=f"python3 script.kvcm.storage.{method}",
        description=f"kvcm: {method}.",
        parents=[common_parser],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--name",
        "-n",
        type=str,
        required=True,
        help="group name"
    )

    parser.add_argument(
        "--storage_candidates",
        "-s",
        type=split_strs,
        required=True if is_create else False,
        default=argparse.SUPPRESS,
        help="storage_candidates, eg. nfs_01 or nfs_01,nfs_02"
    )

    parser.add_argument(
        "--user_data",
        "-u",
        type=str,
        default="" if is_create else argparse.SUPPRESS,
        help="user_data"
    )

    parser.add_argument(
        "--max_instance_count",
        "-m",
        type=int,
        default=100 if is_create else argparse.SUPPRESS,
        help="max_instance_count"
    )

    parser.add_argument(
        "--empty_instance_idle_timeout_seconds",
        type=idle_timeout_seconds_value,
        default=argparse.SUPPRESS,
        help="Idle timeout in seconds. 0 disables reclamation (default). Omit on update to keep the current value."
    )

    parser.add_argument(
        "--quota_capacity",
        "-q",
        type=int,
        default=30000000000 if is_create else argparse.SUPPRESS,
        help="Group byte limit in bytes (-1 disables the total byte limit)"
    )

    parser.add_argument(
        "--quota_configs",
        type=split_storage_quotas_value,
        default=[
            StorageQuota(
                "ST_NFS",
                10000000000),
            StorageQuota(
                "ST_3FS",
                10000000000),
            StorageQuota(
                "ST_TAIRMEMPOOL",
                10000000000)] if is_create else argparse.SUPPRESS,
        help=(
            "quota_configs, eg. ST_NFS,10000000000;ST_3FS,10000000000;"
            "ST_TAIRMEMPOOL,auto,0.5;ST_TAIRMEMPOOL_SSD,auto,0.8."))

    parser.add_argument(
        "--reclaim_policy",
        type=str,
        default="POLICY_LRU" if is_create else argparse.SUPPRESS,
        help="reclaim_policy, POLICY_LRU, POLICY_LFU or, POLICY_TTL"
    )

    parser.add_argument(
        "--reclaim_used_percentage",
        type=float,
        default=0.8 if is_create else argparse.SUPPRESS,
        help="reclaim_used_percentage"
    )

    parser.add_argument(
        "--instance_reclaim_budget_policy",
        type=instance_reclaim_budget_policy_value,
        default="GROUP_LRU" if is_create else argparse.SUPPRESS,
        help=(
            "cross-instance reclaim mode: GROUP_LRU (default), USAGE_PROPORTIONAL or FIXED_PER_INSTANCE. "
            "On update, omit to keep the server-side value"
        )
    )

    parser.add_argument(
        "--group_lru_location_read_batch_size",
        type=int,
        default=0 if is_create else argparse.SUPPRESS,
        help="GROUP_LRU eligibility window in keys (1-65536, 0 restores 256). Omit on update to keep the current value"
    )

    parser.add_argument(
        "--max_slices_per_group",
        type=int,
        default=0 if is_create else argparse.SUPPRESS,
        help="Local sampling partitions per instance and GROUP_LRU read lanes (1-64, 0 restores 32). "
             "Omit on update to keep the current value"
    )

    parser.add_argument(
        "--data_storage_strategy",
        type=str,
        default="CPS_PREFER_3FS" if is_create else argparse.SUPPRESS,
        help=(
            "data_storage_strategy, supports 3FS, VCNS_3FS, TairMempool DRAM "
            "and TairMempool SSD ALWAYS/PREFER strategies"
        )
    )

    parser.add_argument(
        "--max_key_count",
        type=int,
        default=1 * 1000 * 1000 * 1000 if is_create else argparse.SUPPRESS,
        help="max_key_count"
    )

    parser.add_argument(
        "--mutex_shard_num",
        type=int,
        default=512 if is_create else argparse.SUPPRESS,
        help="meta_indexer_config.mutex_shard_num"
    )

    parser.add_argument(
        "--batch_key_size",
        type=int,
        default=128 if is_create else argparse.SUPPRESS,
        help="meta_indexer_config.batch_key_size"
    )

    parser.add_argument(
        "--meta_storage_backend_config",
        type=meta_storage_backend_config_value,
        default=MetaStorageBackendConfig() if is_create else argparse.SUPPRESS,
        help="type[,uri[,memory_primary[,force_deleting_async_enqueue]]], e.g. local or "
             "'cached,redis://host:6379/?persistent_type=async_redis,true,true'"
    )

    parser.add_argument(
        "--search_cache_capacity",
        type=int,
        default=10 * 1024 if is_create else argparse.SUPPRESS,  # 10 * 1024 MB
        help="Deprecated; retained in configuration for compatibility, search cache is disabled"
    )

    parser.add_argument(
        "--search_cache_shard_bits",
        type=int,
        default=6 if is_create else argparse.SUPPRESS,
        help="Deprecated; retained in configuration for compatibility, search cache is disabled"
    )

    parser.add_argument(
        "--extra_info",
        type=str,
        default="" if is_create else argparse.SUPPRESS,
        help=(
            "Opaque JSON string passed through to clients (e.g. event report). "
            "On update, the provided JSON is merged into existing extra_info."
        )
    )

    parser.add_argument(
        "--event_report_storage_candidates",
        type=split_strs,
        default=[] if is_create else argparse.SUPPRESS,
        help="event_report_storage_candidates, eg. event_report_default or event_report_g1,event_report_g2"
    )

    parser.add_argument(
        "--revisit_interval_buckets",
        type=revisit_interval_buckets_value,
        default="" if is_create else argparse.SUPPRESS,
        help=(
            "revisit_interval_buckets, comma separated positive numbers in strictly "
            "ascending order, eg. 1,5,30,60. Empty string clears it to server default. "
            "On update, omit to keep the server-side value."
        )
    )

    parser.add_argument(
        "--gc_deleting_cleanup_enabled",
        choices=["true", "false"],
        default="true" if is_create else argparse.SUPPRESS,
        help="Enable background GC of stale DELETING locations for this group (default: true)."
    )
    parser.add_argument(
        "--adaptive_reclaim_enabled",
        choices=["true", "false"],
        default="true" if is_create else argparse.SUPPRESS,
        help="Enable adaptive reclaim for this group (default: true) or disable to restore legacy limits."
    )
    parser.add_argument(
        "--adaptive_reclaim_locations_scale", type=float, default=0.0 if is_create else argparse.SUPPRESS,
        help="Scale factor (> 0) applied to backend-reported baseline reclaim Locations. Set 0 to use default (1.0)."
    )
    parser.add_argument(
        "--adaptive_reclaim_bytes_scale", type=float, default=0.0 if is_create else argparse.SUPPRESS,
        help="Scale factor (> 0) applied to backend-reported baseline reclaim bytes. Set 0 to use default (1.0)."
    )
    parser.add_argument(
        "--adaptive_reclaim_decay_factor", type=float, default=0.0 if is_create else argparse.SUPPRESS,
        help=(
            "Per-busy multiplicative decay factor in [0.5, 1.0] (1.0 disables decay; "
            "set 0 to use default 0.95)."
        )
    )
    args = parser.parse_args()
    if hasattr(args, "adaptive_reclaim_enabled"):
        args.adaptive_reclaim_enabled = args.adaptive_reclaim_enabled == "true"
    if hasattr(args, "gc_deleting_cleanup_enabled"):
        args.gc_deleting_cleanup_enabled = args.gc_deleting_cleanup_enabled == "true"
    return args
