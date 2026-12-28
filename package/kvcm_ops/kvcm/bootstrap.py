import argparse
import copy
from enum import Enum
import json
import logging
import os
import re
import time
from urllib.parse import parse_qs, unquote_plus, urlsplit

from .common.http_helper import http_post
from .instance_group.util import (
    CacheConfig,
    InstanceGroup,
    InstanceGroupQuota,
    MetaIndexerConfig,
    MetaStorageBackendConfig,
    ReclaimStrategy,
    StorageQuota,
    meta_storage_backend_config_value,
)


LOGGER = logging.getLogger("kvcm_ops.bootstrap")

DEFAULT_ADMIN_URL = "http://127.0.0.1:6492"
DEFAULT_MAX_INSTANCE_COUNT = 512
DEFAULT_QUOTA_CAPACITY = 1000000000
DEFAULT_MAX_KEY_COUNT = 1000000000
DEFAULT_MUTEX_SHARD_NUM = 131072
DEFAULT_BATCH_KEY_SIZE = 1024
DEFAULT_SEARCH_CACHE_CAPACITY = 10 * 1024
DEFAULT_SEARCH_CACHE_SHARD_BITS = 6
DEFAULT_RECLAIM_POLICY = "POLICY_LRU"
DEFAULT_RECLAIM_USED_PERCENTAGE = 0.8
CACHE_SHARD_BITS_UPPER_BOUND = 20
LOCAL_SIZE_T_MAX = (1 << 64) - 1
L1P5_STORAGE_ENV = "KVCM_L1P5_STORAGE"
L2_STORAGE_ENV = "KVCM_L2P_STORAGE"
PACE_STORAGE_ENV = "KVCM_PACE_STORAGE"
INSTANCE_GROUP_ENV = "KVCM_INSTANCE_GROUP"
IDLE_TIMEOUT_FIELD = "empty_instance_idle_timeout_seconds"
INSTANCE_GROUP_UPDATE_RETRIES = 3
FOLLOWER_EXIT_CODE = 2
RESTART_REQUIRED_EXIT_CODE = 3


class BootstrapOutcome(Enum):
    COMPLETE = "complete"
    FOLLOWER = "follower"
    RESTART_REQUIRED = "restart_required"


# Keep aligned with EventReportStorageSpec defaults in
# kv_cache_manager/data_storage/storage_config.h.
EVENT_REPORT_DEFAULTS = {
    "heartbeat_timeout_ms": 30 * 1000,
    "cleanup_grace_ms": 5 * 60 * 1000,
    "liveness_check_interval_ms": 5 * 1000,
    "snapshot_min_interval_ms": 30 * 1000,
}

EVENT_REPORT_KEYS = set(EVENT_REPORT_DEFAULTS) | {"unique_name"}
PACE_STORAGE_KEYS = {
    "unique_name",
    "domain",
    "timeout",
    "service_discovery_url",
    "media_type",
}
INSTANCE_GROUP_KEYS = {
    "name",
    "user_data",
    "quota_capacity",
    "quota_config",
    "max_instance_count",
    IDLE_TIMEOUT_FIELD,
    "reclaim_policy",
    "reclaim_used_percentage",
    "max_key_count",
    "mutex_shard_num",
    "batch_key_size",
    "search_cache_capacity",
    "search_cache_shard_bits",
    "meta_storage_backend_config",
    "metadata_backend_mode",
}

POSITIVE_PASSTHROUGH_QUERY_KEYS = {
    "timeout_ms",
    "async_queue_count",
    "async_max_batch",
    "async_wait_us",
    "async_max_size",
    "async_sync_timeout_ms",
    "async_drain_ms",
    "client_max_pool_size",
    "sample_times",
}

NON_NEGATIVE_PASSTHROUGH_QUERY_KEYS = {
    "db",
    "async_enqueue_timeout_ms",
    "client_min_pool_size",
}

REDIS_URI_DEFAULTS = (
    ("timeout_ms", "1000"),
    ("retry_count", "3"),
)

# Leave omitted capacity and num_shard_bits to the Master, as for local storage.
CACHED_META_STORAGE_URI_DEFAULTS = (
    ("sample_times", "1024"),
)

ASYNC_REDIS_URI_DEFAULTS = (
    ("async_queue_count", "64"),
    ("async_max_batch", "204800"),
    ("async_max_size", "204800"),
    ("async_enqueue_timeout_ms", "10"),
    ("async_wait_us", "1000000"),
)


class BootstrapError(RuntimeError):
    pass


class NotLeaderError(BootstrapError):
    pass


class StorageBootstrapConfig:
    def __init__(self, env_name, unique_name, storage_type, spec, media_type_explicit=False):
        self.env_name = env_name
        self.unique_name = unique_name
        self.storage_type = storage_type
        self.spec = spec
        self.media_type_explicit = media_type_explicit


class BootstrapConfig:
    def __init__(self):
        self.l1p5_storage = None
        self.l2_storage = None
        self.pace_storage = None
        self.instance_group_name = ""
        self.user_data = ""
        self.meta_storage_type = ""
        self.meta_storage_uri = ""
        self.memory_primary = False
        self.force_deleting_async_enqueue = True
        self.metadata_backend_mode = None
        self.max_instance_count = DEFAULT_MAX_INSTANCE_COUNT
        self.empty_instance_idle_timeout_seconds = None
        self.quota_capacity = DEFAULT_QUOTA_CAPACITY
        self.quota_capacity_explicit = False
        self.storage_quotas = None
        self.reclaim_policy = DEFAULT_RECLAIM_POLICY
        self.reclaim_used_percentage = DEFAULT_RECLAIM_USED_PERCENTAGE
        self.max_key_count = DEFAULT_MAX_KEY_COUNT
        self.mutex_shard_num = DEFAULT_MUTEX_SHARD_NUM
        self.batch_key_size = DEFAULT_BATCH_KEY_SIZE
        self.search_cache_capacity = DEFAULT_SEARCH_CACHE_CAPACITY
        self.search_cache_shard_bits = DEFAULT_SEARCH_CACHE_SHARD_BITS
        self.redis_host = ""
        self.redis_port = 0
        self.rocksdb_path = ""

    @property
    def enabled(self):
        return bool(self.storage_configs)

    @property
    def storage_configs(self):
        return [
            storage
            for storage in (self.l1p5_storage, self.l2_storage, self.pace_storage)
            if storage is not None
        ]

    @property
    def primary_storage(self):
        return self.pace_storage or self.l1p5_storage or self.l2_storage

    @property
    def primary_storage_name(self):
        return self.primary_storage.unique_name

    @property
    def primary_storage_type(self):
        return self.primary_storage.storage_type

    def new_group_quota(self):
        quotas = self.storage_quotas
        if quotas is None:
            if self.pace_storage and not self.quota_capacity_explicit:
                return InstanceGroupQuota(-1, [StorageQuota(self.primary_storage_type, mode="auto", ratio=0.9)])
            quotas = [] if self.quota_capacity == -1 else [StorageQuota(self.primary_storage_type, self.quota_capacity)]
        return InstanceGroupQuota(self.quota_capacity, quotas)

    @property
    def event_report_storage_names(self):
        return [
            storage.unique_name
            for storage in (self.l1p5_storage, self.l2_storage)
            if storage is not None
        ]

    @property
    def data_storage_strategy(self):
        if self.pace_storage is not None:
            return "CPS_PREFER_TAIR_MEMPOOL"
        return "CPS_PREFER_3FS"


def _parse_json_object(environ, name, allowed_keys, required=False):
    raw_value = environ.get(name)
    if raw_value is None or not raw_value.strip():
        if required:
            raise BootstrapError("{} is required when any Storage is configured".format(name))
        return None
    try:
        value = json.loads(raw_value)
    except (TypeError, ValueError):
        raise BootstrapError("{} must be a valid JSON object".format(name))
    if not isinstance(value, dict):
        raise BootstrapError("{} must be a JSON object".format(name))
    unknown_keys = sorted(set(value) - allowed_keys)
    if unknown_keys:
        raise BootstrapError(
            "{} contains unknown fields: {}".format(name, ", ".join(unknown_keys)))
    return value


def _required_string(value, field, env_name):
    result = value.get(field)
    if not isinstance(result, str) or not result.strip():
        raise BootstrapError("{}.{} is required and must be a non-empty string".format(env_name, field))
    return result.strip()


def _optional_string(value, field, default, env_name):
    if field not in value:
        return default
    result = value[field]
    if not isinstance(result, str):
        raise BootstrapError("{}.{} must be a string".format(env_name, field))
    return result


def _integer(value, field, default, env_name, allow_zero=False, allow_unlimited=False):
    if field not in value:
        return default
    result = value[field]
    if type(result) is not int:
        raise BootstrapError("{}.{} must be an integer".format(env_name, field))
    if allow_unlimited and result == -1:
        return result
    if result < 0 or (result == 0 and not allow_zero):
        comparator = "non-negative" if allow_zero else "positive"
        if allow_unlimited:
            comparator += " or -1"
        raise BootstrapError("{}.{} must be {}".format(env_name, field, comparator))
    return result


def _number(value, field, default, env_name):
    if field not in value:
        return default
    result = value[field]
    if type(result) not in (int, float):
        raise BootstrapError("{}.{} must be a number".format(env_name, field))
    return float(result)


def _parse_storage_quotas(items):
    field = INSTANCE_GROUP_ENV + ".quota_config"
    if not isinstance(items, list):
        raise BootstrapError(f"{field} must be an array")
    quotas = []
    for index, item in enumerate(items):
        path = f"{field}[{index}]"
        if not isinstance(item, dict):
            raise BootstrapError(f"{path} must be an object")
        storage_type = _required_string(item, "storage_type", path)
        mode = item.get("mode", "fixed")
        if mode not in ("fixed", "auto"):
            raise BootstrapError(f"{path}.mode must be fixed or auto")
        required_field = "ratio" if mode == "auto" else "capacity"
        if required_field not in item or set(item) - {"storage_type", "mode", required_field}:
            raise BootstrapError(f"{path} in {mode} mode expects storage_type and {required_field}")
        capacity = _integer(item, "capacity", 0, path, allow_zero=True)
        try:
            quotas.append(StorageQuota(storage_type, capacity, mode, item.get("ratio")))
        except RuntimeError as exc:
            raise BootstrapError(f"{path}: {exc}") from exc
    return quotas


def _single_query_value(query, name):
    values = query.get(name)
    if not values:
        return None
    if len(values) != 1:
        raise BootstrapError("storage URI query parameter {} must appear once".format(name))
    if values[0] == "":
        raise BootstrapError("storage URI query parameter {} must not be empty".format(name))
    return values[0]


def _positive_query_int(query, name, allow_zero=False):
    raw_value = _single_query_value(query, name)
    if raw_value is None:
        return None
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        raise BootstrapError("storage URI query parameter {} must be an integer".format(name))
    if value < 0 or (value == 0 and not allow_zero):
        comparator = "non-negative" if allow_zero else "positive"
        raise BootstrapError("storage URI query parameter {} must be {}".format(name, comparator))
    return value


def _parse_storage_uri(config):
    uri = config.meta_storage_uri
    try:
        # KVCM StandardUri treats '#' in user-info as a literal character.
        # Escape it only in the validation copy so the original URI is passed
        # unchanged to KVCM and remains compatible with existing deployments.
        parsed = urlsplit(uri.replace("#", "%23"))
    except ValueError:
        raise BootstrapError("meta_storage_backend_config URI is not valid")
    query = parse_qs(parsed.query, keep_blank_values=True)
    if parsed.scheme == "rocksdb":
        if config.meta_storage_type != "cached" or not uri.startswith("rocksdb:///") or "#" in uri:
            raise BootstrapError("RocksDB requires cached,rocksdb:///absolute/path")
        if _single_query_value(query, "persistent_type") not in (None, "rocksdb"):
            raise BootstrapError("RocksDB URI requires persistent_type=rocksdb")
        if _single_query_value(query, "cache_type") not in (None, "local"):
            raise BootstrapError("RocksDB requires cache_type=local")
        # StandardUri consumes the original query bytes without URL decoding.
        raw_params = uri.partition("?")[2].split("&")
        for name, minimum, maximum in (("rocksdb_max_background_jobs", 2, 64),
                                       ("rocksdb_max_subcompactions", 1, 8)):
            raw = _single_query_value(query, name)
            if raw is None:
                continue
            if (f"{name}={raw}" not in raw_params or not re.fullmatch(r"[0-9]+", raw)
                    or not minimum <= _positive_query_int(query, name) <= maximum):
                raise BootstrapError(f"storage URI query parameter {name} must be an integer in {minimum}..{maximum}")
        config.rocksdb_path = parsed.path
        return query
    if parsed.scheme.lower() != "redis":
        raise BootstrapError("meta_storage_backend_config URI scheme must be redis or rocksdb")
    if _single_query_value(query, "persistent_type") == "rocksdb":
        raise BootstrapError("persistent_type=rocksdb requires a rocksdb URI")
    if not parsed.hostname:
        raise BootstrapError("meta_storage_backend_config URI must include a host")
    try:
        port = parsed.port
    except ValueError:
        raise BootstrapError("meta_storage_backend_config URI contains an invalid port")
    if port is None or port <= 0 or port > 65535:
        raise BootstrapError("meta_storage_backend_config URI must include a port in range 1..65535")
    if _single_query_value(query, "cluster_name") is None:
        raise BootstrapError("meta_storage_backend_config URI must include cluster_name")
    config.redis_host, config.redis_port = parsed.hostname, port
    return query


def _validate_cache_sizing(uri):
    # StandardUri reads raw query text. parse_qs would silently decode names or
    # numbers that the Master would either reject or treat as absent.
    query = {}
    for item in uri.partition("?")[2].split("&"):
        raw_name, _, raw_value = item.partition("=")
        name = unquote_plus(raw_name)
        if name == "max_total_index_capacity_ratio":
            raise BootstrapError("max_total_index_capacity_ratio must be set in the Master startup configuration")
        if name not in ("capacity", "num_shard_bits", "index_capacity_ratio", "enable_index_watermarks",
                        "index_reclaim_ratio", "index_stop_write_ratio", "index_resume_write_ratio"):
            continue
        if raw_name != name:
            raise BootstrapError("storage URI query parameter {} must be an unescaped key".format(name))
        query.setdefault(name, []).append(raw_value)

    if _single_query_value(query, "enable_index_watermarks") not in (None, "true", "false"):
        raise BootstrapError("storage URI query parameter enable_index_watermarks must be true or false")
    # index_capacity_ratio sizes an automatic group from the Master's effective memory limit.
    # The three watermarks use group capacity. Validate their order even when enforcement is off.
    ratios = {
        "index_capacity_ratio": 0.75,
        "index_reclaim_ratio": 0.60,
        "index_stop_write_ratio": 0.90,
        "index_resume_write_ratio": 0.80,
    }
    for name in ratios:
        raw = _single_query_value(query, name)
        if raw is None:
            continue
        if not re.fullmatch(r"[01](?:\.[0-9]{1,6})?", raw) or not 0 < float(raw) <= 1:
            raise BootstrapError(
                "storage URI query parameter {} must be a decimal in (0, 1] with at most 6 decimal places".format(name))
        ratios[name] = float(raw)
    if not ratios["index_reclaim_ratio"] <= ratios["index_resume_write_ratio"] < ratios["index_stop_write_ratio"]:
        raise BootstrapError("expected index_reclaim_ratio <= index_resume_write_ratio < index_stop_write_ratio")
    for name, maximum in (("capacity", LOCAL_SIZE_T_MAX // (1024 * 1024)),
                          ("num_shard_bits", CACHE_SHARD_BITS_UPPER_BOUND - 1)):
        raw = _single_query_value(query, name)
        if raw is None or raw == "auto":
            continue
        if not all("0" <= char <= "9" for char in raw):
            raise BootstrapError("storage URI query parameter {} must be an integer or auto".format(name))
        if _positive_query_int(query, name, allow_zero=name == "num_shard_bits") > maximum:
            if name == "capacity":
                raise BootstrapError("storage URI query parameter capacity is too large")
            raise BootstrapError("storage URI query parameter num_shard_bits must be less than 20")


def _validate_local_storage_uri(uri):
    try:
        parsed = urlsplit(uri)
    except ValueError:
        raise BootstrapError("meta_storage_backend_config local URI is not valid")
    if (not uri.startswith("local://") or parsed.netloc or parsed.path
            or "#" in uri):
        raise BootstrapError(
            "meta_storage_backend_config local URI must use local://?key=value format")

    # StandardUri reads the raw query and uses from_chars for numeric values.
    # Validate that exact spelling so an accepted value cannot silently use
    # a backend default instead.
    query = {}
    for item in parsed.query.split("&"):
        name, _, raw_value = item.partition("=")
        if name == "sample_times":
            query.setdefault(name, []).append(raw_value)
    raw_value = _single_query_value(query, "sample_times")
    if raw_value is not None and not all('0' <= char <= '9' for char in raw_value):
        raise BootstrapError("storage URI query parameter sample_times must be an integer")
    sample_times = _positive_query_int(query, "sample_times")
    if sample_times is not None and sample_times > LOCAL_SIZE_T_MAX:
        raise BootstrapError("storage URI query parameter sample_times is too large")


def _parse_meta_storage_backend_config(raw_value):
    usage = ("KVCM_INSTANCE_GROUP.meta_storage_backend_config must use local, local,local://?..., "
             "redis,redis://..., cached,redis://... or cached,rocksdb:///path")
    try:
        parsed = meta_storage_backend_config_value(raw_value)
    except (argparse.ArgumentTypeError, RuntimeError, ValueError):
        raise BootstrapError(usage) from None
    parsed_data = parsed.to_json_data()
    storage_type = parsed_data["storage_type"]
    storage_uri = parsed_data["storage_uri"]
    if storage_type == "local":
        if storage_uri:
            _validate_local_storage_uri(storage_uri)
    elif storage_type not in ("redis", "cached") or not storage_uri:
        raise BootstrapError(usage)
    if storage_type in ("local", "cached"):
        _validate_cache_sizing(storage_uri)
    return (storage_type, storage_uri, parsed_data["memory_primary"],
            parsed_data["force_deleting_async_enqueue"])


def _validate_passthrough_query(query, meta_storage_type):
    for name in POSITIVE_PASSTHROUGH_QUERY_KEYS:
        _positive_query_int(query, name)
    for name in NON_NEGATIVE_PASSTHROUGH_QUERY_KEYS:
        _positive_query_int(query, name, allow_zero=True)
    queue_count = _positive_query_int(query, "async_queue_count")
    if queue_count is not None and queue_count > 2048:
        raise BootstrapError("storage URI query parameter async_queue_count must not exceed 2048")
    if meta_storage_type != "cached":
        _positive_query_int(query, "num_shard_bits", allow_zero=True)


def _apply_meta_storage_uri_defaults(config, query):
    # Keep explicit URI values and the original user-info spelling intact.
    uri = config.meta_storage_uri
    defaults = [] if config.rocksdb_path else list(REDIS_URI_DEFAULTS)
    if config.meta_storage_type == "cached":
        defaults.extend(CACHED_META_STORAGE_URI_DEFAULTS)
        default_type = "rocksdb" if config.rocksdb_path else "async_redis"
        persistent_type = _single_query_value(query, "persistent_type") or default_type
        defaults.extend((("persistent_type", default_type), ("cache_type", "local")))
        if persistent_type == "async_redis":
            defaults.extend(ASYNC_REDIS_URI_DEFAULTS)
    additions = ["{}={}".format(name, value) for name, value in defaults if name not in query]
    if not additions:
        return uri
    separator = "" if uri.endswith(("?", "&")) else ("&" if "?" in uri else "?")
    return uri + separator + "&".join(additions)


def _parse_event_report_storage(environ, env_name, storage_type):
    value = _parse_json_object(environ, env_name, EVENT_REPORT_KEYS)
    if value is None:
        return None
    spec = {}
    for field, default in EVENT_REPORT_DEFAULTS.items():
        spec[field] = _integer(value, field, default, env_name)
    return StorageBootstrapConfig(
        env_name,
        _required_string(value, "unique_name", env_name),
        storage_type,
        spec,
    )


def _parse_pace_storage(environ):
    value = _parse_json_object(environ, PACE_STORAGE_ENV, PACE_STORAGE_KEYS)
    if value is None:
        return None
    media_type = _integer(value, "media_type", 0, PACE_STORAGE_ENV, allow_zero=True)
    if media_type not in (0, 2):
        raise BootstrapError("{}.media_type must be 0 or 2".format(PACE_STORAGE_ENV))
    if "timeout" not in value:
        raise BootstrapError("{}.timeout is required and must be positive".format(PACE_STORAGE_ENV))
    spec = {
        "domain": _required_string(value, "domain", PACE_STORAGE_ENV),
        "timeout": _integer(value, "timeout", None, PACE_STORAGE_ENV),
        "service_discovery_url": _optional_string(
            value, "service_discovery_url", "", PACE_STORAGE_ENV),
        "media_type": media_type,
    }
    return StorageBootstrapConfig(
        PACE_STORAGE_ENV,
        _required_string(value, "unique_name", PACE_STORAGE_ENV),
        "ST_TAIRMEMPOOL",
        spec,
        media_type_explicit="media_type" in value,
    )


def parse_environment(environ=None):
    environ = os.environ if environ is None else environ
    config = BootstrapConfig()
    config.l1p5_storage = _parse_event_report_storage(
        environ, L1P5_STORAGE_ENV, "ST_EVENT_REPORT_L1P5")
    config.l2_storage = _parse_event_report_storage(
        environ, L2_STORAGE_ENV, "ST_EVENT_REPORT_L2")
    config.pace_storage = _parse_pace_storage(environ)

    storage_names = [storage.unique_name for storage in config.storage_configs]
    if len(storage_names) != len(set(storage_names)):
        raise BootstrapError("configured Storage unique_name values must be distinct")
    if not config.enabled:
        return config

    value = _parse_json_object(
        environ, INSTANCE_GROUP_ENV, INSTANCE_GROUP_KEYS, required=True)
    config.instance_group_name = _required_string(value, "name", INSTANCE_GROUP_ENV)
    config.user_data = _optional_string(
        value, "user_data", config.instance_group_name, INSTANCE_GROUP_ENV)
    config.quota_capacity = _integer(
        value, "quota_capacity", DEFAULT_QUOTA_CAPACITY, INSTANCE_GROUP_ENV, allow_zero=True, allow_unlimited=True)
    config.quota_capacity_explicit = "quota_capacity" in value
    if "quota_config" in value:
        config.storage_quotas = _parse_storage_quotas(value["quota_config"])
    config.max_instance_count = _integer(
        value, "max_instance_count", DEFAULT_MAX_INSTANCE_COUNT, INSTANCE_GROUP_ENV)
    idle_timeout = _integer(value, IDLE_TIMEOUT_FIELD, None, INSTANCE_GROUP_ENV, allow_zero=True)
    if idle_timeout is not None and idle_timeout > (1 << 63) - 1:
        raise BootstrapError(f"{INSTANCE_GROUP_ENV}.{IDLE_TIMEOUT_FIELD} must fit in int64")
    config.empty_instance_idle_timeout_seconds = idle_timeout
    config.max_key_count = _integer(
        value, "max_key_count", DEFAULT_MAX_KEY_COUNT, INSTANCE_GROUP_ENV)
    config.mutex_shard_num = _integer(
        value, "mutex_shard_num", DEFAULT_MUTEX_SHARD_NUM, INSTANCE_GROUP_ENV)
    if config.mutex_shard_num & (config.mutex_shard_num - 1):
        raise BootstrapError("KVCM_INSTANCE_GROUP.mutex_shard_num must be a power of two")
    config.batch_key_size = _integer(
        value, "batch_key_size", DEFAULT_BATCH_KEY_SIZE, INSTANCE_GROUP_ENV)
    config.search_cache_capacity = _integer(
        value, "search_cache_capacity", DEFAULT_SEARCH_CACHE_CAPACITY, INSTANCE_GROUP_ENV, allow_zero=True)
    config.search_cache_shard_bits = _integer(
        value, "search_cache_shard_bits", DEFAULT_SEARCH_CACHE_SHARD_BITS, INSTANCE_GROUP_ENV, allow_zero=True)
    config.reclaim_policy = _optional_string(
        value, "reclaim_policy", DEFAULT_RECLAIM_POLICY, INSTANCE_GROUP_ENV).upper()
    if config.reclaim_policy not in ("POLICY_LRU", "POLICY_LFU", "POLICY_TTL"):
        raise BootstrapError(
            "KVCM_INSTANCE_GROUP.reclaim_policy must be POLICY_LRU, POLICY_LFU, or POLICY_TTL")
    config.reclaim_used_percentage = _number(
        value,
        "reclaim_used_percentage",
        DEFAULT_RECLAIM_USED_PERCENTAGE,
        INSTANCE_GROUP_ENV,
    )
    if not 0 < config.reclaim_used_percentage <= 1:
        raise BootstrapError(
            "KVCM_INSTANCE_GROUP.reclaim_used_percentage must be in range (0, 1]")

    mode = value.get("metadata_backend_mode")
    if mode is not None:
        if type(mode) is not int or mode < 1 or mode > 4:
            raise BootstrapError(
                "KVCM_INSTANCE_GROUP.metadata_backend_mode must be an integer in range 1..4")
        config.metadata_backend_mode = mode

    raw_meta_storage = _required_string(
        value, "meta_storage_backend_config", INSTANCE_GROUP_ENV)
    (config.meta_storage_type, config.meta_storage_uri, config.memory_primary,
     config.force_deleting_async_enqueue) = _parse_meta_storage_backend_config(raw_meta_storage)
    if config.meta_storage_type != "local":
        query = _parse_storage_uri(config)
        _validate_passthrough_query(query, config.meta_storage_type)
        config.meta_storage_uri = _apply_meta_storage_uri_defaults(config, query)
    return config


def _status_code(response):
    return response.get("header", {}).get("status", {}).get("code")


def _status_message(response):
    return response.get("header", {}).get("status", {}).get("message", "unknown error")


class AdminClient:
    def __init__(self, host=DEFAULT_ADMIN_URL):
        self.host = host.rstrip("/")
        self._trace_counter = 0

    def _trace_id(self, operation):
        self._trace_counter += 1
        return "bootstrap_{}_{}_{}".format(operation, int(time.time() * 1000), self._trace_counter)

    def post(self, api, data, operation):
        try:
            response = http_post(self.host, api, data, False)
        except Exception as exc:
            raise BootstrapError(
                "Admin API {} transport failed: {}: {}".format(
                    operation, type(exc).__name__, exc))
        code = _status_code(response)
        if code in ("SERVER_NOT_LEADER", 9):
            raise NotLeaderError(
                "Admin API {} rejected because this node is not leader".format(operation))
        if code not in ("OK", 1):
            raise BootstrapError(
                "Admin API {} failed with status code {}: {}".format(
                    operation, code, _status_message(response)))
        return response

    def check_health(self):
        return self.post(
            "/api/checkHealth",
            {"trace_id": self._trace_id("check_health")},
            "checkHealth",
        )

    def list_storage(self):
        response = self.post(
            "/api/listStorage",
            {"trace_id": self._trace_id("list_storage")},
            "listStorage",
        )
        return response.get("storage", [])

    def add_storage(self, storage):
        self.post(
            "/api/addStorage",
            {"trace_id": self._trace_id("add_storage"), "storage": storage},
            "addStorage",
        )

    def update_storage(self, storage):
        self.post(
            "/api/updateStorage",
            {
                "trace_id": self._trace_id("update_storage"),
                "storage": storage,
                "force_update": False,
            },
            "updateStorage",
        )

    def list_instance_groups(self):
        response = self.post(
            "/api/listInstanceGroup",
            {"trace_id": self._trace_id("list_group")},
            "listInstanceGroup",
        )
        return response.get("instance_group", [])

    def list_instance_info(self, instance_group_name):
        response = self.post(
            "/api/listInstanceInfo",
            {
                "trace_id": self._trace_id("list_instance"),
                "instance_group_name": instance_group_name,
            },
            "listInstanceInfo",
        )
        return response.get("instance_info", [])

    def create_instance_group(self, instance_group):
        self.post(
            "/api/createInstanceGroup",
            {
                "trace_id": self._trace_id("create_group"),
                "instance_group": instance_group,
            },
            "createInstanceGroup",
        )

    def update_instance_group(self, instance_group, current_version):
        self.post(
            "/api/updateInstanceGroup",
            {
                "trace_id": self._trace_id("update_group"),
                "instance_group": instance_group,
                "current_version": current_version,
            },
            "updateInstanceGroup",
        )


def _new_storage(storage_config, existing=None):
    if storage_config.storage_type == "ST_TAIRMEMPOOL":
        storage_spec = {}
        if existing is not None and isinstance(existing.get("tair_mem_pool"), dict):
            storage_spec.update(existing["tair_mem_pool"])
        storage_spec.update(storage_config.spec)
        if existing is not None and not storage_config.media_type_explicit:
            storage_spec["media_type"] = existing.get("tair_mem_pool", {}).get("media_type", 0)
        spec_name = "tair_mem_pool"
    else:
        storage_spec = {}
        if existing is not None and isinstance(existing.get("event_report"), dict):
            storage_spec.update(existing["event_report"])
        storage_spec.update(storage_config.spec)
        spec_name = "event_report"
    return {
        "global_unique_name": storage_config.unique_name,
        "storage_type": storage_config.storage_type,
        spec_name: storage_spec,
        "check_storage_available_when_open": True,
    }


def _storage_matches(storage_config, current):
    if current.get("storage_type") != storage_config.storage_type:
        return False
    spec_name = (
        "tair_mem_pool" if storage_config.storage_type == "ST_TAIRMEMPOOL" else "event_report")
    current_spec = current.get(spec_name)
    if not isinstance(current_spec, dict):
        return False
    for key, value in storage_config.spec.items():
        if (storage_config.storage_type == "ST_TAIRMEMPOOL" and key == "media_type"
                and not storage_config.media_type_explicit):
            continue
        current_value = current_spec.get(key)
        if type(value) is int:
            current_value = _as_int(current_value)
        if current_value != value:
            return False
    return True


def _validate_existing_pace_identity(storage_config, current):
    storage_spec = current.get("tair_mem_pool")
    if not isinstance(storage_spec, dict):
        raise BootstrapError(
            "storage '{}' is not a PACE storage".format(storage_config.unique_name))
    storage_type = current.get("storage_type", "ST_UNSPECIFIED")
    if storage_type not in ("ST_UNSPECIFIED", "ST_TAIRMEMPOOL"):
        raise BootstrapError(
            "storage '{}' has incompatible storage_type {}".format(
                storage_config.unique_name, storage_type))
    media_type = storage_spec.get("media_type", 0)
    if type(media_type) is not int or media_type not in (0, 2):
        raise BootstrapError(
            "storage '{}' has unsupported PACE media_type {}".format(
                storage_config.unique_name, media_type))
    if storage_config.media_type_explicit and storage_config.spec["media_type"] != media_type:
        raise BootstrapError(
            "storage '{}' PACE media_type cannot be changed; use a new unique_name".format(
                storage_config.unique_name))


def ensure_storages(client, config, reconcile=True):
    current_by_name = {
        storage.get("global_unique_name"): storage
        for storage in client.list_storage()
    }
    if not reconcile:
        # Validate all existing names before creating anything. Startup must never
        # overwrite a manually configured Storage.
        for storage_config in config.storage_configs:
            current = current_by_name.get(storage_config.unique_name)
            if current is None:
                continue
            if storage_config.storage_type == "ST_TAIRMEMPOOL":
                _validate_existing_pace_identity(storage_config, current)
            if not _storage_matches(storage_config, current):
                raise BootstrapError(
                    "existing storage '{}' differs from bootstrap configuration; "
                    "use --reconcile to update it".format(storage_config.unique_name))
    for storage_config in config.storage_configs:
        current = current_by_name.get(storage_config.unique_name)
        if current is None:
            client.add_storage(_new_storage(storage_config))
            LOGGER.info("created managed storage %s", storage_config.unique_name)
            continue
        if reconcile:
            if storage_config.storage_type == "ST_TAIRMEMPOOL":
                _validate_existing_pace_identity(storage_config, current)
            if not _storage_matches(storage_config, current):
                client.update_storage(_new_storage(storage_config, current))
                LOGGER.info("updated managed storage %s", storage_config.unique_name)


def _build_new_instance_group(config):
    reclaim_strategy = ReclaimStrategy(
        storage_unique_name=config.primary_storage_name,
        reclaim_policy=config.reclaim_policy,
        trigger_used_percentage=config.reclaim_used_percentage,
    )
    meta_storage = MetaStorageBackendConfig(
        config.meta_storage_type, config.meta_storage_uri, config.memory_primary,
        config.force_deleting_async_enqueue)
    meta_indexer = MetaIndexerConfig(
        max_key_count=config.max_key_count,
        mutex_shard_num=config.mutex_shard_num,
        batch_key_size=config.batch_key_size,
        meta_storage_backend_config=meta_storage,
    )
    meta_indexer._legacy_search_cache_capacity = config.search_cache_capacity
    meta_indexer._legacy_search_cache_shard_bits = config.search_cache_shard_bits
    cache_config = CacheConfig(
        data_storage_strategy=config.data_storage_strategy,
        reclaim_strategy=reclaim_strategy,
        meta_indexer_config=meta_indexer,
    )
    extra_info = ""
    if config.metadata_backend_mode is not None:
        extra_info = json.dumps(
            {"metadata_backend_mode": config.metadata_backend_mode}, sort_keys=True)
    return InstanceGroup(
        name=config.instance_group_name,
        storage_candidates=[config.primary_storage_name],
        instance_group_quota=config.new_group_quota(),
        quota_group_name="default_quota_group",
        max_instance_count=config.max_instance_count,
        empty_instance_idle_timeout_seconds=config.empty_instance_idle_timeout_seconds,
        cache_config=cache_config,
        user_data=config.user_data,
        version=1,
        extra_info=extra_info,
        event_report_storage_candidates=config.event_report_storage_names,
    ).to_json_data()


def _as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def _extra_info_object(value):
    if not value:
        return {}
    if isinstance(value, dict):
        return copy.deepcopy(value)
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        raise BootstrapError("existing instance group extra_info is not valid JSON")
    if not isinstance(parsed, dict):
        raise BootstrapError("existing instance group extra_info must be a JSON object")
    return parsed


def _apply_managed_group_fields(current, config):
    updated = copy.deepcopy(current)
    updated["user_data"] = config.user_data
    updated["storage_candidates"] = [config.primary_storage_name]
    updated["event_report_storage_candidates"] = config.event_report_storage_names
    updated["max_instance_count"] = config.max_instance_count
    if config.empty_instance_idle_timeout_seconds is not None:
        updated[IDLE_TIMEOUT_FIELD] = str(config.empty_instance_idle_timeout_seconds)
    if "quota" not in updated or (config.quota_capacity_explicit and config.quota_capacity >= 0):
        updated["quota"] = config.new_group_quota().to_json_data()
    else:
        if config.quota_capacity_explicit:
            updated["quota"]["capacity"] = config.quota_capacity
        if config.storage_quotas is not None:
            updated["quota"]["quota_config"] = [entry.to_json_data() for entry in config.storage_quotas]
    cache_config = updated.setdefault("cache_config", {})
    cache_config["data_storage_strategy"] = config.data_storage_strategy
    reclaim_strategy = cache_config.setdefault("reclaim_strategy", {})
    reclaim_strategy["storage_unique_name"] = config.primary_storage_name
    reclaim_strategy["reclaim_policy"] = config.reclaim_policy
    trigger_strategy = reclaim_strategy.setdefault("trigger_strategy", {})
    trigger_strategy["used_percentage"] = config.reclaim_used_percentage
    meta_indexer = cache_config.setdefault("meta_indexer_config", {})
    meta_indexer["max_key_count"] = config.max_key_count
    meta_indexer["mutex_shard_num"] = config.mutex_shard_num
    meta_indexer["batch_key_size"] = config.batch_key_size
    meta_indexer["meta_storage_backend_config"] = {
        "storage_type": config.meta_storage_type,
        "storage_uri": config.meta_storage_uri,
        "memory_primary": config.memory_primary,
        "force_deleting_async_enqueue": config.force_deleting_async_enqueue,
    }
    extra_info = _extra_info_object(updated.get("extra_info", ""))
    legacy = meta_indexer.setdefault("meta_cache_policy_config", {})
    legacy["capacity"] = config.search_cache_capacity
    legacy["cache_shard_bits"] = config.search_cache_shard_bits
    if config.metadata_backend_mode is not None:
        extra_info["metadata_backend_mode"] = config.metadata_backend_mode
    else:
        extra_info.pop("metadata_backend_mode", None)
    updated["extra_info"] = json.dumps(extra_info, sort_keys=True, ensure_ascii=False)
    return updated


def _meta_indexer_view(group):
    cache_config = group.get("cache_config", {})
    meta_indexer = cache_config.get("meta_indexer_config", {})
    meta_storage = meta_indexer.get("meta_storage_backend_config", {})
    return {
        "max_key_count": _as_int(meta_indexer.get("max_key_count")),
        "mutex_shard_num": _as_int(meta_indexer.get("mutex_shard_num")),
        "batch_key_size": _as_int(meta_indexer.get("batch_key_size")),
        "meta_storage_type": meta_storage.get("storage_type"),
        "meta_storage_uri": meta_storage.get("storage_uri"),
    }


def _restart_sensitive_indexer_view(group):
    view = _meta_indexer_view(group)
    if view["meta_storage_type"] in ("local", "cached"):
        # Group limits take effect on existing indexes. Keep the endpoint, shard
        # geometry and all other options verbatim when deciding on a rebuild.
        uri = view["meta_storage_uri"] or "local://"
        base, _, query = uri.partition("?")
        live = {"capacity", "index_capacity_ratio", "enable_index_watermarks",
                "index_reclaim_ratio", "index_stop_write_ratio", "index_resume_write_ratio"}
        options = [item for item in query.split("&") if item and item.partition("=")[0] not in live]
        view["meta_storage_uri"] = (base, options)
    return view


def _managed_group_view(group, config):
    cache_config = group.get("cache_config", {})
    legacy = cache_config.get("meta_indexer_config", {}).get("meta_cache_policy_config", {})
    reclaim_strategy = cache_config.get("reclaim_strategy", {})
    trigger_strategy = reclaim_strategy.get("trigger_strategy", {})
    quota = group.get("quota", {})
    normalized_quota = []
    for item in quota.get("quota_config", []):
        normalized_quota.append({
            "storage_type": item.get("storage_type"),
            "capacity": _as_int(item.get("capacity", 0)),
            "mode": item.get("mode") or "fixed",
            "ratio": item.get("ratio") if item.get("mode") == "auto" else None,
        })
    view = {
        "user_data": group.get("user_data"),
        "storage_candidates": group.get("storage_candidates", []),
        "event_report_storage_candidates": group.get("event_report_storage_candidates", []),
        "max_instance_count": _as_int(group.get("max_instance_count")),
        "quota": {
            "capacity": _as_int(quota.get("capacity", 0)),
            "quota_config": normalized_quota,
        },
        "data_storage_strategy": cache_config.get("data_storage_strategy"),
        "reclaim_storage": reclaim_strategy.get("storage_unique_name"),
        "reclaim_policy": reclaim_strategy.get("reclaim_policy"),
        "reclaim_used_percentage": trigger_strategy.get("used_percentage"),
    }
    if config.empty_instance_idle_timeout_seconds is not None:
        view[IDLE_TIMEOUT_FIELD] = _as_int(group.get(IDLE_TIMEOUT_FIELD))
    view.update(_meta_indexer_view(group))
    view["search_cache_capacity"] = _as_int(legacy.get("capacity"))
    view["search_cache_shard_bits"] = _as_int(legacy.get("cache_shard_bits"))
    view["metadata_backend_mode"] = _extra_info_object(
        group.get("extra_info", "")).get("metadata_backend_mode")
    return view


def _find_group(groups, name):
    for group in groups:
        if group.get("name") == name:
            return group
    return None


def create_instance_group_if_missing(client, config):
    desired_new = _build_new_instance_group(config)
    for attempt in range(INSTANCE_GROUP_UPDATE_RETRIES):
        if _find_group(client.list_instance_groups(), config.instance_group_name) is not None:
            LOGGER.info("instance group %s already exists; startup leaves it unchanged",
                        config.instance_group_name)
            return False
        try:
            client.create_instance_group(desired_new)
            LOGGER.info("created managed instance group %s", config.instance_group_name)
            return True
        except NotLeaderError:
            raise
        except BootstrapError:
            if attempt + 1 == INSTANCE_GROUP_UPDATE_RETRIES:
                raise
            time.sleep(0.2 * (attempt + 1))
    raise BootstrapError("instance group create retries exhausted")


def ensure_instance_group(client, config):
    desired_new = _build_new_instance_group(config)
    restart_required = False
    for attempt in range(INSTANCE_GROUP_UPDATE_RETRIES):
        current = _find_group(client.list_instance_groups(), config.instance_group_name)
        if current is None:
            try:
                client.create_instance_group(desired_new)
                LOGGER.info("created managed instance group %s", config.instance_group_name)
                return False, desired_new
            except NotLeaderError:
                raise
            except BootstrapError:
                if attempt + 1 == INSTANCE_GROUP_UPDATE_RETRIES:
                    raise
                time.sleep(0.2 * (attempt + 1))
                continue

        updated = _apply_managed_group_fields(current, config)
        if _restart_sensitive_indexer_view(current) != _restart_sensitive_indexer_view(updated):
            # Check before updating so a failed instance query cannot leave the Group
            # updated without preserving the required restart decision.
            restart_required = (
                restart_required
                or bool(client.list_instance_info(config.instance_group_name)))
        current_view = _managed_group_view(current, config)
        updated_view = _managed_group_view(updated, config)
        changes = {key for key in updated_view if current_view[key] != updated_view[key]}
        if not changes:
            return restart_required, updated
        if changes == {IDLE_TIMEOUT_FIELD}:
            # Preserve unrelated fields exactly, including the original extra_info JSON.
            updated = {**current, IDLE_TIMEOUT_FIELD: updated[IDLE_TIMEOUT_FIELD]}
        current_version = _as_int(current.get("version"))
        if not isinstance(current_version, int):
            raise BootstrapError("existing instance group version is invalid")
        updated["version"] = current_version + 1
        try:
            client.update_instance_group(updated, current_version)
            LOGGER.info("updated managed instance group %s", config.instance_group_name)
            return restart_required, updated
        except NotLeaderError:
            raise
        except BootstrapError:
            if attempt + 1 == INSTANCE_GROUP_UPDATE_RETRIES:
                raise
            time.sleep(0.2 * (attempt + 1))

    raise BootstrapError("instance group update retries exhausted")


def verify_bootstrap(client, config, desired_group):
    storage_by_name = {
        storage.get("global_unique_name"): storage
        for storage in client.list_storage()
    }
    for storage_config in config.storage_configs:
        current = storage_by_name.get(storage_config.unique_name)
        if current is None or not _storage_matches(storage_config, current):
            raise BootstrapError(
                "managed storage verification failed for {}".format(
                    storage_config.unique_name))

    current = _find_group(client.list_instance_groups(), config.instance_group_name)
    if current is None:
        raise BootstrapError("managed instance group verification failed: group is missing")
    if _managed_group_view(current, config) != _managed_group_view(desired_group, config):
        raise BootstrapError("managed instance group verification failed: fields differ")


def bootstrap_once(config, client, reconcile=False):
    if not config.enabled:
        LOGGER.info(
            "no Storage JSON is configured; set at least one Storage and "
            "KVCM_INSTANCE_GROUP, or configure KVCM manually")
        return BootstrapOutcome.COMPLETE
    health = client.check_health()
    if not health.get("is_health", False):
        raise BootstrapError("local KVCM Admin service is not healthy")
    if not health.get("is_leader", False):
        LOGGER.info("local KVCM is follower; bootstrap skipped")
        return BootstrapOutcome.FOLLOWER
    if not reconcile:
        if _find_group(client.list_instance_groups(), config.instance_group_name) is not None:
            LOGGER.info("instance group %s already exists; startup leaves resources unchanged",
                        config.instance_group_name)
            return BootstrapOutcome.COMPLETE
        ensure_storages(client, config, reconcile=False)
        if not create_instance_group_if_missing(client, config):
            return BootstrapOutcome.COMPLETE
        verify_bootstrap(client, config, _build_new_instance_group(config))
    else:
        ensure_storages(client, config)
        restart_required, desired_group = ensure_instance_group(client, config)
        if restart_required:
            # Keep the restart instruction visible even if verification fails.
            LOGGER.warning(
                "MetaIndexer configuration changed for group %s with existing instances; "
                "restart KVCM to apply it",
                config.instance_group_name)
        verify_bootstrap(client, config, desired_group)
        if restart_required:
            return BootstrapOutcome.RESTART_REQUIRED
    if config.meta_storage_type == "local":
        LOGGER.info("bootstrap verified for group %s using local meta storage",
                    config.instance_group_name)
    elif config.rocksdb_path:
        LOGGER.info("bootstrap verified for group %s using rocksdb at %s",
                    config.instance_group_name, config.rocksdb_path)
    else:
        LOGGER.info(
            "bootstrap verified for group %s using meta storage %s at %s:%s",
            config.instance_group_name,
            config.meta_storage_type,
            config.redis_host,
            config.redis_port,
        )
    return BootstrapOutcome.COMPLETE


def main(argv=None):
    parser = argparse.ArgumentParser(description="Initialize KVCM resources from environment variables")
    parser.add_argument(
        "--host",
        default=DEFAULT_ADMIN_URL,
        help="local KVCM Admin HTTP URL (default: %(default)s)",
    )
    parser.add_argument(
        "--reconcile",
        action="store_true",
        help="explicitly update existing Storage and Instance Group resources",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = parse_environment()
        outcome = bootstrap_once(config, AdminClient(args.host), reconcile=args.reconcile)
        if outcome == BootstrapOutcome.FOLLOWER:
            return FOLLOWER_EXIT_CODE
        if outcome == BootstrapOutcome.RESTART_REQUIRED:
            return RESTART_REQUIRED_EXIT_CODE
        return 0
    except NotLeaderError:
        LOGGER.info("local KVCM lost leadership during bootstrap; retry later")
        return FOLLOWER_EXIT_CODE
    except BootstrapError as exc:
        # Expected errors can chain exceptions containing raw configuration values.
        LOGGER.error("bootstrap failed: %s: %s", type(exc).__name__, exc)
        return 1
    except Exception as exc:
        LOGGER.exception(
            "bootstrap failed with unexpected %s: %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
