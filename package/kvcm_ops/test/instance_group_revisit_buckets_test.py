import argparse
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

# Bazel keeps sources under package/kvcm_ops while the wheel exposes kvcm_ops
# as a top-level namespace package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvcm_ops.kvcm.instance_group.util import (
    InstanceGroup,
    InstanceGroupQuota,
    MetaIndexerConfig,
    StorageQuota,
    MetaStorageBackendConfig,
    meta_storage_backend_config_value,
    parse_bucket_boundaries,
    parse_instance_group_args,
    revisit_interval_buckets_value,
)
from kvcm_ops.kvcm.instance_group import update_instance_group


def _make_instance_group(revisit_interval_buckets=""):
    quota = InstanceGroupQuota(1000, [StorageQuota("ST_NFS", 100)])
    return InstanceGroup(
        name="g1",
        storage_candidates=["nfs_01"],
        instance_group_quota=quota,
        quota_group_name="default_quota_group",
        revisit_interval_buckets=revisit_interval_buckets,
    )


def _get_response(revisit_interval_buckets=None):
    instance_group = {
        "name": "g1",
        "storage_candidates": ["nfs_01"],
        "global_quota_group_name": "default_quota_group",
        "max_instance_count": 100,
        "quota": {
            "capacity": 30000000000,
            "quota_config": [{"storage_type": "ST_NFS", "capacity": "10000000000"}],
        },
        "cache_config": {
            "reclaim_strategy": {
                "storage_unique_name": "nfs_01",
                "reclaim_policy": "POLICY_LRU",
                "trigger_strategy": {"used_size": 0, "used_percentage": 0.8},
                "trigger_period_seconds": 60,
                "reclaim_step_size": 1,
                "reclaim_step_percentage": 10,
                "delay_before_delete_ms": 1000,
            },
            "data_storage_strategy": "CPS_PREFER_3FS",
            "meta_indexer_config": {
                "max_key_count": 10000,
                "mutex_shard_num": 1024,
                "batch_key_size": 128,
                "meta_storage_backend_config": {"storage_type": "local", "storage_uri": ""},
            },
        },
        "user_data": "",
        "version": 1,
    }
    if revisit_interval_buckets is not None:
        instance_group["revisit_interval_buckets"] = revisit_interval_buckets
    return {
        "header": {"status": {"code": "OK"}},
        "instance_group": instance_group,
    }


class MetaIndexerConfigCompatibilityTest(unittest.TestCase):
    def test_legacy_search_cache_values_round_trip_with_compatible_output(self):
        value = _get_response()["instance_group"]["cache_config"]["meta_indexer_config"]
        value["meta_cache_policy_config"] = {
            "type": "LRU", "capacity": 1024, "cache_shard_bits": 6, "high_pri_pool_ratio": 0.0
        }
        restored = MetaIndexerConfig.from_json_data(value)
        self.assertEqual(
            {"type": "LRU", "capacity": 1024, "cache_shard_bits": 6, "high_pri_pool_ratio": 0.0},
            restored.to_json_data()["meta_cache_policy_config"])
        self.assertEqual("local", restored.to_json_data()["meta_storage_backend_config"]["storage_type"])


class ParseBucketBoundariesTest(unittest.TestCase):
    def test_valid_boundaries(self):
        self.assertEqual([1.0, 5.0, 30.0, 60.0], parse_bucket_boundaries("1,5,30,60"))
        self.assertEqual([0.5, 1.5, 5.0], parse_bucket_boundaries("0.5,1.5,5.0"))

    def test_whitespace_around_tokens_is_allowed(self):
        self.assertEqual([1.0, 5.0, 30.0], parse_bucket_boundaries(" 1 , 5 , 30 "))

    def test_single_boundary(self):
        self.assertEqual([60.0], parse_bucket_boundaries("60"))

    def test_invalid_values_are_rejected(self):
        invalid_values = (
            "5,1,30",      # not ascending
            "1,5,5,30",    # duplicate
            "-1,5,30",     # negative
            "0,5,30",      # zero
            "1s,5,30",     # trailing chars
            "abc,5,30",    # non numeric
            "1,,5",        # empty token
            ",1,5",        # leading comma
            "1,5,",        # trailing comma
            "inf",         # not finite
            "nan",         # not finite
            " ",           # whitespace only
        )
        for invalid_value in invalid_values:
            with self.subTest(value=invalid_value):
                with self.assertRaises(ValueError):
                    parse_bucket_boundaries(invalid_value)


class RevisitIntervalBucketsValueTest(unittest.TestCase):
    def test_valid_value_is_normalized(self):
        self.assertEqual("1,5,30", revisit_interval_buckets_value(" 1 , 5 ,30 "))

    def test_empty_string_clears_to_server_default(self):
        self.assertEqual("", revisit_interval_buckets_value(""))

    def test_invalid_value_raises_argument_type_error(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            revisit_interval_buckets_value("5,1,30")


class InstanceGroupModelTest(unittest.TestCase):
    def test_idle_timeout_preserves_missing_and_explicit_zero(self):
        data = _get_response()["instance_group"]
        field = "empty_instance_idle_timeout_seconds"
        self.assertNotIn(field, InstanceGroup.from_json_data(data).to_json_data())
        for value in ("0", "300"):
            data[field] = value
            self.assertEqual(value, InstanceGroup.from_json_data(data).to_json_data()[field])
        data[field] = "-1"
        with self.assertRaises(ValueError):
            InstanceGroup.from_json_data(data)

    def test_field_defaults_to_empty(self):
        group = _make_instance_group()
        self.assertEqual("", group.to_json_data()["revisit_interval_buckets"])

    def test_json_round_trip_preserves_field(self):
        group = _make_instance_group("1,5,30,60")
        restored = InstanceGroup.from_json_data(group.to_json_data())
        self.assertEqual("1,5,30,60", restored.to_json_data()["revisit_interval_buckets"])

    def test_missing_json_field_defaults_to_empty(self):
        data = _make_instance_group("1,5,30").to_json_data()
        del data["revisit_interval_buckets"]
        restored = InstanceGroup.from_json_data(data)
        self.assertEqual("", restored.to_json_data()["revisit_interval_buckets"])

    def test_check_rejects_invalid_field(self):
        group = _make_instance_group("1,5,30")
        group._revisit_interval_buckets = "5,1,30"
        with self.assertRaises(RuntimeError):
            group.check()

    def test_constructor_rejects_invalid_field(self):
        with self.assertRaises(RuntimeError):
            _make_instance_group("1,,5")


class ParseInstanceGroupArgsTest(unittest.TestCase):
    def _parse(self, is_create, *extra_args):
        argv = ["prog", "--name", "g1"]
        if is_create:
            argv += ["--storage_candidates", "nfs_01"]
        argv += list(extra_args)
        with patch("sys.argv", argv):
            return parse_instance_group_args(is_create=is_create)

    def test_idle_timeout_update_flag_can_disable_reclaim(self):
        field = "empty_instance_idle_timeout_seconds"
        self.assertFalse(hasattr(self._parse(False), field))
        self.assertEqual(0, getattr(self._parse(False, "--" + field, "0"), field))

    def test_create_defaults_to_empty(self):
        args = self._parse(True)
        self.assertEqual("", args.revisit_interval_buckets)

    def test_create_accepts_and_normalizes_value(self):
        args = self._parse(True, "--revisit_interval_buckets", " 1 ,5 , 30")
        self.assertEqual("1,5,30", args.revisit_interval_buckets)

    def test_create_accepts_explicit_empty(self):
        args = self._parse(True, "--revisit_interval_buckets", "")
        self.assertEqual("", args.revisit_interval_buckets)

    def test_create_rejects_invalid_value(self):
        with self.assertRaises(SystemExit):
            self._parse(True, "--revisit_interval_buckets", "5,1,30")

    def test_update_omitted_keeps_no_attribute(self):
        args = self._parse(is_create=False)
        self.assertFalse(hasattr(args, "revisit_interval_buckets"))

    def test_update_accepts_explicit_value(self):
        args = self._parse(False, "--revisit_interval_buckets", "2,10,60")
        self.assertEqual("2,10,60", args.revisit_interval_buckets)

    def test_update_accepts_explicit_empty(self):
        args = self._parse(False, "--revisit_interval_buckets", "")
        self.assertEqual("", args.revisit_interval_buckets)

    def test_update_rejects_invalid_value(self):
        with self.assertRaises(SystemExit):
            self._parse(False, "--revisit_interval_buckets", "abc")


class UpdateInstanceGroupTest(unittest.TestCase):
    def test_disable_idle_reclaim_on_legacy_default_group(self):
        response = _get_response()
        group = response["instance_group"]
        group["name"] = "default"
        group["cache_config"]["migration_config"] = {"copy_max_concurrency": 4}
        group["cache_config"]["reclaim_strategy"]["storage_unique_name"] = ""
        argv = ["prog", "--name", "default", "--empty_instance_idle_timeout_seconds", "0"]
        with patch("sys.argv", argv), patch.object(update_instance_group, "http_post") as post:
            post.side_effect = [response, {"header": {"status": {"code": "OK"}}}]
            update_instance_group.main()
            updated = post.call_args_list[1].args[2]["instance_group"]
            self.assertEqual("0", updated["empty_instance_idle_timeout_seconds"])
            self.assertEqual({"copy_max_concurrency": 4}, updated["cache_config"]["migration_config"])
            self.assertEqual("nfs_01", updated["cache_config"]["reclaim_strategy"]["storage_unique_name"])

    def _update_user_data(self, response):
        with patch("sys.argv", ["prog", "--name", "g1", "--user_data", "changed"]), \
             patch.object(update_instance_group, "http_post") as post:
            post.side_effect = [response, {"header": {"status": {"code": "OK"}}}]
            update_instance_group.main()
            updated = post.call_args_list[1].args[2]["instance_group"]
            self.assertEqual("changed", updated["user_data"])
            return updated

    def test_update_preserves_migration_config(self):
        migration = {
            "copy_max_concurrency": 4,
            "copy_max_inflight_bytes": "12884901888",
            "strategies": [{
                "source_storage_name": "nfs_01",
                "target_storage_name": "cold_ssd",
                "trigger_threshold": 0.7,
                "method_configs": {"copy": {"enabled": True}, "mark": {"enabled": False}},
                "retention": "MIGRATION_RETENTION_KEEP_BOTH",
            }],
        }
        for config in (migration, {}):
            with self.subTest(config=config):
                response = _get_response()
                response["instance_group"]["cache_config"]["migration_config"] = config
                updated = self._update_user_data(response)
                self.assertEqual(config, updated["cache_config"]["migration_config"])

    def test_update_omits_missing_migration_config(self):
        updated = self._update_user_data(_get_response())
        self.assertNotIn("migration_config", updated["cache_config"])

    def test_update_preserves_memory_primary(self):
        response = _get_response()
        storage = response["instance_group"]["cache_config"]["meta_indexer_config"]["meta_storage_backend_config"]
        storage.update(storage_type="cached", storage_uri="redis://backup:6379/?persistent_type=async_redis",
                       memory_primary=True, force_deleting_async_enqueue=False)
        updated = self._update_user_data(response)
        self.assertEqual(storage, updated["cache_config"]["meta_indexer_config"]["meta_storage_backend_config"])

    def _run_update(self, server_buckets, *extra_args):
        with patch("sys.argv", ["prog", "--name", "g1", *extra_args]), \
             patch.object(update_instance_group, "http_post") as mock_http_post:
            mock_http_post.side_effect = [
                _get_response(server_buckets),
                {"header": {"status": {"code": "OK"}}},
            ]
            update_instance_group.main()
            request = mock_http_post.call_args_list[1].args[2]
            return request["instance_group"]["revisit_interval_buckets"]

    def test_omitted_preserves_server_value(self):
        self.assertEqual("1,5,30", self._run_update("1,5,30", "--user_data", "changed"))

    def test_explicit_value_overrides_server_value(self):
        self.assertEqual("2,10,60", self._run_update("1,5,30", "--revisit_interval_buckets", "2,10,60"))

    def test_explicit_empty_clears_server_value(self):
        self.assertEqual("", self._run_update("1,5,30", "--revisit_interval_buckets", ""))

    def test_missing_server_field_stays_empty_when_omitted(self):
        self.assertEqual("", self._run_update(None, "--user_data", "changed"))


class MemoryPrimaryConfigTest(unittest.TestCase):
    def test_defaults_and_round_trip(self):
        defaults = MetaStorageBackendConfig().to_json_data()
        self.assertFalse(defaults["memory_primary"])
        self.assertTrue(defaults["force_deleting_async_enqueue"])
        legacy = {"storage_type": "local", "storage_uri": ""}
        restored_legacy = MetaStorageBackendConfig.from_json_data(legacy).to_json_data()
        self.assertFalse(restored_legacy["memory_primary"])
        self.assertTrue(restored_legacy["force_deleting_async_enqueue"])
        data = {"storage_type": "cached", "storage_uri": "redis://backup:6379/?persistent_type=async_redis",
                "memory_primary": True, "force_deleting_async_enqueue": False}
        self.assertEqual(data, MetaStorageBackendConfig.from_json_data(data).to_json_data())

    def test_cli(self):
        for value in ("local", "cached,redis://backup:6379/?persistent_type=async_redis,false"):
            self.assertFalse(meta_storage_backend_config_value(value).to_json_data()["memory_primary"])
        self.assertTrue(meta_storage_backend_config_value(
            "cached,redis://backup:6379/?persistent_type=async_redis,true").to_json_data()["memory_primary"])
        forced_disabled = meta_storage_backend_config_value(
            "cached,redis://backup:6379/?persistent_type=async_redis,true,false").to_json_data()
        self.assertTrue(forced_disabled["memory_primary"])
        self.assertFalse(forced_disabled["force_deleting_async_enqueue"])
        with self.assertRaises(argparse.ArgumentTypeError):
            meta_storage_backend_config_value("cached,redis://backup:6379/,maybe")
        with self.assertRaises(RuntimeError):
            MetaStorageBackendConfig(memory_primary="false")
        with self.assertRaises(RuntimeError):
            MetaStorageBackendConfig(force_deleting_async_enqueue="false")


if __name__ == "__main__":
    unittest.main()
