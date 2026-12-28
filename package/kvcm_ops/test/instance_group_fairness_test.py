import argparse
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

# Bazel keeps sources under package/kvcm_ops while the wheel exposes kvcm_ops
# as a top-level namespace package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvcm_ops.kvcm.instance_group import update_instance_group
from kvcm_ops.kvcm.instance_group.util import (
    CacheConfig,
    InstanceGroup,
    InstanceGroupQuota,
    ReclaimStrategy,
    StorageQuota,
    instance_reclaim_budget_policy_value,
    parse_instance_group_args,
)


def _make_instance_group(instance_reclaim_budget_policy="USAGE_PROPORTIONAL"):
    quota = InstanceGroupQuota(1000, [StorageQuota("ST_NFS", 100)])
    reclaim_strategy = ReclaimStrategy(
        storage_unique_name="nfs_01",
        instance_reclaim_budget_policy=instance_reclaim_budget_policy,
    )
    return InstanceGroup(
        name="g1",
        storage_candidates=["nfs_01"],
        instance_group_quota=quota,
        quota_group_name="default_quota_group",
        cache_config=CacheConfig(reclaim_strategy=reclaim_strategy),
    )


class ReclaimStrategyBudgetPolicyTest(unittest.TestCase):
    def test_defaults_to_group_lru(self):
        self.assertEqual(
            "GROUP_LRU",
            ReclaimStrategy().to_json_data()["instance_reclaim_budget_policy"])

    def test_json_round_trip_preserves_fixed_per_instance(self):
        data = ReclaimStrategy(instance_reclaim_budget_policy="FIXED_PER_INSTANCE").to_json_data()
        restored = ReclaimStrategy.from_json_data(data)
        self.assertEqual(
            "FIXED_PER_INSTANCE",
            restored.to_json_data()["instance_reclaim_budget_policy"])

    def test_missing_json_field_defaults_to_group_lru(self):
        data = ReclaimStrategy(instance_reclaim_budget_policy="FIXED_PER_INSTANCE").to_json_data()
        del data["instance_reclaim_budget_policy"]
        restored = ReclaimStrategy.from_json_data(data)
        self.assertEqual(
            "GROUP_LRU",
            restored.to_json_data()["instance_reclaim_budget_policy"])

    def test_unknown_policy_is_rejected(self):
        data = ReclaimStrategy().to_json_data()
        data["instance_reclaim_budget_policy"] = "UNKNOWN"
        with self.assertRaises(RuntimeError):
            ReclaimStrategy.from_json_data(data)

    def test_group_lru_round_trip_and_policy_validation(self):
        for mode in ("GROUP_LRU", "USAGE_PROPORTIONAL", "FIXED_PER_INSTANCE"):
            data = ReclaimStrategy(instance_reclaim_budget_policy=mode).to_json_data()
            self.assertEqual(mode, ReclaimStrategy.from_json_data(data).to_json_data()["instance_reclaim_budget_policy"])
        for policy in ("POLICY_LFU", "POLICY_TTL"):
            with self.assertRaises(RuntimeError):
                ReclaimStrategy(reclaim_policy=policy, instance_reclaim_budget_policy="GROUP_LRU")
            ReclaimStrategy(reclaim_policy=policy, instance_reclaim_budget_policy="USAGE_PROPORTIONAL")


class BudgetPolicyValueTest(unittest.TestCase):
    def test_valid_values(self):
        for value, expected in (
                ("usage_proportional", "USAGE_PROPORTIONAL"),
                ("USAGE_PROPORTIONAL", "USAGE_PROPORTIONAL"),
                ("fixed_per_instance", "FIXED_PER_INSTANCE"),
                ("FIXED_PER_INSTANCE", "FIXED_PER_INSTANCE"),
                ("group_lru", "GROUP_LRU")):
            with self.subTest(value=value):
                self.assertEqual(expected, instance_reclaim_budget_policy_value(value))

    def test_invalid_value(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            instance_reclaim_budget_policy_value("yes")


class ParseInstanceGroupArgsTest(unittest.TestCase):
    def _parse(self, is_create, *extra_args):
        argv = ["prog", "--name", "g1"]
        if is_create:
            argv += ["--storage_candidates", "nfs_01"]
        argv += list(extra_args)
        with patch("sys.argv", argv):
            return parse_instance_group_args(is_create=is_create)

    def test_create_defaults_to_group_lru(self):
        self.assertEqual("GROUP_LRU", self._parse(True).instance_reclaim_budget_policy)

    def test_group_lru_location_read_batch_size(self):
        self.assertEqual(0, self._parse(True).group_lru_location_read_batch_size)
        args = self._parse(True, "--group_lru_location_read_batch_size", "1024")
        self.assertEqual(1024, args.group_lru_location_read_batch_size)
        self.assertFalse(hasattr(self._parse(False), "group_lru_location_read_batch_size"))

    def test_max_slices_per_group(self):
        self.assertEqual(0, self._parse(True).max_slices_per_group)
        self.assertEqual(6, self._parse(True, "--max_slices_per_group", "6").max_slices_per_group)
        self.assertFalse(hasattr(self._parse(False), "max_slices_per_group"))

    def test_create_accepts_fixed_per_instance(self):
        self.assertEqual(
            "FIXED_PER_INSTANCE",
            self._parse(True, "--instance_reclaim_budget_policy", "fixed_per_instance")
            .instance_reclaim_budget_policy)

    def test_adaptive_reclaim_override(self):
        self.assertTrue(self._parse(True).adaptive_reclaim_enabled)
        self.assertFalse(hasattr(self._parse(False), "adaptive_reclaim_enabled"))
        for value, expected in (("true", True), ("false", False)):
            args = self._parse(False, "--adaptive_reclaim_enabled", value)
            self.assertIs(expected, args.adaptive_reclaim_enabled)

    def test_gc_deleting_cleanup_override(self):
        self.assertTrue(self._parse(True).gc_deleting_cleanup_enabled)
        self.assertFalse(self._parse(False, "--gc_deleting_cleanup_enabled", "false").gc_deleting_cleanup_enabled)

    def test_reclaim_scale_creation_and_update(self):
        args = self._parse(True, "--adaptive_reclaim_locations_scale", "0.5",
                           "--adaptive_reclaim_bytes_scale", "2.25",
                           "--adaptive_reclaim_decay_factor", "0.8")
        self.assertEqual(0.5, args.adaptive_reclaim_locations_scale)
        self.assertEqual(2.25, args.adaptive_reclaim_bytes_scale)
        self.assertEqual(0.8, args.adaptive_reclaim_decay_factor)
        self.assertEqual(0.0, self._parse(True).adaptive_reclaim_decay_factor)
        self.assertFalse(hasattr(self._parse(False), "adaptive_reclaim_bytes_scale"))
        self.assertFalse(hasattr(self._parse(False), "adaptive_reclaim_decay_factor"))

    def test_update_omitted_keeps_no_attribute(self):
        self.assertFalse(hasattr(self._parse(False), "instance_reclaim_budget_policy"))

    def test_update_accepts_explicit_value(self):
        self.assertEqual(
            "USAGE_PROPORTIONAL",
            self._parse(False, "--instance_reclaim_budget_policy", "usage_proportional")
            .instance_reclaim_budget_policy)


class UpdateInstanceGroupTest(unittest.TestCase):
    def _run_update(self, server_policy, *extra_args):
        instance_group = _make_instance_group(server_policy).to_json_data()
        with patch("sys.argv", ["prog", "--name", "g1", *extra_args]), \
             patch.object(update_instance_group, "http_post") as mock_http_post:
            mock_http_post.side_effect = [
                {"header": {"status": {"code": "OK"}}, "instance_group": instance_group},
                {"header": {"status": {"code": "OK"}}},
            ]
            update_instance_group.main()
            request = mock_http_post.call_args_list[1].args[2]
            return request["instance_group"]["cache_config"]["reclaim_strategy"][
                "instance_reclaim_budget_policy"]

    def test_group_lru_window_can_be_preserved_updated_and_reset(self):
        self._check_reclaim_setting("group_lru_location_read_batch_size", 1024, 512, 65536)

    def test_max_slices_per_group_can_be_preserved_updated_and_reset(self):
        self._check_reclaim_setting("max_slices_per_group", 6, 64, 64)

    def _check_reclaim_setting(self, field, current, new_value, maximum):
        group = _make_instance_group("GROUP_LRU").to_json_data()
        group["cache_config"]["reclaim_strategy"][field] = current
        for args, expected in ((["--user_data", "update"], current), (["--" + field, str(new_value)], new_value),
                               (["--" + field, "0"], None)):
            with patch("sys.argv", ["prog", "--name", "g1", *args]), \
                    patch.object(update_instance_group, "http_post") as post:
                post.side_effect = [{"header": {"status": {"code": "OK"}}, "instance_group": group},
                                    {"header": {"status": {"code": "OK"}}}]
                update_instance_group.main()
                updated = post.call_args_list[1].args[2]["instance_group"]
                self.assertEqual(expected, updated["cache_config"]["reclaim_strategy"].get(field))
        for value in (-1, maximum + 1):
            with self.assertRaises(RuntimeError):
                self._run_update("GROUP_LRU", "--" + field, str(value))

    def test_reclaim_scale_can_be_updated_and_reset_independently(self):
        group = _make_instance_group().to_json_data()
        group["adaptive_reclaim_locations_scale"] = 0.5
        group["adaptive_reclaim_bytes_scale"] = 2.0
        group["adaptive_reclaim_decay_factor"] = 0.85
        with patch("sys.argv", ["prog", "--name", "g1", "--adaptive_reclaim_locations_scale", "0",
                                "--adaptive_reclaim_decay_factor", "1.0"]), \
             patch.object(update_instance_group, "http_post") as post:
            post.side_effect = [{"header": {"status": {"code": "OK"}}, "instance_group": group},
                                {"header": {"status": {"code": "OK"}}}]
            update_instance_group.main()
            updated = post.call_args_list[1].args[2]["instance_group"]
            self.assertNotIn("adaptive_reclaim_locations_scale", updated)
            self.assertEqual(2.0, updated["adaptive_reclaim_bytes_scale"])
            self.assertEqual(1.0, updated["adaptive_reclaim_decay_factor"])
        with patch("sys.argv", ["prog", "--name", "g1", "--adaptive_reclaim_decay_factor", "0"]), \
             patch.object(update_instance_group, "http_post") as post:
            post.side_effect = [{"header": {"status": {"code": "OK"}}, "instance_group": group},
                                {"header": {"status": {"code": "OK"}}}]
            update_instance_group.main()
            updated = post.call_args_list[1].args[2]["instance_group"]
            self.assertNotIn("adaptive_reclaim_decay_factor", updated)

    def test_invalid_reclaim_scale_is_not_submitted(self):
        for value in ("-0.1", "nan", "inf"):
            with self.assertRaises(RuntimeError):
                self._run_update("GROUP_LRU", "--adaptive_reclaim_bytes_scale", value)
        for value in ("-0.1", "0.1", "0.49", "1.01", "nan", "inf"):
            with self.assertRaises(RuntimeError):
                self._run_update("GROUP_LRU", "--adaptive_reclaim_decay_factor", value)

    def test_adaptive_reclaim_off_survives_unrelated_updates(self):
        group = _make_instance_group().to_json_data()
        group["adaptive_reclaim_enabled"] = False
        group["gc_deleting_cleanup_enabled"] = False
        for args, adaptive, cleanup in ((["--user_data", "update"], False, False),
                                        (["--adaptive_reclaim_enabled", "true"], True, False),
                                        (["--gc_deleting_cleanup_enabled", "true"], False, True)):
            with patch("sys.argv", ["prog", "--name", "g1", *args]), \
                 patch.object(update_instance_group, "http_post") as post:
                post.side_effect = [{"header": {"status": {"code": "OK"}}, "instance_group": group},
                                    {"header": {"status": {"code": "OK"}}}]
                update_instance_group.main()
                updated = post.call_args_list[1].args[2]["instance_group"]
                self.assertIs(adaptive, updated["adaptive_reclaim_enabled"])
                self.assertIs(cleanup, updated["gc_deleting_cleanup_enabled"])

    def test_omitted_preserves_fixed_per_instance_from_server(self):
        self.assertEqual(
            "FIXED_PER_INSTANCE",
            self._run_update("FIXED_PER_INSTANCE", "--user_data", "changed"))

    def test_omitted_preserves_group_lru_from_server(self):
        self.assertEqual("GROUP_LRU", self._run_update("GROUP_LRU", "--user_data", "changed"))

    def test_omitted_preserves_usage_proportional_from_server(self):
        self.assertEqual("USAGE_PROPORTIONAL", self._run_update("USAGE_PROPORTIONAL", "--user_data", "changed"))

    def test_explicit_value_overrides_server_value(self):
        self.assertEqual(
            "USAGE_PROPORTIONAL",
            self._run_update(
                "FIXED_PER_INSTANCE",
                "--instance_reclaim_budget_policy",
                "USAGE_PROPORTIONAL"))


if __name__ == "__main__":
    unittest.main()
