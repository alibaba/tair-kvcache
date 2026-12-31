import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvcm_ops.kvcm.instance import get_instance
from kvcm_ops.kvcm.instance_group import get_instance_group


class CacheSizingTest(unittest.TestCase):
    def run_command(self, command, response):
        option = "-i" if command is get_instance else "-n"
        with patch("sys.argv", ["prog", option, "example"]), \
             patch.object(command, "http_post", return_value=response) as post, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            command.main()
        post.assert_called_once()
        return json.loads(output.getvalue().split("respose:\n", 1)[1])

    def check_display(self, command, raw, capacity, bits, ratio):
        field = "instance_info" if command is get_instance else "instance_group"
        original = {"header": {"status": {"code": "OK"}, "request_id": "r1"}, field: {"version": 3}}
        response = dict(original, cache_sizing=dict(raw, max_total_index_capacity_ratio=0.8))
        expected = dict(original, cache_sizing={
            "capacity": capacity,
            "num_shard_bits": bits,
            "group_index_capacity_ratio": ratio,
            "max_total_index_capacity_ratio": 0.8,
        })
        self.assertEqual(expected, self.run_command(command, response))

    def test_group_shows_configured_mode_without_actual_values(self):
        self.check_display(get_instance_group, {
            "capacity_auto": True, "num_shard_bits_auto": True, "group_index_capacity_ratio": 0.75,
        }, "auto", "auto", 0.75)
        self.check_display(get_instance_group, {
            "capacity_mib": "409600", "num_shard_bits_auto": True,
        }, "409600 MiB", "auto", None)
        self.check_display(get_instance_group, {
            "capacity_auto": True, "group_index_capacity_ratio": 0.4, "num_shard_bits": 0,
        }, "auto", "0", 0.4)

    def test_instance_shows_actual_values_for_each_automatic_field(self):
        self.check_display(get_instance, {
            "capacity_auto": True, "capacity_mib": "196608", "group_index_capacity_ratio": 0.75,
            "num_shard_bits_auto": True, "num_shard_bits": 16,
        }, "auto(actual:196608 MiB)", "auto(actual:16)", 0.75)
        self.check_display(get_instance, {
            "capacity_mib": 1, "num_shard_bits_auto": True, "num_shard_bits": 0, "group_index_capacity_ratio": 0,
        }, "1 MiB", "auto(actual:0)", None)
        self.check_display(get_instance, {
            "capacity_mib": 409600, "num_shard_bits": 17,
        }, "409600 MiB", "17", None)

    def test_old_master_ratio_is_displayed_under_the_new_name(self):
        for command in (get_instance_group, get_instance):
            self.check_display(command, {"capacity_auto": True, "index_capacity_ratio": 0.5}, "auto", None, 0.5)
            self.check_display(command, {
                "capacity_auto": True, "index_capacity_ratio": 0.5, "group_index_capacity_ratio": 0.4,
            }, "auto", None, 0.4)

    def test_legacy_unavailable_and_error_responses_are_unchanged(self):
        for command in (get_instance_group, get_instance):
            for response in (
                {"header": {"status": {"code": "OK"}}},
                {"header": {"status": {"code": "OK"}}, "cache_sizing": None},
                {"header": {"status": {"code": "INTERNAL_ERROR"}}, "cache_sizing": {"capacity_auto": True}},
            ):
                with self.subTest(command=command.__name__, response=response):
                    self.assertEqual(response, self.run_command(command, response))


if __name__ == "__main__":
    unittest.main()
