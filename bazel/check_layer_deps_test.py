#!/usr/bin/env python3
"""Unit tests for bazel/check_layer_deps.py."""

import unittest

from bazel import check_layer_deps


class CheckLayerDepsTest(unittest.TestCase):
    def test_allows_downward_core_chain(self):
        edges = [
            ("//src/master:main", "//src/master/service:service"),
            ("//src/master/service:server", "//src/master/manager:cache_manager"),
            ("//src/master/manager:cache_manager", "//src/master/meta:meta_indexer"),
            ("//src/master/meta:meta_indexer", "//src/master/config:config"),
            ("//src/master/config:config", "//src/master/data_storage:data_storage"),
            ("//src/master/data_storage:data_storage", "//src/master/common:common"),
        ]
        self.assertEqual(check_layer_deps.check_edges(edges), [])

    def test_allows_documented_reverse_edges(self):
        edges = [
            ("//src/master/common:request_context", "//src/master/metrics:metrics_collector"),
            ("//src/master/metrics:metrics_reporter", "//src/master/manager:cache_manager"),
            ("//src/master/event/spec_events:spec_events", "//src/master/meta:cache_location"),
            ("//src/master/optimizer/index:index", "//src/master/meta:cache_location"),
            (
                "//kv_cache_manager/client/src/internal/stub:base_stub",
                "//src/master/service/util:manager_message_proto_util",
            ),
        ]
        self.assertEqual(check_layer_deps.check_edges(edges), [])

    def test_rejects_upward_core_chain_edges(self):
        forbidden = [
            ("//src/master/common:logger", "//src/master/data_storage:common_define"),
            ("//src/master/common:logger", "//src/master/metrics:metrics_reporter"),
            ("//src/master/data_storage:data_storage", "//src/master/config:config"),
            ("//src/master/config:config", "//src/master/meta:cache_location"),
            ("//src/master/meta:meta_indexer", "//src/master/manager:cache_manager"),
            ("//src/master/manager:cache_manager", "//src/master/service:server"),
            ("//src/master/service:server", "//src/master/optimizer:online_optimizer_server"),
            ("//kv_cache_manager/client:client_impl", "//src/master/manager:cache_manager"),
            ("//src/master/optimizer/index:index", "//src/master/meta:meta_indexer"),
        ]
        violations = check_layer_deps.check_edges(forbidden)
        self.assertEqual(len(violations), len(forbidden))

    def test_rejects_visibility_public_bypass(self):
        vis = [
            ("//src/master/manager:cache_manager", "//src/master:layer_manager_visibility"),
            ("//src/master/meta:meta_indexer", "//visibility:public"),
            ("//src/master/common:common", "//visibility:public"),
        ]
        violations = check_layer_deps.check_visibilities(vis)
        self.assertEqual(len(violations), 1)
        self.assertIn("//src/master/meta:meta_indexer", violations[0])
        self.assertIn("//src/master:layer_meta_visibility", violations[0])

    def test_rejects_unapproved_explicit_visibility_grant(self):
        vis = [
            ("//src/master/manager:cache_manager", "//src/master/metrics:__pkg__"),  # allowed
            ("//src/master/manager:cache_manager", "//src/master/meta:__pkg__"),  # forbidden!
            ("//src/master/meta:cache_location", "//src/master/optimizer:__subpackages__"),  # allowed
        ]
        violations = check_layer_deps.check_visibilities(vis)
        self.assertEqual(len(violations), 1)
        self.assertIn("//src/master/meta:__pkg__", violations[0])


if __name__ == "__main__":
    unittest.main()
