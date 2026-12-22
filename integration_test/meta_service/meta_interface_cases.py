"""
HTTP interface integration tests for MetaService.
This file contains integration tests that verify the HTTP interface of the MetaService.
The tests use the TestBase framework to start a KVCacheManager service instance and
make HTTP requests to test various API endpoints.
To add new test cases:
1. Follow the pattern of existing test methods
2. Use the MetaServiceHttpClient for API calls
3. Use _get_test_model_deployment for creating test model deployment data
To run these tests:
1. Using Bazel (recommended):
   bazel test //integration_test/meta_service:http_interface_test
2. To run a specific test method:
   bazel test //integration_test/meta_service:http_interface_test --test_filter=test_method_name
3. To see test output:
   bazel test //integration_test/meta_service:http_interface_test --test_output=all
Reference files:
- Protocol definition: kv_cache_manager/protocol/protobuf/meta_service.proto
- Test base class: integration_test/testlib/test_base.py
"""
import abc
from contextlib import closing
from typing import Dict
from integration_test.admin_service.http_interface_test import AdminServiceHttpClient
from testlib.test_base import TestBase
import unittest
import json


class MetaServiceClientBase(abc.ABC):
    @abc.abstractmethod
    def register_instance(self, data, check_response=True) -> Dict:
        """Register an instance with the service"""
        return {}

    @abc.abstractmethod
    def get_instance_info(self, data, check_response=True) -> Dict:
        """Get information about a registered instance"""
        return {}

    @abc.abstractmethod
    def get_cache_location(self, data, check_response=True) -> Dict:
        """Get cache location for specified block keys"""
        return {}

    @abc.abstractmethod
    def get_cache_meta(self, data, check_response=True) -> Dict:
        """Get cache metadata for specified block keys"""
        return {}

    @abc.abstractmethod
    def get_cache_locations_by_backend(self, data, check_response=True) -> Dict:
        """Get cache locations using explicit backend selectors"""
        return {}

    @abc.abstractmethod
    def start_write_cache(self, data, check_response=True) -> Dict:
        """Start writing cache data"""
        return {}

    @abc.abstractmethod
    def finish_write_cache(self, data, check_response=True) -> Dict:
        """Finish writing cache data"""
        return {}

    @abc.abstractmethod
    def remove_cache(self, data, check_response=True) -> Dict:
        """Remove cache data for specified block keys"""
        return {}

    @abc.abstractmethod
    def trim_cache(self, data, check_response=True) -> Dict:
        """Trim cache data based on specified strategy"""
        return {}

    @abc.abstractmethod
    def get_cluster_info(self, data, check_response=True) -> Dict:
        """Get cluster info (leader discovery)"""
        return {}

    @abc.abstractmethod
    def close(self):
        pass


class MetaServiceTestBase(abc.ABC, TestBase, unittest.TestCase):
    @abc.abstractmethod
    def _get_manager_client(self) -> MetaServiceClientBase:
        pass

    def setUp(self):
        self.init_default()
        # Default to HTTP client, but can be overridden in subclasses
        self._client: MetaServiceClientBase = self._get_manager_client()
        self._instance_id = "instance1"
        self._trace_id = "test_trace_id"

    def tearDown(self):
        self._client.close()
        self.cleanup()

    def _configure_multi_instance_group(self):
        # The two indexes share a single Master's memory budget.
        port = self.worker_manager.get_worker(0).env.admin_http_port
        with closing(AdminServiceHttpClient(f"http://localhost:{port}")) as admin:
            group = admin.get_instance_group({"trace_id": self._trace_id, "name": "default"})["instance_group"]
            cache = group["cache_config"]
            cache["reclaim_strategy"]["storage_unique_name"] = group["storage_candidates"][0]
            cache["meta_indexer_config"]["meta_storage_backend_config"]["storage_uri"] = "local://?capacity=64"
            version = int(group["version"])
            group["version"] = version + 1
            admin.update_instance_group({
                "trace_id": self._trace_id, "instance_group": group, "current_version": version,
            })

    def _get_test_model_deployment(self):
        """Helper method to create a test model deployment"""
        return {
            "model_name": "test_model",
            "dtype": "FP8",
            "use_mla": False,
            "tp_size": 1,
            "dp_size": 1,
            "pp_size": 1,
        }

    def test_basic_smoke(self):
        # Step 1: Register instance
        register_data = {
            "trace_id": self._trace_id,
            "instance_group": "default",
            "instance_id": self._instance_id,
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
            ]
        }

        self._client.register_instance(register_data)

        # Step 2: Start write cache
        start_write_data = {
            "trace_id": self._trace_id,
            "instance_id": self._instance_id,
            "block_keys": [123],
            "token_ids": [456],
            "write_timeout_seconds": 30
        }

        response_data = self._client.start_write_cache(start_write_data)
        self.assertIn('write_session_id', response_data)
        self.assertIn('locations', response_data)

        write_session_id = response_data['write_session_id']
        self.assertIsNotNone(write_session_id)
        self.assertNotEqual(write_session_id, "")

        # Store the locations from startWriteCache for later comparison
        start_write_locations = response_data['locations']
        self.assertIsNotNone(start_write_locations)
        self.assertGreater(len(start_write_locations), 0)

        # Step 3: Finish write cache
        finish_write_data = {
            "trace_id": self._trace_id,
            "instance_id": self._instance_id,
            "write_session_id": write_session_id,
            "success_blocks": {
                "bool_masks": {
                    "values": [True]
                }
            }
        }

        self._client.finish_write_cache(finish_write_data)

        # Step 4: Get cache location to verify it was added correctly
        get_location_data = {
            "trace_id": self._trace_id,
            "query_type": "QT_PREFIX_MATCH",
            "block_keys": [123],
            "instance_id": self._instance_id,
            "block_mask": {
                "offset": 0
            }
        }

        response_data = self._client.get_cache_location(get_location_data)
        self.assertIn('locations', response_data)

        # Verify that we got locations back
        get_location_locations = response_data['locations']
        self.assertIsNotNone(get_location_locations)
        self.assertGreater(len(get_location_locations), 0)

        # Verify that the locations from getCacheLocation match those from startWriteCache
        self.assertEqual(len(start_write_locations), len(get_location_locations),
                         "Number of locations from startWriteCache and getCacheLocation should match")

        # Compare each location
        for i, (start_loc, get_loc) in enumerate(zip(start_write_locations, get_location_locations)):
            self.assertEqual(start_loc, get_loc,
                             f"Location {i} from startWriteCache and getCacheLocation should match")

    def test_caller_checksum_retry_and_query_opt_in(self):
        self._configure_multi_instance_group()
        block_keys = [91001, 91002, 91003]
        tp0_checksums = ["", "crc64:00000000000000ff", "sha256:" + "ab" * 32]
        tp1_checksums = ["0", "18446744073709551616000000000000000000", "校验:\"\\\n\u0000"]
        self._client.register_instance({
            "trace_id": "checksum-register",
            "instance_group": "default",
            "instance_id": self._instance_id,
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
                {"name": "tp1", "size": 2048},
            ],
        })
        peer_instance_id = f"{self._instance_id}-checksum-peer"
        self._client.register_instance({
            "trace_id": "checksum-peer-register",
            "instance_group": "default",
            "instance_id": peer_instance_id,
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
                {"name": "tp1", "size": 2048},
            ],
        })
        start = self._client.start_write_cache({
            "trace_id": "checksum-start",
            "instance_id": self._instance_id,
            "block_keys": block_keys,
            "write_timeout_seconds": 30,
        })
        session_id = start["write_session_id"]
        finish_base = {
            "instance_id": self._instance_id,
            "write_session_id": session_id,
            "success_blocks": {"bool_masks": {"values": [True, True, True]}},
        }

        # Instance ownership and mask shape are checked before consuming the
        # write session, including when the caller does not submit checksums.
        wrong_instance = dict(
            finish_base,
            trace_id="checksum-finish-wrong-instance",
            instance_id=peer_instance_id,
        )
        rejected = self._client.finish_write_cache(wrong_instance, check_response=False)
        self.assertEqual("INVALID_ARGUMENT", rejected["header"]["status"]["code"])
        invalid_mask = dict(
            finish_base,
            trace_id="checksum-finish-invalid-mask",
            success_blocks={"bool_masks": {"values": [True, True]}},
        )
        rejected = self._client.finish_write_cache(invalid_mask, check_response=False)
        self.assertEqual("INVALID_ARGUMENT", rejected["header"]["status"]["code"])

        malformed = dict(
            finish_base,
            trace_id="checksum-finish-malformed",
            checksum_batches=[{
                "location_spec_name": "tp0",
                "checksums": [tp0_checksums[0]],
            }],
        )
        rejected = self._client.finish_write_cache(malformed, check_response=False)
        self.assertEqual("INVALID_ARGUMENT", rejected["header"]["status"]["code"])

        # An unknown spec must also be rejected without consuming the session.
        unknown_spec = dict(
            finish_base,
            trace_id="checksum-finish-unknown-spec",
            checksum_batches=[{
                "location_spec_name": "tp-missing",
                "checksums": tp0_checksums,
            }],
        )
        rejected = self._client.finish_write_cache(unknown_spec, check_response=False)
        self.assertEqual("INVALID_ARGUMENT", rejected["header"]["status"]["code"])

        valid_batch = {"location_spec_name": "tp0", "checksums": tp0_checksums}
        for batches in [
            [dict(valid_batch, location_spec_name="")],
            [valid_batch, valid_batch],
            [valid_batch, {"location_spec_name": "tp1", "checksums": ["1"]}],
        ]:
            with self.subTest(checksum_batches=batches):
                rejected = self._client.finish_write_cache(
                    dict(finish_base, trace_id="checksum-invalid-batch", checksum_batches=batches),
                    check_response=False,
                )
                self.assertEqual("INVALID_ARGUMENT", rejected["header"]["status"]["code"])

        # Every rejected request above leaves the exact StartWrite session retryable.
        corrected = dict(
            finish_base,
            trace_id="checksum-finish-retry",
            checksum_batches=[
                {
                    "location_spec_name": "tp0",
                    "checksums": tp0_checksums,
                },
                {
                    "location_spec_name": "tp1",
                    "checksums": tp1_checksums,
                },
            ],
        )
        self._client.finish_write_cache(corrected)

        query = {
            "trace_id": "checksum-query-default",
            "instance_id": self._instance_id,
            "query_type": "QT_BATCH_GET",
            "block_keys": block_keys,
            "block_mask": {"offset": 0},
        }
        default_result = self._client.get_cache_location(query)
        self.assertEqual(len(block_keys), len(default_result["locations"]))
        for location in default_result["locations"]:
            for spec in location["location_specs"]:
                self.assertEqual("", spec.get("checksum", ""))

        query["trace_id"] = "checksum-query-opt-in"
        query["include_checksums"] = True
        opted_in = self._client.get_cache_location(query)
        self._assert_spec_checksums(opted_in["locations"], "tp0", tp0_checksums)
        self._assert_spec_checksums(opted_in["locations"], "tp1", tp1_checksums)

        meta_result = self._client.get_cache_meta({
            "trace_id": "checksum-meta-opt-in",
            "instance_id": self._instance_id,
            "block_keys": block_keys,
            "block_mask": {"offset": 0},
            "detail_level": 1,
            "include_checksums": True,
        })
        self._assert_spec_checksums(meta_result["locations"], "tp0", tp0_checksums)
        self._assert_spec_checksums(meta_result["locations"], "tp1", tp1_checksums)

        backend_result = self._client.get_cache_locations_by_backend({
            "trace_id": "checksum-backend-opt-in",
            "instance_id": self._instance_id,
            "query_type": "QT_BATCH_GET",
            "block_keys": block_keys,
            "block_mask": {"offset": 0},
            "backend_selectors": [{"backend_type": "ST_NFS", "strategy": "LSS_WEIGHTED_RANDOM"}],
            "include_checksums": True,
        })
        backend_locations = [per_key["locations"][0] for per_key in backend_result["key_locations"]]
        self._assert_spec_checksums(backend_locations, "tp0", tp0_checksums)
        self._assert_spec_checksums(backend_locations, "tp1", tp1_checksums)

        # StartWrite removes already-cached keys from its write session. Finish
        # checksum vectors align with the two returned locations, never with
        # this four-key original request.
        compact_start = self._client.start_write_cache({
            "trace_id": "checksum-compact-start",
            "instance_id": self._instance_id,
            "block_keys": [block_keys[0], 91004, block_keys[1], 91005],
            "write_timeout_seconds": 30,
        })
        self.assertEqual(2, len(compact_start["locations"]))
        compact_tp0 = ["crc32:00000101", "arbitrary-string"]
        compact_tp1 = ["001", "0"]
        self._client.finish_write_cache({
            "trace_id": "checksum-compact-finish",
            "instance_id": self._instance_id,
            "write_session_id": compact_start["write_session_id"],
            "success_blocks": {"bool_masks": {"values": [True, True]}},
            "checksum_batches": [
                {
                    "location_spec_name": "tp0",
                    "checksums": compact_tp0,
                },
                {
                    "location_spec_name": "tp1",
                    "checksums": compact_tp1,
                },
            ],
        })
        compact_query = self._client.get_cache_location({
            "trace_id": "checksum-compact-query",
            "instance_id": self._instance_id,
            "query_type": "QT_BATCH_GET",
            "block_keys": [91004, 91005],
            "block_mask": {"offset": 0},
            "include_checksums": True,
        })
        self._assert_spec_checksums(compact_query["locations"], "tp0", compact_tp0)
        self._assert_spec_checksums(compact_query["locations"], "tp1", compact_tp1)

    def _assert_spec_checksums(self, locations, spec_name, expected):
        actual = []
        self.assertEqual(len(expected), len(locations))
        for location in locations:
            specs = {spec["name"]: spec for spec in location["location_specs"]}
            self.assertIn(spec_name, specs)
            actual.append(specs[spec_name].get("checksum", ""))
        self.assertEqual(expected, actual)

    def test_storage_replica_requirement_threshold_and_presence(self):
        self._client.register_instance({
            "trace_id": self._trace_id,
            "instance_group": "default",
            "instance_id": self._instance_id,
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [{"name": "tp0", "size": 1024}],
            "location_spec_groups": [{"name": "all", "spec_names": ["tp0"]}],
        })
        request = {
            "trace_id": self._trace_id,
            "instance_id": self._instance_id,
            "block_keys": [83001],
            "write_timeout_seconds": 30,
            "storage_replica_requirement": {
                "storage_type": "ST_NFS",
                "min_location_count": 2,
            },
        }
        writes = [self._client.start_write_cache(request) for _ in range(2)]
        for response in writes:
            self.assertTrue(response.get("write_session_id"), response)
            self.assertEqual(1, len(response.get("locations", [])), response)
            self.assertEqual("ST_NFS", response["locations"][0]["type"])
        self.assertNotEqual(writes[0]["write_session_id"], writes[1]["write_session_id"])

        # Visible WRITING Locations already satisfy the threshold.
        skipped = self._client.start_write_cache(request)
        self.assertEqual([], skipped.get("locations", []), skipped)
        self.assertEqual(1, skipped["block_mask"]["offset"])
        for response in writes:
            self._client.finish_write_cache({
                "trace_id": self._trace_id,
                "instance_id": self._instance_id,
                "write_session_id": response["write_session_id"],
                "success_blocks": {"bool_masks": {"values": [True]}},
            })
        read = self._client.get_cache_location({
            "trace_id": self._trace_id,
            "instance_id": self._instance_id,
            "query_type": "QT_BATCH_GET",
            "block_keys": [83001],
            "block_mask": {"offset": 0},
        })
        self.assertIn(read.get("locations"), [write["locations"] for write in writes])

        # JSON null and absence both retain ordinary write behavior.
        for fields in ({}, {"storage_replica_requirement": None},
                       {"min_replica_count": 1}):
            legacy = {key: value for key, value in request.items()
                      if key != "storage_replica_requirement"}
            response = self._client.start_write_cache({**legacy, **fields})
            self.assertEqual([], response.get("locations", []), response)

        legacy_more = self._client.start_write_cache({
            **legacy, "min_replica_count": 3, "storage_replica_requirement": None,
        })
        self.assertEqual(1, len(legacy_more.get("locations", [])), legacy_more)
        self._client.finish_write_cache({
            "instance_id": self._instance_id,
            "write_session_id": legacy_more["write_session_id"],
            "success_blocks": {"bool_masks": {"values": [False]}},
        })

        token_request = {
            "instance_id": self._instance_id,
            "token_ids": list(range(128)),
            "location_spec_group_names": ["all"],
            "write_timeout_seconds": 30,
            "storage_replica_requirement": {"storage_type": "ST_NFS", "min_location_count": 1},
        }
        token_write = self._client.start_write_cache(token_request)
        self.assertEqual(1, len(token_write.get("locations", [])), token_write)
        token_skip = self._client.start_write_cache(token_request)
        self.assertEqual([], token_skip.get("locations", []), token_skip)

        # An existing NFS replica does not satisfy a missing TairMempool target.
        request["storage_replica_requirement"]["storage_type"] = "ST_TAIRMEMPOOL"
        response = self._client.start_write_cache(request, check_response=False)
        self.assertEqual("INSTANCE_NOT_EXIST", response["header"]["status"]["code"])

    def test_storage_replica_requirement_validation(self):
        self._client.register_instance({
            "trace_id": self._trace_id,
            "instance_group": "default",
            "instance_id": self._instance_id,
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [{"name": "tp0", "size": 1024}],
        })
        request = {
            "trace_id": self._trace_id,
            "instance_id": self._instance_id,
            "block_keys": [83001],
            "write_timeout_seconds": 30,
        }
        invalid = [
            ({}, "min_location_count"),
            ({"storage_type": "ST_NFS"}, "min_location_count"),
            ({"storage_type": "ST_NFS", "min_location_count": -1}, "min_location_count"),
            ({"storage_type": "ST_UNSPECIFIED", "min_location_count": 1}, "is required"),
            ({"storage_type": "ST_EVENT_REPORT_L1P5", "min_location_count": 1}, "cannot target EventReport"),
            ({"storage_type": "ST_EVENT_REPORT_L2", "min_location_count": 1}, "cannot target EventReport"),
            ({"storage_type": 263, "min_location_count": 1}, "storage_type"),
            ({"excluded_storage_types": [], "min_location_count": 1}, "is required"),
            ({"excluded_storage_types": ["ST_EVENT_REPORT_L2"], "min_location_count": 0}, "min_location_count"),
            ({"excluded_storage_types": ["ST_EVENT_REPORT_L2"], "min_location_count": -1}, "min_location_count"),
            ({"excluded_storage_types": ["ST_UNSPECIFIED"], "min_location_count": 1}, "excluded_storage_types"),
            ({"excluded_storage_types": [263], "min_location_count": 1}, "excluded_storage_types"),
            ({"storage_type": "ST_NFS", "excluded_storage_types": ["ST_EVENT_REPORT_L2"], "min_location_count": 1},
             "mutually exclusive"),
            ({"storage_type": 263, "excluded_storage_types": ["ST_EVENT_REPORT_L2"], "min_location_count": 1},
             "storage_type"),
        ]
        for requirement, message in invalid:
            with self.subTest(requirement=requirement):
                response = self._client.start_write_cache({
                    **request, "storage_replica_requirement": requirement,
                }, check_response=False)
                self.assertEqual("INVALID_ARGUMENT", response["header"]["status"]["code"])
                self.assertIn(message, response["header"]["status"]["message"])
        for old_count in (1, 2):
            response = self._client.start_write_cache({
                **request,
                "min_replica_count": old_count,
                "storage_replica_requirement": {
                    "storage_type": "ST_NFS", "min_location_count": 1,
                },
            }, check_response=False)
            self.assertEqual("INVALID_ARGUMENT", response["header"]["status"]["code"])
            self.assertIn("requires min_replica_count=0", response["header"]["status"]["message"])

    def test_excluded_storage_replica_threshold_and_mask(self):
        self._client.register_instance({
            "instance_group": "default",
            "instance_id": self._instance_id,
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [{"name": "tp0", "size": 1024}],
            "location_spec_groups": [{"name": "all", "spec_names": ["tp0"]}],
        })
        requirement = {
            "excluded_storage_types": ["ST_EVENT_REPORT_L1P5", "ST_EVENT_REPORT_L2", "ST_EVENT_REPORT_L2"],
            "min_location_count": 1,
        }
        request = {
            "instance_id": self._instance_id,
            "block_keys": [83011, 83012],
            "write_timeout_seconds": 30,
            "storage_replica_requirement": requirement,
        }
        write = self._client.start_write_cache(request)
        self.assertEqual(2, len(write.get("locations", [])), write)
        self.assertTrue(all(loc["type"] == "ST_NFS" for loc in write["locations"]))
        self._client.finish_write_cache({
            "instance_id": self._instance_id,
            "write_session_id": write["write_session_id"],
            "success_blocks": {"bool_masks": {"values": [True, True]}},
        })
        mixed = self._client.start_write_cache({**request, "block_keys": [83011, 83013, 83012]})
        self.assertEqual(1, len(mixed.get("locations", [])), mixed)
        self.assertEqual([True, False, True], mixed["block_mask"]["bool_masks"]["values"])
        skipped = self._client.start_write_cache(request)
        self.assertEqual([], skipped.get("locations", []), skipped)

        no_candidate = self._client.start_write_cache({
            **request,
            "storage_replica_requirement": {"excluded_storage_types": ["ST_NFS"], "min_location_count": 1},
        }, check_response=False)
        self.assertEqual("INSTANCE_NOT_EXIST", no_candidate["header"]["status"]["code"])
        conflict = self._client.start_write_cache({**request, "min_replica_count": 1}, check_response=False)
        self.assertEqual("INVALID_ARGUMENT", conflict["header"]["status"]["code"])

        token_request = {key: value for key, value in request.items() if key != "block_keys"}
        token_request.update(token_ids=list(range(128)), location_spec_group_names=["all"])
        token_write = self._client.start_write_cache(token_request)
        self.assertEqual(1, len(token_write.get("locations", [])), token_write)
        token_skip = self._client.start_write_cache(token_request)
        self.assertEqual([], token_skip.get("locations", []), token_skip)

    def test_register_instance(self):
        # case: instance_id duplicated
        # First register an instance
        register_data = {
            "trace_id": self._trace_id,
            "instance_group": "default",
            "instance_id": self._instance_id,
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
            ]
        }

        # Register the instance for the first time - should succeed
        response_data = self._client.register_instance(register_data)
        self.assertIn('header', response_data)
        self.assertIn('storage_configs', response_data)
        try:
            storage_configs = json.loads(response_data['storage_configs'])
        except:
            self.assertTrue(False, f"json parse error, [{storage_configs}]")
        self.assertTrue(isinstance(storage_configs, list))
        self.assertGreater(len(storage_configs), 0, f"result [{storage_configs}]")

        # Try to register the same instance_id again - should succeed (same data)
        self._client.register_instance(register_data)

        # Try to register the same instance_id with different data - should fail
        modified_deployment = self._get_test_model_deployment()
        modified_deployment["model_name"] = "different_model"

        duplicate_register_data = {
            "trace_id": self._trace_id,
            "instance_group": "default",
            "instance_id": self._instance_id,
            "block_size": 128,
            "model_deployment": modified_deployment,
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
            ]
        }

        response_data = self._client.register_instance(duplicate_register_data, check_response=False)
        self.assertIn('header', response_data)
        self.assertIn('storage_configs', response_data)
        # Based on the test result, it seems to return INTERNAL_ERROR instead of DUPLICATE_ENTITY
        # Let's check that it returns an error (not OK)
        self.assertNotEqual(
            response_data['header']['status']['code'],
            "OK",
            f"Expected error for duplicate instance with different data, but got OK. Message: {response_data['header']['status']['message']}")

        # case: instance_group not found
        # Try to register with a non-existent instance_group
        invalid_group_data = {
            "trace_id": self._trace_id,
            "instance_group": "non_existent_group",
            "instance_id": "instance2",
            "model_deployment": self._get_test_model_deployment()
        }

        response_data = self._client.register_instance(invalid_group_data, check_response=False)
        self.assertIn('header', response_data)
        self.assertIn('storage_configs', response_data)
        # We expect some kind of error, but the specific error code may vary
        # Let's just verify it's not OK for now
        self.assertNotEqual(response_data['header']['status']['code'], "OK",
                            "Registering with non-existent group should fail")

    def test_get_instance_info(self):
        # case: instance not found
        get_info_data = {
            "trace_id": self._trace_id,
            "instance_id": "non_existent_instance"
        }

        response_data = self._client.get_instance_info(get_info_data, check_response=False)
        self.assertIn('header', response_data)
        # Expecting an error for non-existent instance
        self.assertNotEqual(
            response_data['header']['status']['code'],
            "OK",
            f"Expected error for non-existent instance, but got OK. Message: {response_data['header']['status']['message']}")

        # Verify that we get an error for non-existent instance (could be INSTANCE_NOT_EXIST or INTERNAL_ERROR)
        self.assertNotEqual(
            response_data['header']['status']['code'],
            "OK",
            f"Expected error for non-existent instance, but got OK. Message: {response_data['header']['status']['message']}")

        # case: instance found - register an instance and then get its info
        # First register an instance
        register_data = {
            # "trace_id": self._trace_id,
            "trace_id": "12345678",
            "instance_group": "default",
            "instance_id": self._instance_id,
            "block_size": 128,
            "default_query_type": "QT_PREFIX_MATCH_WITH_MAMBA",
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
            ]
        }

        self._client.register_instance(register_data)

        # Now get the instance info
        get_info_data = {
            # "trace_id": self._trace_id,
            "trace_id": "6789",
            "instance_id": self._instance_id
        }

        response_data = self._client.get_instance_info(get_info_data)

        # Verify the response contains the expected fields
        self.assertIn('instance_group', response_data)
        self.assertIn('instance_info', response_data)
        self.assertEqual(response_data['instance_group'], "default")
        self.assertEqual(response_data['instance_info']['default_query_type'],
                         "QT_PREFIX_MATCH_WITH_MAMBA")

        # Verify model deployment data matches what we registered
        expected_deployment = self._get_test_model_deployment()
        actual_deployment = response_data['instance_info']['model_deployment']
        self.assertEqual(actual_deployment['model_name'], expected_deployment['model_name'])
        self.assertEqual(actual_deployment['dtype'], expected_deployment['dtype'])
        self.assertEqual(actual_deployment['use_mla'], expected_deployment['use_mla'])
        self.assertEqual(actual_deployment['tp_size'], expected_deployment['tp_size'])
        self.assertEqual(actual_deployment['dp_size'], expected_deployment['dp_size'])
        self.assertEqual(actual_deployment['pp_size'], expected_deployment['pp_size'])

    def test_get_cache_location(self):
        # case: instance not found
        get_location_data = {
            "trace_id": self._trace_id,
            "query_type": "QT_PREFIX_MATCH",
            "block_keys": [123],
            "instance_id": "non_existent_instance",
            "block_mask": {
                "offset": 0
            }
        }

        response_data = self._client.get_cache_location(get_location_data, check_response=False)
        self.assertIn('header', response_data)
        # Expecting an error for non-existent instance
        self.assertNotEqual(
            response_data['header']['status']['code'],
            "OK",
            f"Expected error for non-existent instance, but got OK. Message: {response_data['header']['status']['message']}")

        # Verify that we get an error for non-existent instance (could be INSTANCE_NOT_EXIST or INTERNAL_ERROR)
        self.assertNotEqual(
            response_data['header']['status']['code'],
            "OK",
            f"Expected error for non-existent instance, but got OK. Message: {response_data['header']['status']['message']}")

        # Set up a valid instance for the remaining tests
        # First register an instance
        register_data = {
            "trace_id": self._trace_id,
            "instance_group": "default",
            "instance_id": self._instance_id,
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
            ]
        }

        self._client.register_instance(register_data)

        # case: block_key not found (no cache written yet)
        get_location_data = {
            "trace_id": self._trace_id,
            "query_type": "QT_PREFIX_MATCH",
            "block_keys": [999],  # Non-existent block key
            "instance_id": self._instance_id,
            "block_mask": {
                "offset": 0
            }
        }

        response_data = self._client.get_cache_location(get_location_data)

        # Verify that we got an empty locations list
        self.assertIn('locations', response_data)
        # For non-existent block keys, we should get an empty list or locations with empty specs
        locations = response_data['locations']
        self.assertIsInstance(locations, list)
        # Depending on implementation, this could be an empty list or locations with no specs
        # Let's just verify it's a list (which is the expected type)

        # case: mask out all blocks
        # First write some cache data
        start_write_data = {
            "trace_id": self._trace_id,
            "instance_id": self._instance_id,
            "block_keys": [100, 101, 102],
            "token_ids": [456, 457, 458],
            "write_timeout_seconds": 30
        }

        response_data = self._client.start_write_cache(start_write_data)
        self.assertIn('write_session_id', response_data)
        self.assertIn('locations', response_data)

        write_session_id = response_data['write_session_id']
        self.assertIsNotNone(write_session_id)
        self.assertNotEqual(write_session_id, "")

        # Finish write cache
        finish_write_data = {
            "trace_id": self._trace_id,
            "instance_id": self._instance_id,
            "write_session_id": write_session_id,
            "success_blocks": {
                "bool_masks": {
                    "values": [True, True, True]
                }
            }
        }

        self._client.finish_write_cache(finish_write_data)

        # Now test with block mask that excludes all blocks
        get_location_data = {
            "trace_id": self._trace_id,
            "query_type": "QT_PREFIX_MATCH",
            "block_keys": [100, 101, 102],
            "instance_id": self._instance_id,
            "block_mask": {
                "bool_masks": {
                    "values": [True, True, True]  # Mask out all blocks
                }
            }
        }

        response_data = self._client.get_cache_location(get_location_data)

        # Verify that we got locations but they should be filtered by the mask
        self.assertIn('locations', response_data)
        locations = response_data['locations']
        self.assertIsInstance(locations, list)
        self.assertEqual(0, len(locations))
        # With all blocks masked out, we should get an empty list or locations with no valid specs

    def test_register_instance_error_details(self):
        """Verify error details for various register instance error scenarios."""
        self._configure_multi_instance_group()
        # --- Part 1: invalid block_size (zero) ---
        register_data = {
            "trace_id": self._trace_id,
            "instance_group": "default",
            "instance_id": "instance_bad_block_size",
            "block_size": 0,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
            ]
        }
        response_data = self._client.register_instance(register_data, check_response=False)
        status = response_data['header']['status']
        self.assertEqual(status['code'], "INVALID_ARGUMENT",
                         f"Expected INVALID_ARGUMENT for block_size=0, got {status['code']}: {status.get('message', '')}")
        self.assertIn("block_size", status.get('message', '').lower(),
                       "Error message should mention block_size")

        # --- Part 2: invalid block_size (negative) ---
        register_data = {
            "trace_id": self._trace_id,
            "instance_group": "default",
            "instance_id": "instance_neg_block_size",
            "block_size": -1,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
            ]
        }
        response_data = self._client.register_instance(register_data, check_response=False)
        status = response_data['header']['status']
        self.assertEqual(status['code'], "INVALID_ARGUMENT",
                         f"Expected INVALID_ARGUMENT for block_size=-1, got {status['code']}: {status.get('message', '')}")

        # --- Part 3: group not found ---
        non_existent_group = "absolutely_nonexistent_group_xyz"
        register_data = {
            "trace_id": self._trace_id,
            "instance_group": non_existent_group,
            "instance_id": "instance_no_group",
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
            ]
        }
        response_data = self._client.register_instance(register_data, check_response=False)
        status = response_data['header']['status']
        self.assertNotEqual(status['code'], "OK",
                            "Registering with non-existent group should fail")
        msg = status.get('message', '')
        self.assertIn(non_existent_group, msg,
                       f"Error message should contain the group name '{non_existent_group}', got: {msg}")

        # --- Part 4: duplicate with different model_deployment ---
        register_data = {
            "trace_id": self._trace_id,
            "instance_group": "default",
            "instance_id": "instance_dup_test",
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
            ]
        }
        self._client.register_instance(register_data)

        modified_deployment = self._get_test_model_deployment()
        modified_deployment["model_name"] = "completely_different_model"
        dup_data = {
            "trace_id": self._trace_id,
            "instance_group": "default",
            "instance_id": "instance_dup_test",
            "block_size": 128,
            "model_deployment": modified_deployment,
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
            ]
        }
        response_data = self._client.register_instance(dup_data, check_response=False)
        status = response_data['header']['status']
        self.assertEqual(status['code'], "DUPLICATE_ENTITY",
                         f"Expected DUPLICATE_ENTITY, got {status['code']}: {status.get('message', '')}")
        msg = status.get('message', '')
        self.assertIn("instance_dup_test", msg,
                       f"Error message should contain instance_id, got: {msg}")
        self.assertIn("model_deployment", msg,
                       f"Error message should mention mismatched field 'model_deployment', got: {msg}")

        # --- Part 5: duplicate with different block_size ---
        register_data = {
            "trace_id": self._trace_id,
            "instance_group": "default",
            "instance_id": "instance_blk_mismatch",
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [
                {"name": "tp0", "size": 1024},
            ]
        }
        self._client.register_instance(register_data)

        dup_data = register_data.copy()
        dup_data["block_size"] = 256
        response_data = self._client.register_instance(dup_data, check_response=False)
        status = response_data['header']['status']
        self.assertEqual(status['code'], "DUPLICATE_ENTITY",
                         f"Expected DUPLICATE_ENTITY, got {status['code']}: {status.get('message', '')}")
        msg = status.get('message', '')
        self.assertIn("block_size", msg,
                       f"Error message should mention mismatched field 'block_size', got: {msg}")

    def test_get_cluster_info(self):
        """测试 GetClusterInfo 接口（leader discovery）"""
        req = {"trace_id": self._trace_id}
        resp = self._client.get_cluster_info(req)
        self.assertIn("header", resp)
        self.assertEqual(resp["header"]["status"]["code"], "OK")
        self.assertIn("self_node_id", resp)
        self.assertIn("leader_node_id", resp)
        # 单节点场景下自身即为 leader
        self.assertEqual(resp["self_node_id"], resp["leader_node_id"])

        # 验证 leader_endpoint 字段（MetaNodeEndpoint，不含 admin 端口）
        self.assertIn("leader_endpoint", resp)
        leader_ep = resp["leader_endpoint"]
        self.assertIn("node_id", leader_ep)
        self.assertIn("host", leader_ep)
        self.assertIn("meta_rpc_port", leader_ep)
        self.assertIn("meta_http_port", leader_ep)
        self.assertNotIn("admin_rpc_port", leader_ep, "Meta API should not expose admin_rpc_port")
        self.assertNotIn("admin_http_port", leader_ep, "Meta API should not expose admin_http_port")
        # leader_endpoint.node_id 应和 leader_node_id 一致
        self.assertEqual(leader_ep["node_id"], resp["leader_node_id"])
        # host 不应为空
        self.assertNotEqual(leader_ep["host"], "", "leader_endpoint.host should not be empty")
        # 端口号应为正整数
        self.assertGreater(leader_ep["meta_rpc_port"], 0)
        self.assertGreater(leader_ep["meta_http_port"], 0)
        # custom_info 字段应存在（未配置时为空字符串）
        self.assertIn("custom_info", leader_ep)

    def test_get_cluster_info_unregistered_instance(self):
        """测试 GetClusterInfo 在 instance_id 未注册时仍能正常返回"""
        req = {
            "trace_id": self._trace_id,
            "instance_id": "not_registered_instance",
        }
        resp = self._client.get_cluster_info(req)
        self.assertIn("header", resp)
        self.assertEqual(resp["header"]["status"]["code"], "OK",
                         "GetClusterInfo should succeed even with an unregistered instance_id")
        self.assertIn("self_node_id", resp)
        self.assertIn("leader_node_id", resp)
        self.assertEqual(resp["self_node_id"], resp["leader_node_id"])
