from pathlib import Path
from urllib.parse import urlsplit

import requests
import integration_test.meta_service.meta_interface_cases as cases


class MetaServiceHttpClient(cases.MetaServiceClientBase):
    """HTTP client for MetaService API endpoints"""

    def __init__(self, base_url, admin_url=None):
        self.base_url = base_url
        self.admin_url = admin_url or base_url
        self.session = requests.Session()
        self.headers = {'Accept': 'application/json', 'Content-Type': 'application/json'}

    def _make_request(self, method, endpoint, data=None, base_url=None):
        """Helper method to make HTTP requests to the service"""
        url = (base_url or self.base_url) + endpoint

        if method == 'POST':
            response = self.session.post(url, json=data, headers=self.headers)
        elif method == 'GET':
            response = self.session.get(url, params=data, headers=self.headers)
        else:
            raise ValueError(f"Unsupported HTTP method: {method}")

        return response

    def _make_api_request(self, endpoint, data=None, check_response=True, base_url=None):
        """Helper method to make POST requests to API endpoints and optionally validate response"""
        response = self._make_request('POST', endpoint, data, base_url=base_url)
        if response.status_code != 200:
            raise AssertionError(f"Request to {endpoint} failed with status code {response.status_code}")
        try:
            response_data = response.json()
        except ValueError as e:
            raise AssertionError(f"Response from {endpoint} is not valid JSON: {e}")
        if check_response:
            if 'header' not in response_data:
                raise AssertionError(f"Response from {endpoint} missing 'header' field")
            if response_data['header']['status']['code'] != "OK":
                raise AssertionError(
                    f"Request to {endpoint} failed with error: {response_data['header']['status']['message']}")
        return response_data

    def register_instance(self, data, check_response=True):
        """Register an instance with the service"""
        return self._make_api_request('/api/registerInstance', data, check_response)

    def get_instance_info(self, data, check_response=True):
        """Get information about a registered instance"""
        return self._make_api_request('/api/getInstanceInfo', data, check_response)

    def get_cache_location(self, data, check_response=True):
        """Get cache location for specified block keys"""
        return self._make_api_request('/api/getCacheLocation', data, check_response)

    def get_cache_meta(self, data, check_response=True):
        """Get cache metadata for specified block keys"""
        return self._make_api_request('/api/getCacheMeta', data, check_response)

    def start_write_cache(self, data, check_response=True):
        """Start writing cache data"""
        return self._make_api_request('/api/startWriteCache', data, check_response)

    def finish_write_cache(self, data, check_response=True):
        """Finish writing cache data"""
        return self._make_api_request('/api/finishWriteCache', data, check_response)

    def remove_cache(self, data, check_response=True):
        """Remove cache data for specified block keys"""
        return self._make_api_request('/api/removeCache', data, check_response)

    def trim_cache(self, data, check_response=True):
        """Trim cache data based on specified strategy"""
        return self._make_api_request('/api/trimCache', data, check_response)

    def get_cluster_info(self, data, check_response=True):
        """Get cluster info (leader discovery)"""
        return self._make_api_request('/api/getClusterInfo', data, check_response)

    def report_event(self, data, check_response=True):
        """Report EventReport node/block lifecycle events."""
        return self._make_api_request('/api/reportEvent', data, check_response)

    def get_cache_locations_by_backend(self, data, check_response=True):
        """Query locations with explicit backend selection."""
        return self._make_api_request('/api/getCacheLocationsByBackend', data, check_response)

    def _make_admin_api_request(self, endpoint, data=None, check_response=True):
        return self._make_api_request(
            endpoint,
            data,
            check_response,
            base_url=self.admin_url,
        )

    def add_storage(self, data, check_response=True):
        """Register storage through the admin HTTP endpoint."""
        return self._make_admin_api_request('/api/addStorage', data, check_response)

    def create_instance_group(self, data, check_response=True):
        """Create an instance group through the admin HTTP endpoint."""
        return self._make_admin_api_request('/api/createInstanceGroup', data, check_response)

    def close(self):
        """Close the HTTP session"""
        self.session.close()


class MetaServiceHttpTest(cases.MetaServiceTestBase):
    """HTTP version of the MetaService tests"""

    def _get_manager_client(self):
        worker_env = self.worker_manager.get_worker(0).env
        self._http_port = worker_env.http_port
        self._http_url = "http://localhost:%d" % self._http_port
        self._admin_http_url = "http://localhost:%d" % worker_env.admin_http_port
        return MetaServiceHttpClient(self._http_url, self._admin_http_url)

    @staticmethod
    def _event_report_storage(storage_name):
        return {
            "global_unique_name": storage_name,
            "storage_type": "ST_EVENT_REPORT_L2",
            "event_report": {
                "heartbeat_timeout_ms": 30000,
                "cleanup_grace_ms": 30000,
                "liveness_check_interval_ms": 1000,
            },
            "check_storage_available_when_open": False,
        }

    @staticmethod
    def _event_report_instance_group(group_name, storage_name, storage_uri="local://?capacity=64"):
        # The built-in group already reserves its share of the Master index budget.
        return {
            "name": group_name,
            "storage_candidates": ["nfs_01"],
            "global_quota_group_name": "default_quota_group",
            "max_instance_count": 10,
            "quota": {
                "capacity": 10737418240,
                "quota_config": [{"storage_type": 4, "capacity": 10737418240}],
            },
            "cache_config": {
                "reclaim_strategy": {
                    "storage_unique_name": "nfs_01",
                    "reclaim_policy": 1,
                    "trigger_strategy": {"used_size": 1073741824, "used_percentage": 0.8},
                    "trigger_period_seconds": 60,
                    "reclaim_step_size": 1073741824,
                    "reclaim_step_percentage": 10,
                },
                "data_storage_strategy": 2,
                "meta_indexer_config": {
                    "max_key_count": 10000,
                    "mutex_shard_num": 16,
                    "batch_key_size": 16,
                    "meta_storage_backend_config": {"storage_type": "local", "storage_uri": storage_uri},
                },
            },
            "event_report_storage_candidates": [storage_name],
            "version": 1,
        }

    @staticmethod
    def _report_events(instance_id, host, events, trace_id):
        return {
            "trace_id": trace_id,
            "instance_id": instance_id,
            "host_ip_port": host,
            "storage_type": "ST_EVENT_REPORT_L2",
            "events": events,
        }

    @staticmethod
    def _node_and_block_events(host, spec_name, block_keys):
        events = [{
            "event_type": "EVENT_NODE_REGISTER",
            "node_register": {"mediums": ["mem"]},
        }]
        events.extend({
            "event_type": "EVENT_BLOCK_ADD",
            "block_add": {
                "block_key": str(block_key),
                "medium": "mem",
                "specs": [{
                    "name": spec_name,
                    "uri": f"vineyard://{host}/mem",
                }],
            },
        } for block_key in block_keys)
        return events

    def test_storage_replica_requirement_with_event_report_locations(self):
        self._check_storage_replica_with_event_report_locations({"storage_type": "ST_NFS", "min_location_count": 1})

    def test_excluded_storage_replica_with_event_report_locations(self):
        self._check_storage_replica_with_event_report_locations({
            "excluded_storage_types": ["ST_EVENT_REPORT_L1P5", "ST_EVENT_REPORT_L2"],
            "min_location_count": 1,
        })

    def _check_storage_replica_with_event_report_locations(self, requirement):
        storage_name = "event_report_storage_replica"
        nfs_name = "nfs_storage_replica"
        group_name = "storage_replica_group"
        instance_id = "storage_replica_instance"
        self._client.add_storage({
            "storage": self._event_report_storage(storage_name),
        })
        self._client.add_storage({
            "storage": {
                "global_unique_name": nfs_name,
                "storage_type": "ST_NFS",
                "nfs": {"root_path": f"{self.get_workdir()}/replica_data/", "key_count_per_file": 1},
            },
        })
        group = self._event_report_instance_group(group_name, storage_name)
        group["storage_candidates"] = [nfs_name]
        group["cache_config"]["reclaim_strategy"]["storage_unique_name"] = nfs_name
        self._client.create_instance_group({
            "instance_group": group,
        })
        self._client.register_instance({
            "instance_group": group_name,
            "instance_id": instance_id,
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [{"name": "tp0", "size": 1024}],
        })
        for index in range(100):
            host = f"10.11.0.{index + 1}:9600"
            self._client.report_event(self._report_events(
                instance_id, host, self._node_and_block_events(host, "tp0", [83002]),
                f"storage_replica_report_{index}",
            ))
        request = {
            "instance_id": instance_id,
            "block_keys": [83002],
            "write_timeout_seconds": 30,
        }
        legacy = self._client.start_write_cache({**request, "min_replica_count": 2})
        self.assertEqual([], legacy.get("locations", []), legacy)
        response = self._client.start_write_cache({
            **request,
            "storage_replica_requirement": requirement,
        })
        self.assertEqual(1, len(response.get("locations", [])), response)
        payload = bytes(range(256)) * 4
        for spec in response["locations"][0]["location_specs"]:
            uri = urlsplit(spec["uri"])
            self.assertEqual(nfs_name, uri.hostname)
            path = Path(uri.path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        self._client.finish_write_cache({
            "instance_id": instance_id,
            "write_session_id": response["write_session_id"],
            "success_blocks": {"bool_masks": {"values": [True]}},
        })
        read = self._client.get_cache_locations_by_backend({
            "instance_id": instance_id,
            "query_type": "QT_BATCH_GET",
            "block_keys": [83002],
            "block_mask": {"offset": 0},
            "backend_selectors": [{"backend_type": "ST_NFS", "strategy": "LSS_WEIGHTED_RANDOM"}],
        })
        self.assertEqual(response["locations"], read["key_locations"][0]["locations"])
        for spec in read["key_locations"][0]["locations"][0]["location_specs"]:
            self.assertEqual(payload, Path(urlsplit(spec["uri"]).path).read_bytes())
        skipped = self._client.start_write_cache({
            **request,
            "storage_replica_requirement": requirement,
        })
        self.assertEqual([], skipped.get("locations", []), skipped)

        # StartWriteCache rejects unknown names in the new requirement fields.
        invalid = self._client.start_write_cache({
            **request,
            "storage_replica_requirement": {"storage_type": "ST_NFS_TYPO", "min_location_count": 1},
        }, check_response=False)
        self.assertEqual("INVALID_ARGUMENT", invalid["header"]["status"]["code"])

        invalid_exclusion = self._client.start_write_cache({
            **request,
            "storage_replica_requirement": {"excluded_storage_types": ["ST_NFS_TYPO"], "min_location_count": 1},
        }, check_response=False)
        self.assertEqual("INVALID_ARGUMENT", invalid_exclusion["header"]["status"]["code"])

    def test_start_write_refresh_http_field_names(self):
        self._client.register_instance({
            "instance_group": "default",
            "instance_id": self._instance_id,
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [{"name": "tp0", "size": 1024}],
        })
        decode_meta, prefill_meta = "RA==", "UA=="
        field_names = (
            "refresh_existing_key_meta", "refreshExistingKeyMeta",
            "refresh_skipped_key_meta", "refreshSkippedKeyMeta",
        )
        for key, name in enumerate(field_names, start=83015):
            with self.subTest(name=name):
                block = {"instance_id": self._instance_id, "block_keys": [key]}
                write = {**block, "write_timeout_seconds": 30}
                query = {**block, "query_type": "QT_PREFIX_MATCH", "block_mask": {"offset": 0}}
                seed = self._client.start_write_cache({**write, "cache_key_metas": [decode_meta]})
                self._client.finish_write_cache({
                    "instance_id": self._instance_id,
                    "write_session_id": seed["write_session_id"],
                    "success_blocks": {"bool_masks": {"values": [True]}},
                })
                before = self._client.get_cache_location(query)["locations"][0]
                self.assertEqual(decode_meta, before["cache_key_meta"])
                skipped = self._client.start_write_cache({
                    **write, "cache_key_metas": [prefill_meta], name: prefill_meta,
                })
                self.assertEqual([], skipped["locations"])
                after = self._client.get_cache_location(query)["locations"][0]
                self.assertEqual(prefill_meta, after["cache_key_meta"])
                self.assertEqual(before["location_specs"], after["location_specs"])

    def test_storage_replica_requirement_http_enum_validation(self):
        self._client.register_instance({
            "instance_group": "default",
            "instance_id": self._instance_id,
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [{"name": "tp0", "size": 1024}],
        })
        request = {
            "instance_id": self._instance_id,
            "block_keys": [83020],
            "write_timeout_seconds": 30,
        }
        for field_names in (
            ("storage_replica_requirement", "storage_type", "excluded_storage_types", "min_location_count"),
            ("storageReplicaRequirement", "storageType", "excludedStorageTypes", "minLocationCount"),
        ):
            requirement_name, type_name, excluded_name, count_name = field_names
            for fields, error_field in (
                ({excluded_name: ["ST_EVENT_REPORT_L1_5", "ST_EVENT_REPORT_L2"]}, "excluded_storage_types"),
                ({excluded_name: ["ST_EVENT_REPORT_L2", "263"]}, "excluded_storage_types"),
                ({type_name: "ST_NFS_TYPO", excluded_name: ["ST_EVENT_REPORT_L2"]}, "storage_type"),
                ({type_name: "263", excluded_name: ["ST_EVENT_REPORT_L2"]}, "storage_type"),
            ):
                with self.subTest(field_names=field_names, fields=fields):
                    response = self._client.start_write_cache({
                        **request, requirement_name: {count_name: 1, **fields},
                    }, check_response=False)
                    self.assertEqual("INVALID_ARGUMENT", response["header"]["status"]["code"])
                    self.assertIn(error_field, response["header"]["status"]["message"])
                    self.assertEqual([], response.get("locations", []), response)

        # Rejected requests must not allocate. Legal enum encodings, nulls,
        # duplicate exclusions and field aliases keep their existing meaning.
        valid = [
            {"excluded_storage_types": ["ST_EVENT_REPORT_L1P5", "ST_EVENT_REPORT_L2"]},
            {"storage_type": "ST_UNSPECIFIED", "excluded_storage_types": [7, 8, 8]},
            {"storage_type": 0, "excluded_storage_types": ["7", "8"]},
            {"storage_type": "0", "excluded_storage_types": ["ST_EVENT_REPORT_L2"]},
            {"storage_type": None, "excluded_storage_types": [8], "unknown_field": "ignored"},
            {"storage_type": "ST_NFS", "excluded_storage_types": None},
            {"storage_type": "4", "excluded_storage_types": []},
            {"storage_type": 4.0},
            {"storage_type": 0.0, "excluded_storage_types": [7.0, 8.0]},
        ]
        for index, requirement in enumerate(valid):
            response = self._client.start_write_cache({
                **request, "storage_replica_requirement": {"min_location_count": 1, **requirement},
            })
            self.assertEqual(1 if index == 0 else 0, len(response.get("locations", [])), response)
            if index == 0:
                self._client.finish_write_cache({
                    "instance_id": self._instance_id,
                    "write_session_id": response["write_session_id"],
                    "success_blocks": {"bool_masks": {"values": [True]}},
                })
        response = self._client.start_write_cache({
            **request,
            "storageReplicaRequirement": {
                "storageType": "ST_UNSPECIFIED", "excludedStorageTypes": ["7", "8"], "minLocationCount": 1,
            },
        })
        self.assertEqual([], response.get("locations", []), response)

    def test_storage_replica_requirement_quota_error_codes(self):
        target = {"storage_type": "ST_NFS", "min_location_count": 1}
        exclude = {"excluded_storage_types": ["ST_EVENT_REPORT_L1P5", "ST_EVENT_REPORT_L2"],
                   "min_location_count": 1}
        for name, total_quota, type_quota, requirement, expected in (
            ("plain_total_quota", 0, 1024, None, "REACH_MAX_ENTITY_CAPACITY"),
            ("replica_total_quota", 0, 1024, target, "REACH_MAX_ENTITY_CAPACITY"),
            ("exclude_total_quota", 0, 1024, exclude, "REACH_MAX_ENTITY_CAPACITY"),
            ("replica_type_quota", 1024, 0, target, "INSTANCE_NOT_EXIST"),
        ):
            with self.subTest(name=name):
                group = self._event_report_instance_group(name, "", storage_uri="local://?capacity=64")
                group.pop("event_report_storage_candidates")
                group["quota"]["capacity"] = total_quota
                group["quota"]["quota_config"][0]["capacity"] = type_quota
                self._client.create_instance_group({"instance_group": group})
                self._client.register_instance({
                    "instance_group": name,
                    "instance_id": name,
                    "block_size": 128,
                    "model_deployment": self._get_test_model_deployment(),
                    "location_spec_infos": [{"name": "tp0", "size": 1024}],
                })
                request = {
                    "instance_id": name,
                    "block_keys": [83003],
                    "write_timeout_seconds": 30,
                }
                if requirement is not None:
                    request["storage_replica_requirement"] = requirement
                response = self._client.start_write_cache(request, check_response=False)
                self.assertEqual(expected, response["header"]["status"]["code"])
                self.assertEqual([], response.get("locations", []), response)

    def test_event_report_requested_spec_filters_before_peer_selection(self):
        """Exercise ReportEvent -> HTTP query with the adversarial peer layout.

        The full-only peer has better raw coverage. Both cross-key strategies
        must nevertheless select the linear peer when linear_1 is requested.
        """
        storage_name = "event_report_l2_http_spec_filter"
        group_name = "event_report_http_spec_filter_group"
        instance_id = "event_report_http_spec_filter_instance"
        full_host = "10.10.0.1:9600"
        linear_host = "10.10.0.2:9600"
        block_keys = [82000, 82001]

        self._client.add_storage({
            "trace_id": "event_report_add_storage",
            "storage": self._event_report_storage(storage_name),
        })
        self._client.create_instance_group({
            "trace_id": "event_report_create_group",
            "instance_group": self._event_report_instance_group(group_name, storage_name),
        })
        self._client.register_instance({
            "trace_id": "event_report_register_instance",
            "instance_group": group_name,
            "instance_id": instance_id,
            "block_size": 128,
            "model_deployment": self._get_test_model_deployment(),
            "location_spec_infos": [
                {"name": "full_0", "size": 1024},
                {"name": "linear_1", "size": 1024},
            ],
            "location_spec_groups": [
                {"name": "full_0", "spec_names": ["full_0"]},
                {"name": "linear_1", "spec_names": ["linear_1"]},
            ],
        })
        full_events = self._node_and_block_events(full_host, "full_0", block_keys)
        full_events[1]["block_add"]["specs"][0].update({
            "checksum": "",
        })
        full_events[2]["block_add"]["specs"][0].update({
            "checksum": "base64:AbCd+/==",
        })
        linear_events = self._node_and_block_events(linear_host, "linear_1", block_keys[:1])
        linear_events[1]["block_add"]["specs"][0].update({
            "checksum": "crc64:0000deadbeef",
        })
        self._client.report_event(self._report_events(
            instance_id,
            full_host,
            full_events,
            "event_report_full_peer",
        ))
        self._client.report_event(self._report_events(
            instance_id,
            linear_host,
            linear_events,
            "event_report_linear_peer",
        ))

        for strategy in ("LSS_V6D_PREFIX", "LSS_V6D_COVERAGE"):
            response = self._client.get_cache_locations_by_backend({
                "trace_id": f"event_report_query_{strategy}",
                "instance_id": instance_id,
                "query_type": "QT_BATCH_GET",
                "block_keys": block_keys,
                "block_mask": {"offset": 0},
                "location_spec_names": ["linear_1"] * len(block_keys),
                "include_checksums": True,
                "backend_selectors": [{
                    "backend_type": "ST_EVENT_REPORT_L2",
                    "strategy": strategy,
                }],
            })
            key_locations = response.get("key_locations", [])
            self.assertEqual(2, len(key_locations), response)
            first_locations = key_locations[0].get("locations", [])
            self.assertEqual(1, len(first_locations), response)
            first_specs = first_locations[0].get("location_specs", [])
            self.assertEqual(["linear_1"], [spec.get("name") for spec in first_specs], response)
            self.assertIn(linear_host, first_specs[0].get("uri", ""), response)
            self.assertEqual("crc64:0000deadbeef", first_specs[0].get("checksum"), response)
            self.assertEqual([], key_locations[1].get("locations", []), response)

        empty_checksum = self._client.get_cache_locations_by_backend({
            "trace_id": "event_report_query_empty_checksum",
            "instance_id": instance_id,
            "query_type": "QT_BATCH_GET",
            "block_keys": [block_keys[0]],
            "block_mask": {"offset": 0},
            "location_spec_names": ["full_0"],
            "include_checksums": True,
            "backend_selectors": [{
                "backend_type": "ST_EVENT_REPORT_L2",
                "strategy": "LSS_V6D_PREFIX",
            }],
        })
        empty_spec = empty_checksum["key_locations"][0]["locations"][0]["location_specs"][0]
        self.assertEqual("", empty_spec.get("checksum", ""), empty_checksum)

        unknown_response = self._client.get_cache_locations_by_backend({
            "trace_id": "event_report_query_unknown_spec",
            "instance_id": instance_id,
            "query_type": "QT_BATCH_GET",
            "block_keys": block_keys,
            "block_mask": {"offset": 0},
            "location_spec_names": ["unknown_spec"] * len(block_keys),
            "backend_selectors": [{
                "backend_type": "ST_EVENT_REPORT_L2",
                "strategy": "LSS_V6D_PREFIX",
            }],
        })
        self.assertEqual(
            [[], []],
            [item.get("locations", []) for item in unknown_response.get("key_locations", [])],
            unknown_response,
        )

        # Protobuf enums are open on the wire. 263 would truncate to the
        # internal uint8 value 7 (L1P5) if the service used a direct cast.
        invalid_selector = self._client.get_cache_locations_by_backend({
            "trace_id": "event_report_query_unknown_backend",
            "instance_id": instance_id,
            "query_type": "QT_BATCH_GET",
            "block_keys": block_keys,
            "block_mask": {"offset": 0},
            "backend_selectors": [{
                "backend_type": 263,
                "strategy": "LSS_WEIGHTED_RANDOM",
            }],
        }, check_response=False)
        self.assertEqual(
            "INVALID_ARGUMENT",
            invalid_selector.get("header", {}).get("status", {}).get("code"),
            invalid_selector,
        )


if __name__ == "__main__":
    import unittest
    unittest.main()
