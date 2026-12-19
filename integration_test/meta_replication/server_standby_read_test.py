"""Read-only hot standby admission through the public HTTP and gRPC endpoints."""

import os
import sys
import unittest

import grpc

from integration_test.meta_replication import server_failover_test as failover
from integration_test.meta_replication.server_replication_test import ServerReplicationTestBase
from src.master.protocol.protobuf import meta_service_pb2 as meta
from src.master.protocol.protobuf.meta_service_pb2_grpc import MetaServiceStub


class ServerStandbyReadTest(ServerReplicationTestBase):
    _boot_pair = failover.ServerFailoverTest._boot_pair
    _memory_caught_up = failover.ServerFailoverTest._memory_caught_up

    def test_hot_standby_read_contract(self):
        self._boot_pair()
        self._wait_readable_standby(0)
        health = self._post(1, "checkHealth")
        self.assertTrue(health["is_leader"] and health["read_ready"], health)
        write = {"instance_id": self.INSTANCE, "block_keys": [self.KEY], "write_timeout_seconds": 30,
                 "cache_key_metas": ["YWJj"]}
        started = self._post(1, "startWriteCache", write, meta=True)
        self.assertEqual("OK", self._status(started), started)
        self._wait(lambda: self._replication_values().get("replica_memory_records", 0) > 0)
        query = {"instance_id": self.INSTANCE, "block_keys": [self.KEY, self.KEY + 1, self.KEY]}
        prefix = dict(query, query_type="QT_PREFIX_MATCH")
        pending = self._post(0, "getCacheLocation", prefix, meta=True)
        self.assertEqual("OK", self._status(pending), pending)
        self.assertFalse(pending.get("locations"), pending)

        finish = {"instance_id": self.INSTANCE, "write_session_id": started["write_session_id"],
                  "success_blocks": {"bool_masks": {"values": [True]}},
                  "checksum_batches": [{"location_spec_name": "tp0", "checksums": ["checksum-1"]}]}
        rejected = self._post(0, "finishWriteCache", finish, meta=True)
        self.assertEqual("SERVER_NOT_LEADER", self._status(rejected), rejected)
        finished = self._post(1, "finishWriteCache", finish, meta=True)
        self.assertEqual("OK", self._status(finished), finished)
        self._wait(self._memory_caught_up)

        batch = dict(query, query_type="QT_BATCH_GET", include_checksums=True)
        selectors = [{"backend_type": "ST_NFS", "strategy": "LSS_WEIGHTED_RANDOM"}]
        for method, body in (
            ("getCacheLocation", prefix),
            ("getCacheLocation", batch),
            ("getCacheLocationLen", prefix),
            ("getCacheLocationsByBackend", dict(batch, backend_selectors=selectors)),
            ("getCacheLocationsByBackend", dict(batch, backend_selectors=selectors, block_mask={"offset": 1})),
            ("getCacheMeta", dict(query, include_checksums=True)),
        ):
            with self.subTest(method=method, body=body):
                primary = self._post(1, method, body, meta=True)
                standby = self._post(0, method, body, meta=True)
                for response in (primary, standby):
                    self.assertEqual("OK", self._status(response), response)
                    del response["header"]
                self.assertEqual(primary, standby)

        reporter = [{"backend_type": "ST_EVENT_REPORT_L2", "strategy": "LSS_V6D_PREFIX"}]
        unsupported = self._post(0, "getCacheLocationsByBackend", dict(batch, backend_selectors=reporter), meta=True)
        self.assertEqual("UNSUPPORTED", self._status(unsupported), unsupported)
        self.assertFalse(unsupported.get("key_locations"), unsupported)

        for method, body in (
            ("removeCache", {"block_keys": [self.KEY]}),
            ("trimCache", {"strategy": "TS_REMOVE_ALL_CACHE"}),
            ("registerInstance", {"instance_group": self.GROUP}),
            ("reportEvent", {"host_ip_port": "127.0.0.1:9000", "storage_type": "ST_EVENT_REPORT_L2"}),
        ):
            result = self._post(0, method, dict(body, instance_id=self.INSTANCE), meta=True)
            self.assertEqual("SERVER_NOT_LEADER", self._status(result), result)
        admin = self._post(0, "getCacheMeta", query)
        self.assertEqual("SERVER_NOT_LEADER", self._status(admin), admin)
        other = self._post(0, "getCacheLocation", dict(prefix, instance_id="other"), meta=True)
        self.assertEqual("INSTANCE_NOT_EXIST", self._status(other), other)
        self.assertFalse(other.get("locations"), other)

        with grpc.insecure_channel(f"127.0.0.1:{self.ports[0][0]}") as channel:
            stub = MetaServiceStub(channel)
            keys = dict(instance_id=self.INSTANCE, block_keys=query["block_keys"], trace_id="standby-read")
            request = meta.GetCacheLocationRequest(**keys, query_type=meta.QT_PREFIX_MATCH, include_checksums=True)
            found = stub.GetCacheLocation(request, timeout=3)
            self.assertEqual(meta.OK, found.header.status.code, found)
            self.assertEqual(1, len(found.locations))
            first = found.locations[0]
            self.assertEqual(started["locations"][0]["location_specs"][0]["uri"], first.location_specs[0].uri)
            self.assertEqual("checksum-1", first.location_specs[0].checksum)
            self.assertEqual(b"abc", first.cache_key_meta)
            length = stub.GetCacheLocationLen(
                meta.GetCacheLocationLenRequest(**keys, query_type=meta.QT_PREFIX_MATCH), timeout=3)
            self.assertEqual(meta.OK, length.header.status.code, length)
            self.assertEqual(1, length.cache_location_len)
            locations = stub.GetCacheLocationsByBackend(meta.GetCacheLocationsByBackendRequest(
                **keys, query_type=meta.QT_BATCH_GET, include_checksums=True, backend_selectors=selectors), timeout=3)
            self.assertEqual(meta.OK, locations.header.status.code, locations)
            self.assertEqual(3, len(locations.key_locations))
            self.assertEqual(first, locations.key_locations[2].locations[0])
            details = stub.GetCacheMeta(meta.GetCacheMetaRequest(**keys, include_checksums=True), timeout=3)
            self.assertEqual(meta.OK, details.header.status.code, details)
            self.assertEqual(first, details.locations[0])
            denied = stub.StartWriteCache(meta.StartWriteCacheRequest(**keys, write_timeout_seconds=30), timeout=3)
            self.assertEqual(meta.SERVER_NOT_LEADER, denied.header.status.code, denied)
            self.assertFalse(denied.write_session_id)

        removed = self._post(1, "removeCache", {"instance_id": self.INSTANCE, "block_keys": [self.KEY]}, meta=True)
        self.assertEqual("OK", self._status(removed), removed)

        def deletion_visible():
            result = self._post(0, "getCacheLocation", prefix, meta=True)
            self.assertEqual("OK", self._status(result), result)
            return not result.get("locations")

        self._wait(deletion_visible)


if __name__ == "__main__":
    ServerReplicationTestBase.master_binary = os.path.abspath(sys.argv.pop(1))
    unittest.main()
