import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

# Bazel keeps sources and genrule outputs together under runfiles/.../package/kvcm_ops.
# Avoid .resolve() so symlinks stay in the runfiles tree where generated event_record_pb2.py resides.
sys.path.insert(0, str(Path(__file__).parents[2]))

from kvcm_ops.trace import event_record_pb2 as pb2
from kvcm_ops.trace.dump_events import dump_events
from kvcm_ops.trace.event_reader import (
    _decode_delimited_stream,
    iter_events,
    list_event_files,
    record_to_dict,
)
from kvcm_ops.trace.trace_key import trace_key


def _encode_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _write_delimited(records) -> bytes:
    buf = bytearray()
    for rec in records:
        raw = rec.SerializeToString()
        buf.extend(_encode_varint(len(raw)))
        buf.extend(raw)
    return bytes(buf)


class EventReaderTest(unittest.TestCase):
    def _sample_records(self):
        r1 = pb2.EventRecord(
            source="inst_1",
            component=pb2.EVENT_COMPONENT_CACHE_MANAGER,
            trigger_time_us=1700000000000001,
        )
        r1.cache_get.trace_id = "trace_1"
        r1.cache_get.query_type = "prefix_match"
        r1.cache_get.keys.extend([101, -202, 303])
        r1.cache_get.block_mask.offset = 1
        r1.cache_get.sw_size = -1
        r1.cache_get.location_spec_names.append("tp0")
        r1.cache_get.input_token_len = 192
        r1.cache_get.block_size = 64

        r2 = pb2.EventRecord(
            source="inst_1",
            component=pb2.EVENT_COMPONENT_CACHE_MANAGER,
            trigger_time_us=1700000000000002,
        )
        r2.start_write_cache.write_session_id = "ws_1"
        r2.start_write_cache.keys.extend([101, -202, 303])
        r2.start_write_cache.block_mask.offset = 1
        r2.start_write_cache.write_timeout_seconds = 1800

        r3 = pb2.EventRecord(
            source="inst_1",
            component=pb2.EVENT_COMPONENT_CACHE_MANAGER,
            trigger_time_us=1700000000000003,
        )
        r3.finish_write_cache.write_session_id = "ws_1"
        r3.finish_write_cache.success_block.offset = 2

        r4 = pb2.EventRecord(
            source="inst_1",
            component=pb2.EVENT_COMPONENT_CACHE_RECLAIMER,
            trigger_time_us=1700000000000004,
        )
        r4.cache_reclaim_submit.block_keys.extend([-202])
        loc_list = r4.cache_reclaim_submit.location_ids.add()
        loc_list.values.append("pace://node1/blk2")
        r4.cache_reclaim_submit.delay_us = 100

        return [r1, r2, r3, r4]

    def test_decode_delimited_and_truncated_tail(self):
        records = self._sample_records()
        raw = _write_delimited(records)

        # Clean stream
        decoded = list(_decode_delimited_stream(io.BytesIO(raw), "mem.pb", pb2))
        self.assertEqual(len(decoded), 4)
        self.assertEqual(decoded[0]["type"], "GetCacheLocation")
        self.assertEqual(decoded[0]["keys"], [101, -202, 303])
        self.assertEqual(decoded[0]["block_mask"], 1)
        self.assertEqual(decoded[1]["type"], "StartWriteCache")
        self.assertEqual(decoded[2]["type"], "FinishWriteCache")
        self.assertEqual(decoded[2]["success_block"], 2)
        self.assertEqual(decoded[3]["type"], "CacheReclaimSubmit")
        self.assertEqual(decoded[3]["location_ids"], [["pace://node1/blk2"]])

        # Truncated tail (chop half of last record)
        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            truncated = raw[:-10]
            partial = list(_decode_delimited_stream(io.BytesIO(truncated), "trunc.pb", pb2))
        self.assertEqual(len(partial), 3)
        self.assertEqual([e["type"] for e in partial], ["GetCacheLocation", "StartWriteCache", "FinishWriteCache"])
        self.assertIn("Warning: truncated event record", stderr_buf.getvalue())

        # Truncated mid-varint length header
        stderr_buf2 = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf2):
            mid_varint = raw + b"\x80"
            recovered = list(_decode_delimited_stream(io.BytesIO(mid_varint), "mid_varint.pb", pb2))
        self.assertEqual(len(recovered), 4)
        self.assertIn("Warning: truncated event length header", stderr_buf2.getvalue())

    def test_bitset_block_mask_roundtrip(self):
        rec = pb2.EventRecord(
            source="inst_bits",
            component=pb2.EVENT_COMPONENT_CACHE_MANAGER,
            trigger_time_us=10,
        )
        rec.start_write_cache.write_session_id = "ws_bits"
        rec.start_write_cache.block_mask.bitset.bit_count = 9
        # bits: 1,0,1,1,0,0,0,0 (0b00001101=0x0d) and bit 8 = 1 (0x01)
        rec.start_write_cache.block_mask.bitset.packed_bits = bytes([0x0D, 0x01])
        d = record_to_dict(rec)
        self.assertEqual(
            d["block_mask"],
            [True, False, True, True, False, False, False, False, True],
        )

    def test_zstd_dump_and_trace_key(self):
        try:
            import zstandard as zstd
        except ImportError:
            self.skipTest("zstandard not installed in Bazel python env")

        records = self._sample_records()
        raw = _write_delimited(records)
        with tempfile.TemporaryDirectory() as tmpdir:
            zst_path = Path(tmpdir) / "event_publisher.pb.zst"
            zst_path.write_bytes(zstd.ZstdCompressor(level=1).compress(raw))

            files = list_event_files(tmpdir)
            self.assertEqual(files, [str(zst_path)])
            decoded = list(iter_events(str(zst_path)))
            self.assertEqual(len(decoded), 4)

            buf = io.StringIO()
            cnt = dump_events(tmpdir, event_type="StartWriteCache", out=buf)
            self.assertEqual(cnt, 1)
            self.assertEqual(json.loads(buf.getvalue().strip())["write_session_id"], "ws_1")

            history = trace_key(tmpdir, "inst_1", -202, 100, False)
            self.assertEqual(len(history), 3)
            self.assertIn("[StartWriteCache][ws_1]", history[0])
            self.assertIn("[FinishWriteCache][ws_1][success]", history[1])
            self.assertIn("[CacheReclaimSubmit][delay:100us]", history[2])

    def test_missing_zstd_decoder_raises_clear_error(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmpdir:
            zst_path = Path(tmpdir) / "event_publisher.pb.zst"
            # Write Zstd magic header so iter_events routes into _iter_pb_zst_events.
            zst_path.write_bytes(b"\x28\xb5\x2f\xfd\x00\x00")
            with mock.patch.dict(sys.modules, {"zstandard": None}):
                with mock.patch("subprocess.Popen", side_effect=FileNotFoundError("zstd")):
                    with self.assertRaises(RuntimeError) as ctx:
                        list(iter_events(str(zst_path)))
            self.assertIn("zstandard", str(ctx.exception))
            self.assertIn("zstd", str(ctx.exception))

    def test_zstd_cli_fallback_warns_on_nonzero_exit_and_terminates_on_early_stop(self):
        from unittest import mock

        records = self._sample_records()
        raw = _write_delimited(records)

        class _FakeProc:
            def __init__(self, data: bytes, rc: int):
                self.stdout = io.BytesIO(data)
                self._rc = rc
                self.terminated = False

            def poll(self):
                return None if not self.terminated else -15

            def terminate(self):
                self.terminated = True

            def wait(self):
                return -15 if self.terminated else self._rc

        with tempfile.TemporaryDirectory() as tmpdir:
            zst_path = Path(tmpdir) / "event_publisher.pb.zst"
            zst_path.write_bytes(b"\x28\xb5\x2f\xfd\x00\x00")

            # 1) Non-zero exit on corrupted/truncated zstd stream emits a warning to stderr.
            proc_err = _FakeProc(raw, rc=39)
            stderr_buf = io.StringIO()
            with mock.patch.dict(sys.modules, {"zstandard": None}):
                with mock.patch("subprocess.Popen", return_value=proc_err):
                    with contextlib.redirect_stderr(stderr_buf):
                        decoded = list(iter_events(str(zst_path)))
            self.assertEqual(len(decoded), 4)
            self.assertFalse(proc_err.terminated)
            self.assertIn("exited with code 39", stderr_buf.getvalue())

            # 2) Early caller stop (e.g. --limit 1) terminates subprocess without warning.
            proc_early = _FakeProc(raw, rc=0)
            stderr_buf2 = io.StringIO()
            with mock.patch.dict(sys.modules, {"zstandard": None}):
                with mock.patch("subprocess.Popen", return_value=proc_early):
                    with contextlib.redirect_stderr(stderr_buf2):
                        gen = iter_events(str(zst_path))
                        first = next(gen)
                        gen.close()
            self.assertEqual(first["type"], "GetCacheLocation")
            self.assertTrue(proc_early.terminated)
            self.assertEqual(stderr_buf2.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
