"""Unified reader for KVCM event publisher logs (.pb.zst binary & legacy .log JSONL)."""

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"

_COMPONENT_NAMES = {
    1: "cache_manager",
    2: "cache_reclaimer",
    3: "migration",
    4: "optimizer",
}


def _load_event_record_pb2():
    try:
        from . import event_record_pb2
        return event_record_pb2
    except ImportError:
        pass
    try:
        from kv_cache_manager.protocol.protobuf import event_record_pb2
        return event_record_pb2
    except ImportError:
        pass
    # Fallback for standalone repo scripts (e.g. trace_converter.py) after a local bazel build.
    resolved_parents = Path(__file__).resolve().parents
    if len(resolved_parents) > 3:
        repo_root = resolved_parents[3]
        for candidate in (
            repo_root / "bazel-bin" / "package" / "kvcm_ops" / "trace" / "event_record_pb2.py",
            repo_root / "bazel-bin" / "kv_cache_manager" / "protocol" / "protobuf" / "event_record_pb2.py",
        ):
            if candidate.is_file():
                spec = importlib.util.spec_from_file_location("event_record_pb2", str(candidate))
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return module
    raise RuntimeError(
        "Unable to import event_record_pb2. Ensure protobuf is installed and either install "
        "kvcm_ops_wheel or run 'bazel build //package/kvcm_ops:event_record_pb2_gen'."
    )


# COMPAT(legacy-json-event-log): Auto-detection is only needed while legacy JSONL .log files coexist.
def is_zstd_file(file_path: str) -> bool:
    with open(file_path, "rb") as f:
        return f.read(4) == ZSTD_MAGIC


def _decode_block_mask(bm) -> Any:
    which = bm.WhichOneof("mask")
    if which == "offset":
        return int(bm.offset)
    if which == "bitset":
        bit_count = bm.bitset.bit_count
        packed = bm.bitset.packed_bits
        result = []
        for i in range(bit_count):
            byte_idx = i >> 3
            val = bool((packed[byte_idx] >> (i & 7)) & 1) if byte_idx < len(packed) else False
            result.append(val)
        return result
    return []


def record_to_dict(rec) -> Dict[str, Any]:
    """Convert an EventRecord protobuf message to the legacy JSON-equivalent dict."""
    comp = _COMPONENT_NAMES.get(rec.component, rec.custom_component)
    out: Dict[str, Any] = {
        "id": rec.event_id,
        "source": rec.source,
        "component": comp,
        "type": rec.custom_type,
        "trigger_time_us": int(rec.trigger_time_us),
    }

    which = rec.WhichOneof("payload")
    if which == "cache_get":
        p = rec.cache_get
        out["type"] = "GetCacheLocation"
        out["trace_id"] = p.trace_id
        out["query_type"] = p.query_type
        out["keys"] = list(p.keys)
        out["tokens"] = list(p.tokens)
        out["block_mask"] = _decode_block_mask(p.block_mask)
        out["sw_size"] = int(p.sw_size)
        out["location_spec_names"] = list(p.location_spec_names)
        out["input_token_len"] = int(p.input_token_len)
        out["block_size"] = int(p.block_size)
    elif which == "start_write_cache":
        p = rec.start_write_cache
        out["type"] = "StartWriteCache"
        out["write_session_id"] = p.write_session_id
        out["keys"] = list(p.keys)
        out["tokens"] = list(p.tokens)
        out["block_mask"] = _decode_block_mask(p.block_mask)
        out["location_spec_group_names"] = list(p.location_spec_group_names)
        out["write_timeout_seconds"] = int(p.write_timeout_seconds)
    elif which == "finish_write_cache":
        p = rec.finish_write_cache
        out["type"] = "FinishWriteCache"
        out["write_session_id"] = p.write_session_id
        out["success_block"] = _decode_block_mask(p.success_block)
    elif which == "cache_reclaim_submit":
        p = rec.cache_reclaim_submit
        out["type"] = "CacheReclaimSubmit"
        out["block_keys"] = list(p.block_keys)
        out["location_ids"] = [list(item.values) for item in p.location_ids]
        out["delay_us"] = int(p.delay_us)
    elif which == "migration_submitted":
        p = rec.migration_submitted
        out["type"] = "MigrationSubmitted"
        out["block_key"] = int(p.block_key)
        out["src_storage"] = p.src_storage
        out["dst_storage"] = p.dst_storage
        out["method"] = "copy"
        out["trace_id"] = p.trace_id
    elif which == "migration_completed":
        p = rec.migration_completed
        out["type"] = "MigrationCompleted"
        out["block_key"] = int(p.block_key)
        out["src_storage"] = p.src_storage
        out["dst_storage"] = p.dst_storage
        out["method"] = "copy"
        out["duration_ms"] = int(p.duration_ms)
        out["bytes"] = int(p.bytes)
        out["success"] = bool(p.success)
        out["fail_reason"] = p.fail_reason
    elif which == "migration_mark_add":
        p = rec.migration_mark_add
        out["type"] = "MigrationMarkAdd"
        out["block_key"] = int(p.block_key)
        out["dst_storage"] = p.dst_storage
        out["method"] = "mark"
    elif which == "migration_mark_consumed":
        p = rec.migration_mark_consumed
        out["type"] = "MigrationMarkConsumed"
        out["block_key"] = int(p.block_key)
        out["dst_storage"] = p.dst_storage
        out["method"] = "mark"
    elif which == "migration_mark_expired":
        p = rec.migration_mark_expired
        out["type"] = "MigrationMarkExpired"
        out["block_key"] = int(p.block_key)
        out["dst_storage"] = p.dst_storage
        out["method"] = "mark"
    elif which == "optimizer_query_hit":
        p = rec.optimizer_query_hit
        out["type"] = "OptimizerQueryHitEvent"
        out["trace_id"] = p.trace_id
        out["request_timestamp_ns"] = int(p.request_timestamp_ns)
        out["input_token_len"] = int(p.input_token_len)
        out["total_blocks"] = int(p.total_blocks)
        out["capacity_results"] = [
            {
                "capacity_gb": r.capacity_gb,
                "cache_hit_count": int(r.cache_hit_count),
                "hit_rate": r.hit_rate,
                "current_unique_keys": int(r.current_unique_keys),
            }
            for r in p.capacity_results
        ]
        out["theoretical_result"] = {
            "max_hit_count": int(p.theoretical_result.max_hit_count),
            "hit_rate": p.theoretical_result.hit_rate,
            "current_unique_keys": int(p.theoretical_result.current_unique_keys),
        }
    return out


class _BufferedByteStream:
    """Chunked reader over a binary stream that tolerates Zstd crash truncation."""

    def __init__(self, reader, file_path: str, chunk_size: int = 128 * 1024):
        self._reader = reader
        self._file_path = file_path
        self._chunk_size = chunk_size
        self._buf = bytearray()
        self._pos = 0
        self._eof = False
        self.truncated = False

    def _fill(self) -> bool:
        if self._eof:
            return False
        if self._pos > 0:
            del self._buf[: self._pos]
            self._pos = 0
        try:
            chunk = self._reader.read(self._chunk_size)
        except Exception as exc:
            self.truncated = True
            self._eof = True
            print(
                f"Warning: truncated zstd stream in {self._file_path}: {exc}",
                file=sys.stderr,
            )
            return False
        if not chunk:
            self._eof = True
            return False
        self._buf.extend(chunk)
        return True

    def read_varint32(self) -> Optional[int]:
        shift = 0
        result = 0
        started = False
        while True:
            if self._pos >= len(self._buf):
                if not self._fill():
                    if started:
                        self.truncated = True
                        print(
                            f"Warning: truncated event length header at tail of {self._file_path}",
                            file=sys.stderr,
                        )
                    return None
            b = self._buf[self._pos]
            self._pos += 1
            started = True
            result |= (b & 0x7F) << shift
            if not (b & 0x80):
                return result
            shift += 7
            if shift >= 35:
                raise ValueError(f"Malformed varint in {self._file_path}")

    def read_exact(self, n: int) -> Optional[bytes]:
        while len(self._buf) - self._pos < n:
            if not self._fill():
                self.truncated = True
                return None
        start = self._pos
        self._pos += n
        return bytes(self._buf[start : self._pos])


def _iter_pb_zst_events(file_path: str) -> Iterator[Dict[str, Any]]:
    pb2 = _load_event_record_pb2()

    try:
        import zstandard as zstd
    except ImportError:
        zstd = None

    if zstd is not None:
        with open(file_path, "rb") as raw_fp:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(raw_fp, read_across_frames=True, closefd=False) as reader:
                yield from _decode_delimited_stream(reader, file_path, pb2)
        return

    try:
        proc = subprocess.Popen(
            ["zstd", "-dc", "--", file_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Cannot decompress {file_path}: neither Python 'zstandard' nor the 'zstd' CLI is available. "
            "Install via 'pip install zstandard' or install the 'zstd' command-line tool."
        ) from exc
    assert proc.stdout is not None
    exhausted = False
    stream_state: List[bool] = [False]
    try:
        yield from _decode_delimited_stream(proc.stdout, file_path, pb2, truncated_out=stream_state)
        exhausted = True
    finally:
        proc.stdout.close()
        if not exhausted and proc.poll() is None:
            proc.terminate()
        rc = proc.wait()
        if exhausted and rc != 0 and not stream_state[0]:
            print(
                f"Warning: zstd decompression exited with code {rc} for {file_path} "
                "(file may be truncated or corrupted)",
                file=sys.stderr,
            )


def _decode_delimited_stream(
    reader, file_path: str, pb2, truncated_out: Optional[List[bool]] = None
) -> Iterator[Dict[str, Any]]:
    stream = _BufferedByteStream(reader, file_path)
    while True:
        msg_len = stream.read_varint32()
        if msg_len is None:
            break
        payload = stream.read_exact(msg_len)
        if payload is None:
            print(
                f"Warning: truncated event record at tail of {file_path} (expected {msg_len} bytes)",
                file=sys.stderr,
            )
            break
        rec = pb2.EventRecord()
        rec.ParseFromString(payload)
        yield record_to_dict(rec)
    if truncated_out is not None:
        truncated_out[0] = stream.truncated


# COMPAT(legacy-json-event-log): Remove _iter_jsonl_events() when retiring legacy JSON .log files.
def _iter_jsonl_events(file_path: str) -> Iterator[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                print(
                    f"Warning: Skipping invalid JSON in {file_path} at line {line_num}: {exc}",
                    file=sys.stderr,
                )


def iter_events(file_path: str) -> Iterator[Dict[str, Any]]:
    """Yield event dicts from a .pb.zst file (or legacy JSONL .log file)."""
    if is_zstd_file(file_path):
        yield from _iter_pb_zst_events(file_path)
    else:
        # COMPAT(legacy-json-event-log): Remove fallback branch when retiring legacy JSON .log files.
        yield from _iter_jsonl_events(file_path)


def iter_events_from_files(files: Sequence[str]) -> Iterator[Dict[str, Any]]:
    for file_path in files:
        yield from iter_events(file_path)


def _list_by_prefix(directory: Path, prefix: str) -> List[str]:
    matches = sorted(str(p) for p in directory.glob(f"{prefix}*") if p.is_file())
    if not matches:
        return []
    # Active file has the shortest name (exact match) and is chronologically latest.
    exact = str(directory / prefix)
    if matches[0] == exact:
        return matches[1:] + matches[:1]
    return matches


def list_event_files(path: str) -> List[str]:
    """Return event publisher files in chronological order.

    Accepts either a single file path or a log directory containing
    event_publisher.pb.zst* and/or legacy event_publisher.log* files.
    """
    p = Path(path)
    if p.is_file():
        return [str(p)]
    if not p.is_dir():
        return []
    # COMPAT(legacy-json-event-log): Drop legacy event_publisher.log* discovery once JSON logs are retired.
    legacy = _list_by_prefix(p, "event_publisher.log")
    binary = _list_by_prefix(p, "event_publisher.pb.zst")
    return legacy + binary
