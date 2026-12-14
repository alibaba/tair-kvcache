"""Stream KVCM binary (.pb.zst) or legacy (.log) event publisher logs as JSONL."""

import argparse
import json
import sys

from .event_reader import iter_events_from_files, list_event_files


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 -m kvcm_ops dump_events",
        description="Decode KVCM event_publisher.pb.zst (or .log) files to JSONL.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--path",
        "-p",
        type=str,
        required=True,
        help="Path to a single event file or a log directory containing event_publisher.pb.zst*",
    )
    parser.add_argument(
        "--type",
        "-t",
        type=str,
        default="",
        help="Filter by event type (e.g., GetCacheLocation, StartWriteCache, CacheReclaimSubmit)",
    )
    parser.add_argument(
        "--source",
        "-i",
        type=str,
        default="",
        help="Filter by event source (instance_id)",
    )
    parser.add_argument(
        "--start-us",
        type=int,
        default=-1,
        help="Minimum trigger_time_us (inclusive)",
    )
    parser.add_argument(
        "--end-us",
        type=int,
        default=-1,
        help="Maximum trigger_time_us (inclusive)",
    )
    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=-1,
        help="Maximum number of matching events to output (-1 for unlimited)",
    )
    return parser.parse_args(argv)


def dump_events(
    path: str,
    event_type: str = "",
    source: str = "",
    start_us: int = -1,
    end_us: int = -1,
    limit: int = -1,
    out=None,
) -> int:
    if out is None:
        out = sys.stdout
    files = list_event_files(path)
    if not files:
        print(f"No event files found at: {path}", file=sys.stderr)
        return 0

    emitted = 0
    for ev in iter_events_from_files(files):
        if event_type and ev.get("type") != event_type:
            continue
        if source and ev.get("source") != source:
            continue
        ts = int(ev.get("trigger_time_us", 0))
        if start_us >= 0 and ts < start_us:
            continue
        if end_us >= 0 and ts > end_us:
            continue
        out.write(json.dumps(ev, separators=(",", ":"), ensure_ascii=False) + "\n")
        emitted += 1
        if limit >= 0 and emitted >= limit:
            break
    return emitted


def main(argv=None):
    args = parse_args(argv)
    dump_events(
        path=args.path,
        event_type=args.type,
        source=args.source,
        start_us=args.start_us,
        end_us=args.end_us,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
