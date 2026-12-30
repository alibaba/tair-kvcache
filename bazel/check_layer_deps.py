#!/usr/bin/env python3
"""Verify unidirectional server module dependencies and Bazel visibility guardrails.

Core server unidirectional chain (see AGENTS.md and docs/design/module_architecture.md):
    service -> manager -> meta -> config -> data_storage -> common

Supporting / branch modules:
    - protocol: leaf contract layer (no dependencies on server C++ modules)
    - event: depends on common, protocol (and meta:cache_location via spec_events)
    - metrics: primitives depend on common; collector/reporter/health modules have
      narrow documented upward edges (metrics_reporter -> manager:cache_manager,
      redis_health_metrics -> meta:meta_indexer_manager & config,
      node_status_metrics -> config:leader_elector_base)
    - optimizer: side branch, never depended on by core server or client
    - kv_cache_manager/client: external-facing branch, never depended on by core server
"""

import argparse
import sys
from typing import Dict, Iterable, List, Optional, Set, Tuple

# Production inter-module allowlist: src_layer -> set of allowed dst_layers.
ALLOWED_LAYER_DEPS: Dict[str, Set[str]] = {
    "master_root": {"service"},
    "service": {
        "manager",
        "meta",
        "config",
        "data_storage",
        "common",
        "metrics",
        "event",
        "protocol",
    },
    "manager": {
        "meta",
        "config",
        "data_storage",
        "common",
        "metrics",
        "event",
        "protocol",
    },
    "meta": {
        "config",
        "data_storage",
        "common",
        "metrics",
    },
    "config": {
        "data_storage",
        "common",
        "protocol",
    },
    "data_storage": {
        "common",
    },
    "common": set(),
    "protocol": {
        "master_root",  # python proto codegen build tools (grpcio-tools/setuptools)
    },
    "event": {
        "common",
        "protocol",
    },
    "metrics": {
        "common",
        "config",
    },
    "optimizer": {
        "common",
        "config",
        "data_storage",
        "event",
        "metrics",
        "protocol",
    },
    "client": {
        "common",
        "config",
        "data_storage",
        "protocol",
    },
}

# Narrow, explicitly documented target-level cross-layer exceptions.
# Format: (src_target, dst_target) -> short architectural reason.
ALLOWED_TARGET_EXCEPTIONS: Dict[Tuple[str, str], str] = {
    # Documented intentional reverse edges (AGENTS.md & module_architecture.md §3.2):
    (
        "//src/master/common:request_context",
        "//src/master/metrics:metrics_collector",
    ): "Documented reverse edge: RequestContext records per-request metrics",
    (
        "//src/master/metrics:metrics_reporter",
        "//src/master/manager:cache_manager",
    ): "Documented reverse edge: metrics reporter reads live CacheManager state",
    # Narrow cross-cutting edges to value/registry targets:
    (
        "//src/master/metrics:redis_health_metrics",
        "//src/master/meta:meta_indexer_manager",
    ): "Redis health probe reads MetaIndexerManager backend status",
    (
        "//src/master/event/spec_events:spec_events",
        "//src/master/meta:cache_location",
    ): "Spec event payloads carry CacheLocation value type",
    (
        "//kv_cache_manager/client/src/internal/stub:base_stub",
        "//src/master/service/util:manager_message_proto_util",
    ): "Documented client stub reuse of proto<->domain conversion helper",
    # Optimizer narrow reuse of value types and HTTP/gRPC helpers:
    (
        "//src/master/optimizer:kvcm_event_subscriber",
        "//src/master/service/util:common",
    ): "Optimizer event subscriber reuses service util helper",
    (
        "//src/master/optimizer:optimizer_service_grpc",
        "//src/master/service/util:common",
    ): "Optimizer gRPC service reuses service util helper",
    (
        "//src/master/optimizer:optimizer_service_http",
        "//src/master/service/http_service:http_service",
    ): "Optimizer HTTP service reuses coroutine HTTP server",
}

# Prefix-based narrow allowlist for optimizer -> meta:cache_location (value type only).
ALLOWED_PREFIX_EXCEPTIONS: List[Tuple[str, str, str]] = [
    (
        "//src/master/optimizer/",
        "//src/master/meta:cache_location",
        "Documented optimizer reuse of CacheLocation value type",
    ),
]

# Guarded server/side layers whose production targets must NOT bypass layer visibility
# via //visibility:public.
GUARDED_VISIBILITY_LAYERS: Dict[str, str] = {
    "service": "//src/master:layer_service_visibility",
    "manager": "//src/master:layer_manager_visibility",
    "meta": "//src/master:layer_meta_visibility",
    "config": "//src/master:layer_config_visibility",
    "data_storage": "//src/master:layer_data_storage_visibility",
    "event": "//src/master:layer_event_visibility",
    "metrics": "//src/master:layer_metrics_visibility",
    "optimizer": "//src/master:layer_optimizer_visibility",
}


def layer_of(label: str) -> Optional[str]:
    if not label.startswith("//"):
        return None
    pkg = label[2:].split(":", 1)[0]
    parts = pkg.split("/") if pkg else []
    if len(parts) >= 2 and parts[0] == "src" and parts[1] == "master":
        if len(parts) == 2:
            return "master_root"
        return parts[2]
    if len(parts) >= 2 and parts[0] == "kv_cache_manager" and parts[1] == "client":
        return "client"
    return None


def is_test_target(label: str) -> bool:
    pkg, _, name = label[2:].partition(":")
    parts = pkg.split("/") if pkg else []
    if any(p in ("test", "tests", "perf_test") for p in parts):
        return True
    return name.endswith("_test") or name.endswith("Test") or name.startswith("test_")


def is_allowed_edge(src: str, dst: str) -> bool:
    src_layer = layer_of(src)
    dst_layer = layer_of(dst)
    if src_layer is None or dst_layer is None or src_layer == dst_layer:
        return True
    if src_layer not in ALLOWED_LAYER_DEPS:
        return True
    if dst_layer in ALLOWED_LAYER_DEPS[src_layer]:
        return True
    if (src, dst) in ALLOWED_TARGET_EXCEPTIONS:
        return True
    for src_prefix, exact_dst, _ in ALLOWED_PREFIX_EXCEPTIONS:
        if src.startswith(src_prefix) and dst == exact_dst:
            return True
    return False


def check_edges(edges: Iterable[Tuple[str, str]]) -> List[str]:
    violations: List[str] = []
    for src, dst in sorted(set(edges)):
        if is_test_target(src):
            continue
        if not is_allowed_edge(src, dst):
            src_layer = layer_of(src)
            dst_layer = layer_of(dst)
            allowed = sorted(ALLOWED_LAYER_DEPS.get(src_layer or "", set()))
            violations.append(
                f"  - Forbidden dependency: {src} -> {dst}\n"
                f"    Layer edge: {src_layer} -> {dst_layer} "
                f"(allowed targets from '{src_layer}': {', '.join(allowed) or '<none>'})"
            )
    return violations


def _extract_vis_target_layer(vis_label: str) -> Optional[str]:
    """Map a visibility label like //src/master/meta:__pkg__ to its layer."""
    if vis_label in ("//visibility:public", "//visibility:private"):
        return None
    if vis_label.startswith("//src/master:layer_") and vis_label.endswith("_visibility"):
        return None
    return layer_of(vis_label)


def check_visibilities(vis_entries: Iterable[Tuple[str, str]]) -> List[str]:
    by_target: Dict[str, Set[str]] = {}
    for target, vis in vis_entries:
        by_target.setdefault(target, set()).add(vis)

    violations: List[str] = []
    for target, vis_set in sorted(by_target.items()):
        if is_test_target(target):
            continue
        dst_layer = layer_of(target)
        if dst_layer not in GUARDED_VISIBILITY_LAYERS:
            continue
        expected_pg = GUARDED_VISIBILITY_LAYERS[dst_layer]
        if "//visibility:public" in vis_set:
            violations.append(
                f"  - Visibility bypass on {target}: uses //visibility:public\n"
                f"    Expected visibility to use {expected_pg} (or //visibility:private), "
                f"not //visibility:public."
            )
            continue
        for vis in sorted(vis_set):
            consumer_layer = _extract_vis_target_layer(vis)
            if consumer_layer is None or consumer_layer == dst_layer:
                continue
            # Allow test-only visibility grants (e.g. //src/master/metrics/test:__pkg__).
            if is_test_target(vis):
                continue
            # Check whether consumer_layer is allowed to depend on dst_layer, or covered by an
            # explicit target/prefix exception.
            if dst_layer in ALLOWED_LAYER_DEPS.get(consumer_layer, set()):
                continue
            vis_pkg = vis.split(":", 1)[0]
            has_exact_exception = any(
                exc_dst == target and exc_src.startswith(vis_pkg + ":")
                for exc_src, exc_dst in ALLOWED_TARGET_EXCEPTIONS
            )
            has_prefix_exception = any(
                exc_dst == target
                and (vis_pkg.startswith(src_prefix.rstrip("/")) or src_prefix.startswith(vis_pkg + "/"))
                for src_prefix, exc_dst, _ in ALLOWED_PREFIX_EXCEPTIONS
            )
            if not has_exact_exception and not has_prefix_exception:
                violations.append(
                    f"  - Unapproved visibility grant on {target}: exposes to {vis}\n"
                    f"    Layer '{consumer_layer}' is not allowed to depend on '{dst_layer}'. "
                    f"Remove the grant or document an explicit exception."
                )
    return violations


def parse_tsv(path: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) == 2:
                pairs.append((parts[0], parts[1]))
    return pairs


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Bazel server module layer dependencies.")
    parser.add_argument("--edges", required=True, help="Path to TSV of 'src_label\\tdst_label' edges.")
    parser.add_argument("--visibilities", required=True, help="Path to TSV of 'target\\tvis_label' entries.")
    args = parser.parse_args(argv)

    edges = parse_tsv(args.edges)
    visibilities = parse_tsv(args.visibilities)

    if not edges:
        print("ERROR: No dependency edges were collected; check layer_deps_test target wiring.", file=sys.stderr)
        return 1

    edge_violations = check_edges(edges)
    vis_violations = check_visibilities(visibilities)

    if not edge_violations and not vis_violations:
        src_targets = {src for src, _ in edges}
        vis_targets = {t for t, _ in visibilities}
        print(
            f"OK: Verified {len(edges)} inter-package dependency edges across "
            f"{len(src_targets)} targets ({len(vis_targets)} explicit visibility declarations); "
            f"unidirectional chain respected."
        )
        return 0

    print(
        "ERROR: Server unidirectional dependency chain violation detected!\n"
        "Declared core chain: service -> manager -> meta -> config -> data_storage -> common\n",
        file=sys.stderr,
    )
    if edge_violations:
        print("Forbidden cross-layer dependencies:", file=sys.stderr)
        for v in edge_violations:
            print(v, file=sys.stderr)
        print("", file=sys.stderr)
    if vis_violations:
        print("Forbidden visibility bypasses:", file=sys.stderr)
        for v in vis_violations:
            print(v, file=sys.stderr)
        print("", file=sys.stderr)

    print(
        "How to fix:\n"
        "  1. Invert the dependency (inject an interface/callback from the upper layer) or move\n"
        "     shared pure value types down to a lower layer.\n"
        "  2. Do NOT bypass Bazel visibility by switching targets to //visibility:public.\n"
        "  3. If a new cross-layer edge is genuinely required by design, update AGENTS.md,\n"
        "     docs/design/module_architecture.md, //src/master:BUILD visibility groups, and\n"
        "     bazel/check_layer_deps.py in the same PR with an explicit rationale.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
