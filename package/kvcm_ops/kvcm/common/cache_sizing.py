def _format_value(automatic, value, suffix=""):
    # Group settings omit automatic values. An effective shard count of zero bits is valid.
    if value is None:
        return "auto" if automatic else None
    text = f"{value}{suffix}"
    return f"auto(actual:{text})" if automatic else text


def format_cache_sizing(response):
    """Format optional sizing details for get_instance_group and get_instance."""
    sizing = response.get("cache_sizing")
    if not sizing or response.get("header", {}).get("status", {}).get("code") != "OK":
        return response

    capacity_auto = sizing.get("capacity_auto", False)
    # Older Masters return the previous JSON field name during a rolling upgrade.
    group_ratio = sizing.get("group_index_capacity_ratio", sizing.get("index_capacity_ratio"))
    return {
        **response,
        "cache_sizing": {
            "capacity": _format_value(capacity_auto, sizing.get("capacity_mib"), " MiB"),
            "num_shard_bits": _format_value(sizing.get("num_shard_bits_auto", False), sizing.get("num_shard_bits")),
            "group_index_capacity_ratio": group_ratio if capacity_auto else None,
            "max_total_index_capacity_ratio": sizing.get("max_total_index_capacity_ratio"),
        },
    }
