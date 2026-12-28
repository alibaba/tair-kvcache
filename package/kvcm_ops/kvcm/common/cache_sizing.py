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
    return {
        **response,
        "cache_sizing": {
            "capacity": _format_value(capacity_auto, sizing.get("capacity_mib"), " MiB"),
            "num_shard_bits": _format_value(sizing.get("num_shard_bits_auto", False), sizing.get("num_shard_bits")),
            "index_capacity_ratio": sizing.get("index_capacity_ratio") if capacity_auto else None,
            "max_total_index_capacity_ratio": sizing.get("max_total_index_capacity_ratio"),
        },
    }
