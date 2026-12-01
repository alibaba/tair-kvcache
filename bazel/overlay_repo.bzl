"""Local overlay repository rule for optional superproject extensions.

In standalone open-source checkouts, repositories resolve to ``default_subdir``
inside the workspace (e.g. ``open_source`` and ``open_source/deps``).

When embedded inside a superproject, setting ``TAIR_KVCACHE_OVERLAY_ROOT``
(typically via ``../.internal_bazelrc``) redirects these repositories to the
enclosing repository without creating symlinks inside the open-source tree.
"""

def _overlay_local_repository_impl(ctx):
    override = ctx.os.environ.get("TAIR_KVCACHE_OVERLAY_ROOT", "")
    if override:
        if override == "..":
            target = ctx.workspace_root.dirname
        else:
            target = ctx.path(override)
        if ctx.attr.subdir:
            target = target.get_child(ctx.attr.subdir)
    else:
        target = ctx.workspace_root.get_child(ctx.attr.default_subdir)

    skip = {name: True for name in ctx.attr.exclude}
    for entry in target.readdir():
        if entry.basename in skip:
            continue
        ctx.symlink(entry, entry.basename)

overlay_local_repository = repository_rule(
    implementation = _overlay_local_repository_impl,
    attrs = {
        "default_subdir": attr.string(mandatory = True),
        "subdir": attr.string(default = ""),
        "exclude": attr.string_list(default = []),
    },
    environ = ["TAIR_KVCACHE_OVERLAY_ROOT"],
    local = True,
)
