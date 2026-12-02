"""Expose pinned in-tree sources without recording machine paths in the lockfile."""

def _vendored_repository_impl(ctx):
    directory = ctx.path(ctx.attr.root).dirname.get_child(ctx.attr.path)
    if not directory.exists:
        fail("Missing vendored source directory: " + str(directory))
    ctx.symlink(directory, ".")

vendored_repository = repository_rule(
    implementation = _vendored_repository_impl,
    attrs = {
        "root": attr.label(mandatory = True, allow_single_file = True),
        "path": attr.string(mandatory = True),
    },
    local = True,
)
