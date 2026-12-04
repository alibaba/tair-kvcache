"""Stage runtime libraries beside a packaged extension, independent of solib paths."""

def _cc_shared_libraries_impl(ctx):
    libraries = {}
    for dep in ctx.attr.deps:
        for linker_input in dep[CcInfo].linking_context.linker_inputs.to_list():
            for library in linker_input.libraries:
                if library.dynamic_library:
                    source = library.dynamic_library
                    if source.basename in libraries and libraries[source.basename] != source:
                        fail("Conflicting runtime library: " + source.basename)
                    libraries[source.basename] = source
    outputs = []
    for basename, source in libraries.items():
        output = ctx.actions.declare_file(ctx.attr.directory + "/" + basename)
        ctx.actions.symlink(output = output, target_file = source)
        outputs.append(output)
    return [DefaultInfo(files = depset(outputs))]

cc_shared_libraries = rule(
    implementation = _cc_shared_libraries_impl,
    attrs = {
        "deps": attr.label_list(providers = [CcInfo]),
        "directory": attr.string(mandatory = True),
    },
)
