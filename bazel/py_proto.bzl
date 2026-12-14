def _generate_grpc_proto_impl(ctx):
    # input proto file
    proto_file = ctx.file.proto

    # output proto file
    pb2_file = ctx.actions.declare_file(proto_file.basename.replace(".proto", "_pb2.py"))
    pb2_grpc_file = ctx.actions.declare_file(proto_file.basename.replace(".proto", "_pb2_grpc.py"))

    # Use paths relative to the owning repository in generated Python imports.
    # Canonical external repository names are not Python package names.
    proto_root = ctx.label.workspace_root or "."
    # The declared output already accounts for the external-repository layout.
    # In sibling layout bin_dir includes the repository; workspace_root is ../repo.
    output_dir = pb2_file.dirname
    if ctx.label.package:
        output_dir = output_dir[:-(len(ctx.label.package) + 1)]

    # use create_grpc_proto generate proto py files
    ctx.actions.run(
        outputs = [pb2_file, pb2_grpc_file],
        inputs = [proto_file],
        executable = ctx.executable.create_grpc_proto,
        arguments = [proto_file.path, output_dir, proto_root],
        tools = [ctx.executable.create_grpc_proto]
    )

    # pack as py_library
    return [
        DefaultInfo(files = depset([pb2_file, pb2_grpc_file])),
        PyInfo(
            transitive_sources = depset([pb2_file, pb2_grpc_file]),
        ),
    ]

generate_grpc_proto = rule(
    implementation = _generate_grpc_proto_impl,
    attrs = {
        "proto": attr.label(
            allow_single_file = [".proto"],
            mandatory = True,
        ),
        "create_grpc_proto": attr.label(
            executable = True,
            cfg = "exec",
            mandatory = True,
        ),
    },
)
