"""Bazel aspect and test rule enforcing unidirectional server module dependencies."""

LayerGraphInfo = provider(
    doc = "Collected direct inter-package edges and target visibilities inside the owning repository.",
    fields = {
        "edges": "depset of 'src_label\\tdst_label' strings",
        "visibilities": "depset of 'target_label\\tvis_label' strings",
    },
)

_DEP_ATTRS = [
    "deps",
    "implementation_deps",
    "runtime_deps",
]

def _format_label(label):
    return "//{}:{}".format(label.package, label.name)

def _is_in_scope_package(pkg):
    return pkg == "src/master" or pkg.startswith("src/master/") or pkg.startswith("kv_cache_manager/")

def _layer_graph_aspect_impl(target, ctx):
    own_ws = ctx.label.workspace_name
    if target.label.workspace_name != own_ws or not _is_in_scope_package(target.label.package):
        return [LayerGraphInfo(edges = depset(), visibilities = depset())]

    src = _format_label(target.label)
    direct_edges = []
    transitive_edges = []
    direct_vis = []
    transitive_vis = []

    if hasattr(ctx.rule.attr, "visibility"):
        for v in getattr(ctx.rule.attr, "visibility"):
            if hasattr(v, "label"):
                v_label = v.label
            else:
                v_label = v
            direct_vis.append("{}\t{}".format(src, _format_label(v_label)))

    for attr_name in _DEP_ATTRS:
        if not hasattr(ctx.rule.attr, attr_name):
            continue
        attr_val = getattr(ctx.rule.attr, attr_name)
        if type(attr_val) != "list":
            continue
        for dep in attr_val:
            if type(dep) != "Target":
                continue
            if dep.label.workspace_name == own_ws and _is_in_scope_package(dep.label.package):
                dst = _format_label(dep.label)
                if dep.label.package != target.label.package:
                    direct_edges.append("{}\t{}".format(src, dst))
            if LayerGraphInfo in dep:
                info = dep[LayerGraphInfo]
                transitive_edges.append(info.edges)
                transitive_vis.append(info.visibilities)

    return [
        LayerGraphInfo(
            edges = depset(direct = direct_edges, transitive = transitive_edges),
            visibilities = depset(direct = direct_vis, transitive = transitive_vis),
        ),
    ]

layer_graph_aspect = aspect(
    implementation = _layer_graph_aspect_impl,
    attr_aspects = _DEP_ATTRS,
)

def _layer_deps_test_impl(ctx):
    all_edges = depset(transitive = [t[LayerGraphInfo].edges for t in ctx.attr.targets])
    all_vis = depset(transitive = [t[LayerGraphInfo].visibilities for t in ctx.attr.targets])

    edges_file = ctx.actions.declare_file(ctx.label.name + ".edges.tsv")
    vis_file = ctx.actions.declare_file(ctx.label.name + ".visibilities.tsv")

    ctx.actions.write(
        output = edges_file,
        content = "\n".join(sorted(all_edges.to_list())) + "\n",
    )
    ctx.actions.write(
        output = vis_file,
        content = "\n".join(sorted(all_vis.to_list())) + "\n",
    )

    checker = ctx.file._checker
    runner = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(
        output = runner,
        content = """#!/usr/bin/env bash
set -euo pipefail
exec python3 "{checker}" --edges "{edges}" --visibilities "{vis}" "$@"
""".format(
            checker = checker.short_path,
            edges = edges_file.short_path,
            vis = vis_file.short_path,
        ),
        is_executable = True,
    )

    runfiles = ctx.runfiles(files = [checker, edges_file, vis_file])
    return [
        DefaultInfo(
            executable = runner,
            runfiles = runfiles,
        ),
    ]

layer_deps_test = rule(
    implementation = _layer_deps_test_impl,
    attrs = {
        "targets": attr.label_list(
            mandatory = True,
            aspects = [layer_graph_aspect],
            doc = "Root targets whose configured dependency graph is validated against module layering rules.",
        ),
        "_checker": attr.label(
            default = Label("//bazel:check_layer_deps.py"),
            allow_single_file = True,
        ),
    },
    test = True,
    doc = "Validates unidirectional server module dependencies and visibility guardrails.",
)
