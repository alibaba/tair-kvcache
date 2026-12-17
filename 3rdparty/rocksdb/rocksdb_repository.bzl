"""Pinned RocksDB sources for standalone and embedding builds."""

ROCKSDB_VERSION = "9.10.0"
ROCKSDB_SHA256 = "fdccab16133c9d927a183c2648bcea8d956fb41eb1df2aacaa73eb0b95e43724"
ROCKSDB_URL = "https://codeload.github.com/facebook/rocksdb/tar.gz/refs/tags/v" + ROCKSDB_VERSION

def _manifest_sources(manifest, variable):
    sources = []
    collecting = False
    for line in manifest.splitlines():
        if line.startswith(variable + " ="):
            collecting = True
        elif collecting:
            source = line.strip()
            if source.endswith("\\"):
                source = source[:-1].strip()
            if not source:
                break
            if not source.endswith(".cc"):
                fail("Unexpected RocksDB library manifest entry: " + source)
            sources.append(source)
    return sources

def _rocksdb_repository_impl(ctx):
    ctx.download_and_extract(
        url = ctx.attr.urls,
        sha256 = ctx.attr.sha256,
        stripPrefix = ctx.attr.strip_prefix,
        type = "tar.gz",
    )

    ctx.patch(Label("//3rdparty/rocksdb:timer_shutdown.patch"), strip = 1)

    # Upstream's library manifest excludes benchmark and standalone tool mains.
    # Include the range-lock implementation required by the transaction sources.
    manifest = ctx.read("src.mk")
    sources = _manifest_sources(manifest, "LIB_SOURCES")
    ranges = _manifest_sources(manifest, "RANGE_TREE_SOURCES")
    if len(sources) < 100 or "util/build_version.cc" not in sources or not ranges:
        fail("Pinned RocksDB library manifests are missing or incomplete")
    sources += ranges
    for source in sources:
        if source != "util/build_version.cc" and not ctx.path(source).exists:
            fail("RocksDB library source does not exist: " + source)
    ctx.file("rocksdb_sources.bzl", "ROCKSDB_SOURCES = " + repr(sources) + "\n")

    # No Git executable, wall clock, CMake or host RocksDB package is needed.
    ctx.template("util/build_version.cc", "util/build_version.cc.in", substitutions = {
        "@GIT_SHA@": "0",
        "@GIT_TAG@": "v" + ctx.attr.version,
        "@GIT_MOD@": "1",
        "@GIT_DATE@": "",
        "@BUILD_DATE@": "source-archive-v" + ctx.attr.version,
        "@ROCKSDB_PLUGIN_EXTERNS@": "",
        "@ROCKSDB_PLUGIN_BUILTINS@": "",
    })
    ctx.file("WORKSPACE", "workspace(name = \"rocksdb\")\n")
    ctx.symlink(ctx.attr.build_file, "BUILD.bazel")

rocksdb_repository = repository_rule(
    implementation = _rocksdb_repository_impl,
    attrs = {
        "version": attr.string(default = ROCKSDB_VERSION),
        "urls": attr.string_list(default = [ROCKSDB_URL]),
        "sha256": attr.string(default = ROCKSDB_SHA256),
        "strip_prefix": attr.string(default = "rocksdb-" + ROCKSDB_VERSION),
        "build_file": attr.label(
            default = Label("//3rdparty/rocksdb:rocksdb.BUILD"),
            allow_single_file = True,
        ),
    },
)
