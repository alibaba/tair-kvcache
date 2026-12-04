"""One set of public repository identities for all module consumers."""
load("//open_source/deps:http.bzl", "http_deps")
load("//open_source/deps:git.bzl", "git_deps")

def _dependencies_impl(module_ctx):
    http_deps()
    git_deps()

dependencies = module_extension(implementation = _dependencies_impl)
