"""Public source recipes; the root WORKSPACE owns dependency selection."""

load("//open_source/deps:git.bzl", "git_deps")
load("//open_source/deps:http.bzl", "http_deps")

def public_dependencies():
    http_deps()
    git_deps()
