# rules_python

`MODULE.bazel` selects the official 0.34.0 module. Both standalone and embedding
roots apply `large-wheels.patch` explicitly: it preserves the existing stored ZIP
entries and ZIP64 support. Root module overrides do not propagate to consumers.

The old `extra_data` patch is replaced by the standard `data` attribute of
`compile_pip_requirements`. The old rules_cc import patch is unnecessary with the
module dependency graph. The unused legacy Triton patch is retired.
