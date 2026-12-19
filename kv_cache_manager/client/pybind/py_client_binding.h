#pragma once

#include <pybind11/pybind11.h>

namespace kv_cache_manager {
// Embedders can expose the same versioned bindings in a private submodule.
void BindClient(pybind11::module_ &module);
} // namespace kv_cache_manager
