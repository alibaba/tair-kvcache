#include "kv_cache_manager/client/pybind/py_client_binding.h"

PYBIND11_MODULE(kvcm_py_client, module) {
    kv_cache_manager::BindClient(module);
}
