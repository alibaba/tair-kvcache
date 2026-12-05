#pragma once
#include <memory>
#include <string>

#include "src/master/optimizer/config/optimizer_config.h"
#include "src/master/optimizer/trace_loader/optimizer_schema_trace.h"

namespace kv_cache_manager {
class OptimizerLoader {
public:
    OptimizerLoader() = default;
    ~OptimizerLoader() = default;

    static std::vector<std::shared_ptr<OptimizerSchemaTrace>> LoadTrace(OptimizerConfig &config);
};
} // namespace kv_cache_manager