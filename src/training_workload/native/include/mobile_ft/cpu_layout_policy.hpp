#pragma once

#include "mobile_ft/core.hpp"
#include <cstdlib>
#include <string_view>

namespace mobile_ft {
inline bool is_physical_training_layout(std::string_view name) {
    return name=="attn_gather" || name=="attn_transpose" || name=="attn_merge" ||
           name=="pack_weight" || name=="pack_contiguous_A" || name=="_to_copy" ||
           name=="clone" || name=="contiguous" || name=="copy_";
}

inline bool force_training_cpu_layout(const Operator& op,std::string_view name) {
    return !op.metadata && is_physical_training_layout(name) &&
           std::getenv("MOBILE_FT_CPU_LAYOUT")!=nullptr;
}
}  
