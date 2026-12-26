#include "proofline/semantics/semantic_program.hpp"

namespace proofline::semantics {

const std::string&
receiver_type(const Function& function) {
    const auto it = function.attributes.find("receiver_type");
    return it == function.attributes.end() || it->second.empty() ? function.owner : it->second;
}

std::string_view
local_binding(const Function& function, Id id) {
    const auto it = function.attributes.find("local." + std::to_string(id));
    return it == function.attributes.end() ? std::string_view{} : std::string_view(it->second);
}

bool
local_captured(const Function& function, std::string_view binding) {
    return !binding.empty()
           && (function.attributes.contains("reflective")
               || function.attributes.contains("captured." + std::string(binding)));
}

bool
local_escapes(const Function& function, std::string_view binding) {
    return local_captured(function, binding)
           || (!binding.empty() && function.attributes.contains("aliased." + std::string(binding)));
}

bool
local_escapes(const Function& function, Id id) {
    return local_escapes(function, local_binding(function, id));
}

std::string_view
element_name(std::string_view spelling) {
    if (spelling.starts_with("torch."))
        spelling.remove_prefix(6);
    if (spelling == "float32" || spelling == "float")
        return "fp32";
    if (spelling == "float64" || spelling == "double")
        return "fp64";
    if (spelling == "float16" || spelling == "half")
        return "fp16";
    if (spelling == "bfloat16")
        return "bf16";
    if (spelling == "long")
        return "int64";
    if (spelling == "int")
        return "int32";
    if (spelling == "short")
        return "int16";
    return spelling;
}

} // namespace proofline::semantics
