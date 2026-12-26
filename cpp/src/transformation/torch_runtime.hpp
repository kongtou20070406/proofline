#pragma once

#include <string>

namespace proofline::transformation::deploy {

// Dynamo recognizes the identity of this function while tracing. Resolve
// it on the importing worker, rather than wrapping it in another callable.
// Torch 2.2 uses _utils; newer wheels may drop that compatibility name.
[[nodiscard]] inline std::string
compiler_binding(const std::string& name, const std::string& module = "torch") {
    return name
           + " = getattr("
           + module
           + ".compiler, 'is_compiling', None) or "
           + module
           + "._utils.is_compiling\n";
}

} // namespace proofline::transformation::deploy
