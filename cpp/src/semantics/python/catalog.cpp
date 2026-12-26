#include "proofline/semantics/python/catalog.hpp"
#include "proofline/semantics/catalog.hpp"

namespace proofline::semantics::python {
bool
is_module_type(std::string_view qualified) {
    return !module_symbol(qualified).empty();
}

std::string
canonical_symbol(std::string_view qualified) {
    const std::string_view match = module_symbol(qualified);
    return std::string(match.empty() ? qualified : match);
}
} // namespace proofline::semantics::python
