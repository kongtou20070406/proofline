#include "proofline/semantics/python/operators.hpp"

namespace proofline::semantics::python {

std::optional<Operator>
torch_operator(std::string_view target, bool method) {
    return resolve_operator(target, method ? OperatorForm::TensorMethod : OperatorForm::Qualified);
}

} // namespace proofline::semantics::python
