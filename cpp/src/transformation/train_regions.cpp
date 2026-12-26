#include "train_regions.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::train_memory {
namespace {

using deploy::Alternative;
using deploy::Context;
using deploy::Node;
using semantics::Function;
using semantics::Id;
using semantics::SourceSpan;
using semantics::Term;
using Names = std::unordered_set<std::string_view>;
namespace syntax = deploy::syntax;

// One source occurrence can house several consecutive activation exits.
// Keep their nested bindings until checkpoint placement is selected.
struct Step {
    const Node* statement;
    const Node* value;
    const Node* inner;
    std::string_view target;
    std::vector<std::string_view> reads;
    std::vector<const Term*> terms;
};

bool
expression(const Node* node) {
    return node && (node->kind == "Call" || node->kind == "BinOp" || node->kind == "UnaryOp");
}

using Occurrences = std::unordered_map<const Node*, std::vector<const Term*>>;

const Node*
leading(const Node& value, const Occurrences& occurrences) {
    // Residual branches often appear after a read of the skip value,
    // e.g. x + g(f(x)) or add(x, g(f(x))). Peel the first expression
    // requiring evaluation, leaving other effectful operands in place.
    const auto read = [](const Node* node) {
        return node->kind == "Name" || node->kind == "Constant";
    };
    if (value.kind == "BinOp") {
        const Node* left = value.child("left");
        return read(left) ? value.child("right") : left;
    }
    if (value.kind == "Call") {
        const Node* callee = value.child("func");
        if (callee->kind == "Attribute" && expression(callee->child("value")))
            return callee->child("value");
        // The frontend has already resolved static receiver paths. A
        // subscripted module and a named member bind operands identically.
        const auto it = occurrences.find(&value);
        const bool bound =
            it != occurrences.end() && std::ranges::any_of(it->second, [](const Term* term) {
                return term->op == "call_module";
            });
        if (!callee->dotted().empty() || bound) {
            for (const Node* arg : value.children("args"))
                if (!read(arg))
                    return arg;
            for (const Node* kw : value.children("keywords"))
                if (!read(kw->child("value")))
                    return kw->child("value");
        }
    }
    return value.child("operand");
}

bool
reads(const Node& node, Step& step, const Occurrences& occurrences) {
    if (&node == step.inner)
        return true;
    if (const auto it = occurrences.find(&node); it != occurrences.end())
        step.terms.insert(step.terms.end(), it->second.begin(), it->second.end());
    if (node.kind == "Name")
        step.reads.push_back(node.text("id"));
    // Lifting a closure or a binding expression changes its lexical scope.
    if (node.kind == "Lambda"
        || node.kind == "NamedExpr"
        || node.kind == "GeneratorExp"
        || node.kind.ends_with("Comp")
        || node.kind == "Await"
        || node.kind.starts_with("Yield")
        || node.kind == "IfExp"
        || node.kind == "BoolOp")
        return false;
    const auto name = node.kind == "Name" ? node.text("id") : node.text("attr");
    if ((name.starts_with("__") && !name.ends_with("__"))
        || name == "__class__"
        || (node.kind == "Call" && node.child("func")->dotted() == "super" && !node.child("args")))
        return false; // These names depend on the class body or method frame.
    for (const auto& field : node.fields)
        for (const Node* child : field.children())
            if (child && !reads(*child, step, occurrences))
                return false;
    return true;
}

// Keep lexical use sites as well as SSA identities. An alias assignment, a
// tuple return or a use in a later Python branch may have no tensor operation.
struct Scope {
    Names locals;
    Names external;
    std::unordered_map<std::string_view, std::size_t> last;

    void
    visit(const Node& node) {
        if (node.kind == "Name") {
            const auto name = node.text("id");
            if (node.child("ctx")->kind == "Store")
                locals.insert(name);
            else
                last[name] = std::max(last[name], node.location.end);
        } else if (node.kind == "Global" || node.kind == "Nonlocal") {
            const auto names = node.strings("names");
            external.insert(names.begin(), names.end());
        } else if (node.kind == "alias") {
            const auto alias = node.text("asname");
            const auto name = node.text("name");
            locals.insert(alias.empty() ? name.substr(0, name.find('.')) : alias);
        }
        for (const auto& field : node.fields)
            for (const Node* child : field.children())
                if (child)
                    visit(*child);
    }
};

struct Source {
    std::string owner;
    std::vector<Step> steps;
    // A block ending inside an unsplittable Python operand has no
    // standalone occurrence. Longer checkpoint intervals can still bind it.
    std::vector<std::optional<std::size_t>> cuts{0};

    // Pass the actual activation values to checkpoint, never a closure over
    // names which can be rebound by the remainder of forward.
    std::string
    lift(
        const Context& ctx,
        std::span<const Step> selected,
        const std::string& input,
        Alternative& out
    ) const {
        const SourceSpan start = selected.front().value->location;
        const std::string prefix = ctx.prefix(start.file);
        const std::string name = prefix
                                 + "replay_"
                                 + std::to_string(start.begin)
                                 + "_"
                                 + std::to_string(selected.back().value->location.end);
        std::string signature, arguments;
        const auto parameter = [&](std::string_view formal, std::string_view actual) {
            if (!signature.empty())
                signature += ", ";
            signature += formal;
            arguments += ", ";
            arguments += actual;
        };
        const std::string activation = prefix + "input";
        if (!input.empty())
            parameter(activation, input);
        Names bound;
        std::string body;
        const Node* inner = selected.front().inner;
        for (const Step& step : selected) {
            for (const auto read : step.reads)
                if (bound.insert(read).second)
                    parameter(read, read);
            const bool last = &step == &selected.back();
            if (!last && step.target.empty())
                continue;
            const SourceSpan value = step.value->location;
            const std::string rhs =
                inner ? syntax::splice(ctx, value, {{inner->location, activation}})
                      : std::string(ctx.text(value));
            body += last ? "    return " : "    " + std::string(step.target) + " = ";
            body += "(" + rhs + ")\n";
            if (!last)
                bound.insert(step.target);
            inner = nullptr;
        }
        out.helpers.push_back({start.file, name, "def " + name + "(" + signature + "):\n" + body});
        return prefix + "checkpoint(" + owner + ", " + name + arguments + ")";
    }

    bool
    render(const Context& ctx, const Schedule& schedule, Alternative& out) const {
        // Adjacent checkpoint intervals can share a statement. Compose the
        // earlier call into the next input before publishing one source edit.
        const Step* previous = nullptr;
        std::string call;
        for (const Segment& segment : schedule.segments) {
            if (!cuts[segment.begin] || !cuts[segment.end])
                return false;
            const std::size_t begin = *cuts[segment.begin], end = *cuts[segment.end];
            const Step& first = steps[begin];
            const Step& last = steps[end - 1];
            SourceSpan span = last.statement->location;
            span.begin = first.statement->location.begin;
            std::string input;
            if (previous && previous->statement == first.statement) {
                span.begin = out.edits.back().span.begin;
                out.edits.pop_back();
                input =
                    syntax::splice(ctx, first.inner->location, {{previous->value->location, call}});
            } else if (first.inner) {
                input = syntax::expression(ctx, first.inner);
            }
            call = lift(ctx, std::span(steps).subspan(begin, end - begin), input, out);
            out.edits.push_back(
                {span,
                 syntax::splice(ctx, last.statement->location, {{last.value->location, call}})}
            );
            previous = &last;
        }
        return true;
    }
};

class Bindings {
public:
    Bindings(const Context& context, const Function& function, const Cut& choice)
        : ctx(context),
          fn(function),
          cut(choice) {
        for (const Term& term : fn.terms)
            if (const Node* source = ctx.node(term.location))
                occurrences[source].push_back(&term);
        scope.locals.insert(fn.parameters.begin(), fn.parameters.end());
    }

    std::optional<Region>
    run(const Node& body) {
        scope.visit(body);
        const auto first = ctx.definitions(fn).at(cut.origins.front());
        // A lexical suite can be an arm of a conditional or loop body.
        // Start from the chosen SSA origin; a return nested in an if and
        // one after an early return expose the same checkpoint placement.
        for (const Node* cursor = ctx.node(first->location); cursor && cursor != &body;) {
            const Node* parent = ctx.parent(cursor);
            if (!parent)
                break;
            if (cursor->kind == "Return" || syntax::assigned(cursor)) {
                for (const auto& field : parent->fields) {
                    const auto children = field.children();
                    if (std::ranges::find(children, cursor) != children.end())
                        return suite(children);
                }
                break;
            }
            cursor = parent;
        }
        return {};
    }

private:
    std::optional<Region>
    suite(std::span<const Node* const> body) {
        std::vector<Step> run;
        for (const Node* statement : body) {
            const auto start = run.size();
            if (!append(*statement, run)) {
                run.resize(start);
                if (auto result = bind(run))
                    return result;
                run.clear();
            }
        }
        return bind(run);
    }

    const Context& ctx;
    const Function& fn;
    const Cut& cut;
    Scope scope;
    Occurrences occurrences;

    bool
    append(const Node& statement, std::vector<Step>& run) const {
        const Node* value = statement.child("value");
        const Node* target = syntax::assigned(&statement);
        if (!expression(value)
            || (target && scope.external.contains(target->text("id")))
            || (statement.kind != "Return" && (!target || target->kind != "Name")))
            return false;
        const auto begin = run.size();
        for (const Node* node = value; expression(node);) {
            const Node* inner = leading(*node, occurrences);
            if (!expression(inner))
                inner = nullptr;
            Step step{&statement, node, inner};
            if (node == value && target)
                step.target = target->text("id");
            if (!reads(*node, step, occurrences))
                return false;
            std::erase_if(step.reads, [&](std::string_view name) {
                return !scope.locals.contains(name);
            });
            // The input order in a call may differ from Python keyword
            // order. Terms all belong to the same contiguous function body.
            if (step.terms.empty())
                return false;
            std::ranges::sort(step.terms);
            run.push_back(std::move(step));
            node = inner;
        }
        std::reverse(run.begin() + begin, run.end());
        return true;
    }

    std::optional<Region>
    bind(std::span<Step> steps) const {
        std::unordered_map<Id, std::size_t> positions;
        for (std::size_t i = 0; i < steps.size(); ++i)
            for (const Term* term : steps[i].terms)
                positions.emplace(term->id, i);
        for (Id origin : cut.origins)
            if (!positions.contains(origin))
                return {};
        const auto begin = positions.at(cut.origins.front());
        const auto end = positions.at(cut.origins.back()) + 1;
        if (begin >= end)
            return {};

        Source source;
        source.owner = fn.parameters.front();
        for (const Id exit : cut.exits) {
            const std::size_t i = positions.at(exit);
            if (i < begin || i >= end)
                return {};
            source.cuts.push_back(
                steps[i].terms.back()->id == exit ? std::optional{i - begin + 1} : std::nullopt
            );
        }
        // Tensor uses are handled by the planner. Here a lexical read, e.g.
        // an assignment alias without its own IR term, can outlive the edit.
        Names bound;
        const auto last = steps[end - 1].statement->location.end;
        for (std::size_t i = end; i-- > begin;) {
            const auto name = steps[i].target;
            if (name.empty() || !bound.insert(name).second || i == end - 1)
                continue;
            const auto use = scope.last.find(name);
            if (use != scope.last.end() && use->second > last)
                return {};
        }
        SourceSpan anchor = steps[begin].statement->location;
        anchor.end = last;
        source.steps.reserve(end - begin);
        for (Step& step : steps.subspan(begin, end - begin)) {
            step.terms.clear();
            source.steps.push_back(std::move(step));
        }
        return Region{
            anchor,
            [&context = ctx, code = std::move(source)](const Schedule& schedule, Alternative& out) {
                return code.render(context, schedule, out);
            }
        };
    }
};

} // namespace

std::optional<Region>
explicit_region(const Context& ctx, const Function& fn, const Cut& cut) {
    const Node* body = ctx.node(fn.location, "FunctionDef");
    if (!body)
        return {};
    return Bindings(ctx, fn, cut).run(*body);
}

} // namespace proofline::transformation::train_memory
