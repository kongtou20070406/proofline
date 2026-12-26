#include "proofline/transformation/deployment_analysis.hpp"
#include "deployment_calls.hpp"

#include <algorithm>
#include <limits>
#include <ranges>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace proofline::transformation::deploy {
namespace detail {

struct Multiplicity {
    std::size_t calls{1}, owners{1};
    bool exact{true};

    void
    repeat(std::optional<std::size_t> length) {
        if (!length || (*length && calls > std::numeric_limits<std::size_t>::max() / *length)) {
            exact = false;
            return;
        }
        calls *= *length;
        owners *= *length;
    }

    void
    add(const Multiplicity& other) {
        const auto limit = std::numeric_limits<std::size_t>::max();
        exact &= other.exact && calls <= limit - other.calls;
        calls += std::min(limit - calls, other.calls);
        owners += std::min(limit - owners, other.owners);
    }
};

// Linkage is in callee-first order. Count distinct static module slots in
// the opposite direction: a block repeated in a ModuleList owns a different
// derived tensor at each slot; two calls on the same slot share one.
Outgoing
outgoing_calls(const semantics::Linkage& link) {
    Outgoing outgoing;
    for (const auto& edge : link.calls)
        if (!edge.target.empty())
            outgoing[edge.caller].push_back(&edge);
    return outgoing;
}

Invocations
collect_invocations(const Analysis& analysis, const Outgoing& outgoing) {
    const semantics::Linkage& link = analysis.linked;
    Invocations result;
    std::unordered_map<std::string_view, Multiplicity> parents;
    for (const auto& fn : link.program.functions | std::views::reverse) {
        const auto calls = outgoing.find(fn.symbol);
        if (calls == outgoing.end())
            continue;
        const semantics::FunctionFacts* caller = analysis.summary(fn.symbol);
        const Multiplicity incoming = parents[fn.symbol];
        std::set<std::pair<std::string_view, std::string_view>> distinct;
        for (const auto* edge : calls->second) {
            if (edge->recursive)
                continue;
            Multiplicity slots = incoming;
            if (caller)
                slots.repeat(
                    semantics::workload::multiplicity(analysis.modules(), fn, *caller, *edge)
                );
            // A second visit through the same module also executes every
            // child, but it does not allocate another child's snapshot.
            if (!distinct.emplace(edge->target, edge->receiver).second)
                slots.owners = 0;
            if (const auto* target = analysis.summary(edge->target))
                result[edge->target].push_back(
                    {edge, target, slots.calls, slots.owners, slots.exact}
                );
            parents.try_emplace(edge->target, Multiplicity{0, 0}).first->second.add(slots);
        }
    }
    // Preserve call-table order when accumulating floating-point costs.
    for (auto& [symbol, sites] : result)
        std::ranges::sort(sites, {}, &Invocation::edge);
    return result;
}

} // namespace detail

namespace {

// A model can be passed as a class to a factory, rather than invoked by
// forward. The frontend resolves those symbols once, including aliases.
// Edges to inherited state do not by themselves dispatch a base forward.
class Reachable {
public:
    explicit Reachable(const Analysis& analysis)
        : modules_(analysis.modules()) {
        for (const semantics::Function& fn : analysis.linked.program.functions)
            add(fn.symbol);
        if (analysis.linked.roots.size() == analysis.program.functions.size()) {
            for (const semantics::Model& model : analysis.program.models)
                symbols_.insert(model.symbol);
            return;
        }
        while (!pending_.empty()) {
            const std::string_view symbol = pending_.back();
            pending_.pop_back();
            if (const semantics::Model* model = modules_.model(symbol)) {
                state(*model);
                if (const semantics::Function* method = modules_.method(symbol, "forward"))
                    add(method->symbol);
            }
            if (const semantics::Function* fn = modules_.function(symbol)) {
                if (const semantics::Model* owner =
                        modules_.model(semantics::receiver_type(analysis.effective_function(*fn))))
                    state(*owner);
                for (const semantics::Term& term : fn->terms)
                    if (term.op == "call_module" || term.op == "call_method" || term.op == "call")
                        add(term.target);
                for (const std::string& reference : fn->references)
                    add(reference);
            }
        }
        symbols_.insert(states_.begin(), states_.end());
    }

    [[nodiscard]] bool
    contains(std::string_view symbol) const {
        return symbols_.contains(symbol);
    }

private:
    void
    add(std::string_view symbol) {
        if (!symbol.empty()
            && (modules_.model(symbol) || modules_.function(symbol))
            && symbols_.insert(symbol).second)
            pending_.push_back(symbol);
    }

    void
    state(const semantics::Model& model) {
        const auto visit = [&](const semantics::Model& type) {
            if (!states_.insert(type.symbol).second)
                return;
            if (const auto* init = modules_.method(type.symbol, "__init__"))
                add(init->symbol);
            for (const semantics::Member& member : type.members)
                if (member.kind == "module")
                    add(member.target);
            for (const std::string& component : type.components)
                add(component);
        };
        visit(model);
        for (const std::string& base : model.mro)
            if (const auto* ancestor = modules_.model(base))
                visit(*ancestor);
    }

    const semantics::Modules& modules_;
    std::unordered_set<std::string_view> symbols_, states_;
    std::vector<std::string_view> pending_;
};

} // namespace

struct Analysis::Facts {
    struct Procedure {
        const semantics::Function* body{};
        const semantics::FunctionFacts* summary{};
        const tensor_ir::Function* tensor{};
    };

    // Value indexes belong to a specific body: linked and source terms may
    // have identical IDs but distinct facts, callees or storage annotations.
    struct Values {
        explicit Values(const semantics::Function& fn) {
            definitions.reserve(fn.terms.size());
            for (const semantics::Term& term : fn.terms)
                definitions.emplace(term.id, &term);
        }

        semantics::Definitions definitions;
        std::optional<DefUse> edges;
    };

    Facts(const semantics::Program& program, const semantics::Linkage& linked)
        : modules(program.functions, linked.program.models) {
        procedures.reserve(linked.program.functions.size());
        for (const auto& fn : linked.program.functions)
            procedures[fn.symbol].body = &fn;
        for (const auto& summary : linked.functions)
            procedures[summary.symbol].summary = &summary;
    }

    [[nodiscard]] Procedure
    procedure(std::string_view symbol) const {
        const auto it = procedures.find(symbol);
        return it == procedures.end() ? Procedure{} : it->second;
    }

    semantics::Modules modules;
    std::optional<semantics::Modules> declarations;
    detail::Invocations calls;
    std::unordered_map<std::string_view, Procedure> procedures;
    std::unordered_map<const semantics::Function*, Values> values;
    std::unordered_map<std::string_view, const graph_fusion::Choice*> choices;
    std::optional<Reachable> live;
    std::unordered_map<std::string, semantics::Computation> unscheduled;
    GraphPlans standalone;
};

Analysis::Analysis(
    const semantics::Program& original,
    const semantics::Linkage& facts,
    const tensor_ir::Module& module,
    const rewrites::RewritePolicy& numerics,
    const Settings& options,
    const machine::Target* machine,
    GraphPlans* output
)
    : program(original),
      linked(facts),
      optimized(module),
      policy(numerics),
      settings(options),
      target(machine),
      formats(machine, options.dtype),
      facts_(std::make_shared<Facts>(original, linked)) {
    facts_->live.emplace(*this);
    facts_->calls = detail::collect_invocations(*this, detail::outgoing_calls(linked));
    GraphPlans& plans = output ? *output : facts_->standalone;
    plans.clear();
    graph_plans = &plans;
    const machine::Target unpriced;
    for (const tensor_ir::Function& fn : optimized.functions) {
        facts_->procedures[fn.symbol].tensor = &fn;
        const graph_fusion::Options query = this->options(fn.symbol);
        auto& choices = plans.emplace(fn.symbol, graph_fusion::plan(fn, query)).first->second;
        for (graph_fusion::Choice& choice : choices) {
            if (!choice.alternatives.empty())
                choice.decision =
                    graph_fusion::assess(choice, target ? *target : unpriced, choice.id);
            facts_->choices.emplace(choice.id, &choice);
        }
    }
}

graph_fusion::Options
Analysis::options(std::string_view symbol) const {
    return {
        .backend = settings.kernel_backend(),
        .numerics = policy.numerics,
        .dtype = settings.dtype,
        .target = target,
        .policy = &policy,
        .frozen = settings.frozen,
        .visits = invocations(symbol),
        .modules = &modules(),
        .prefer_generated = settings.prefer_generated(),
        .explicit_dtype = settings.explicit_dtype,
        .formats = &formats,
        .training = settings.training
    };
}

const semantics::Modules&
Analysis::modules() const {
    return facts_->modules;
}

const semantics::Modules&
Analysis::declarations() const {
    if (!facts_->declarations)
        facts_->declarations.emplace(program);
    return *facts_->declarations;
}

bool
Analysis::reachable(std::string_view symbol) const {
    return facts_->live->contains(symbol);
}

std::span<const Invocation>
Analysis::invocations(std::string_view symbol) const {
    const auto it = facts_->calls.find(symbol);
    if (it == facts_->calls.end())
        return {};
    return it->second;
}

const semantics::Function*
Analysis::function(std::string_view symbol) const {
    return modules().function(symbol);
}

const semantics::Function*
Analysis::linked_function(std::string_view symbol) const {
    return facts_->procedure(symbol).body;
}

const semantics::Function&
Analysis::effective_function(const semantics::Function& original) const {
    const auto* body = linked_function(original.symbol);
    return body ? *body : original;
}

const semantics::FunctionFacts*
Analysis::summary(std::string_view symbol) const {
    return facts_->procedure(symbol).summary;
}

const semantics::FunctionFacts&
Analysis::facts_for(const semantics::Function& fn) const {
    if (const auto* known = summary(fn.symbol))
        return *known;
    static const semantics::FunctionFacts empty;
    return empty;
}

const semantics::Member*
Analysis::member(std::string_view owner, std::string_view name) const {
    return modules().member(owner, name);
}

const tensor_ir::Function*
Analysis::tensor_function(std::string_view symbol) const {
    return facts_->procedure(symbol).tensor;
}

const semantics::Computation&
Analysis::computation(const semantics::Function& fn) const {
    if (const auto* tensor = tensor_function(fn.symbol))
        return tensor->computation;
    // Unlinked definitions (for example a constructor helper) have no
    // scheduled blocks. Use the same semantic builder, once per definition.
    auto [it, fresh] = facts_->unscheduled.try_emplace(fn.symbol);
    if (fresh)
        it->second = semantics::compute(modules(), fn);
    return it->second;
}

const semantics::Definitions&
Analysis::definitions(const semantics::Function& fn) const {
    return facts_->values.try_emplace(&fn, fn).first->second.definitions;
}

DefUse::DefUse(const semantics::Function& fn, const semantics::Definitions& definitions)
    : values(definitions) {
    readers_.reserve(fn.terms.size());
    for (const semantics::Term& term : fn.terms)
        for (const Id input : term.inputs)
            readers_[input].push_back(&term);
}

std::span<const semantics::Term* const>
DefUse::users(Id id) const {
    const auto it = readers_.find(id);
    return it == readers_.end() ? std::span<const semantics::Term* const>{} : it->second;
}

const DefUse&
Analysis::def_use(const semantics::Function& fn) const {
    Facts::Values& values = facts_->values.try_emplace(&fn, fn).first->second;
    if (!values.edges)
        values.edges.emplace(fn, values.definitions);
    return *values.edges;
}

const graph_fusion::Choice*
Analysis::choice(std::string_view id) const {
    const auto it = facts_->choices.find(id);
    return it == facts_->choices.end() ? nullptr : it->second;
}

WorkloadPlans
plan_workload(const Analysis& analysis) {
    WorkloadPlans plans;
    plans.products = products::plan(analysis);
    plans.weights = frozen::plan(analysis);
    plans.demand = tail::plan(analysis);
    plans.decode = decoding::requests(analysis);
    plans.spatial = strips::plan(analysis);
    plans.training = train_memory::plan(analysis);
    return plans;
}

std::string_view
name(Backend backend) {
    switch (backend) {
    case Backend::Auto:
        return "auto";
    case Backend::Torch:
        return "torch";
    case Backend::Inductor:
        return "inductor";
    case Backend::Triton:
        return "triton";
    case Backend::Cuda:
        return "cuda";
    }
    throw std::invalid_argument("Unknown deployment backend");
}

std::string_view
name(Dispatch dispatch) {
    switch (dispatch) {
    case Dispatch::Static:
        return "static";
    case Dispatch::Multiversion:
        return "multiversion";
    case Dispatch::Adaptive:
        return "adaptive";
    }
    throw std::invalid_argument("Unknown deployment dispatch mode");
}

} // namespace proofline::transformation::deploy
