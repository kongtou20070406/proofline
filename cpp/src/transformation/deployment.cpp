#include "proofline/transformation/deployment.hpp"
#include "deployment_selection.hpp"
#include "dispatch_regions.hpp"
#include "forward_replay.hpp"
#include "graph_fusion_binding.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::deploy {
namespace {

using Helpers = std::map<std::string, std::string, std::less<>>;

// Placement and physical discovery answer different questions. A single
// region may contain several choices, and several launches may implement
// one choice. Neither the kernel count nor a source span identifies a cut.
void
record_placements(const Context& context, const Families& families, Plan& result) {
    using State = PlacementResult::State;
    std::unordered_set<std::string_view> installed;
    std::unordered_map<std::string_view, std::size_t> offered;
    for (const DeviceRegion& region : result.device_regions)
        installed.insert(region.choice_ids.begin(), region.choice_ids.end());
    for (std::size_t index = 0; index < result.decisions.size(); ++index) {
        const Selection& selection = result.decisions[index];
        for (const std::string& id : selection.choice_ids) {
            const auto [it, inserted] = offered.try_emplace(id, index);
            if (!inserted && selection.decision.selected)
                it->second = index;
        }
    }
    for (const auto& [symbol, choices] : *context.graph_plans)
        for (const graph_fusion::Choice& choice : choices) {
            const std::string& id = choice.id;
            if (installed.contains(id))
                result.placements.push_back({id, State::Installed, {}});
            else if (const auto it = offered.find(id); it != offered.end()) {
                const Selection& selection = result.decisions[it->second];
                const std::size_t selected = selection.decision.selected;
                // A named implementation can include a second public
                // operator, e.g. the all-masked-rows correction for SDPA.
                const bool named = selected
                                   && families[it->second].alternatives[selected - 1].strategy
                                          == graph_fusion::Strategy::NamedLibrary;
                result.placements.push_back(
                    {id, named ? State::Library : State::Offered, selection.reason}
                );
            } else if (!context.settings.allows_device_kernels())
                result.placements.push_back(
                    {id,
                     State::Disabled,
                     "Execution policy: " + std::string(name(context.settings.device_policy()))}
                );
            else {
                const std::string_view reason = context.placement_reason(id);
                result.placements.push_back(
                    {id,
                     State::Unplaced,
                     reason.empty() ? "No source binding for this physical choice"
                                    : std::string(reason)}
                );
            }
        }
}

struct Changes {
    bool import_torch{};
    Helpers helpers;
    std::map<std::string, Helpers> siblings;
    std::vector<Modification> edits;
};

std::string_view
newline(std::string_view text) {
    const auto at = text.find_first_of("\r\n");
    if (at == text.npos || text[at] == '\n')
        return "\n";
    return text.substr(at, 2) == "\r\n" ? "\r\n" : "\r";
}

std::string
lines(std::string_view value, std::string_view ending) {
    // Code fragments may splice original CRLF slices into an LF template.
    // Only the generated line boundaries need adapting to the source file.
    if (ending == "\n")
        return std::string(value);
    std::string result;
    for (std::size_t i = 0; i < value.size(); ++i) {
        if (value[i] == '\n' && (!i || value[i - 1] != '\r'))
            result += ending;
        else
            result += value[i];
    }
    return result;
}

std::string
definitions(const Helpers& helpers) {
    std::string result;
    for (const auto& [key, code] : helpers) {
        if (code.empty())
            continue;
        result += code;
        if (result.back() != '\n')
            result += '\n';
        result += '\n';
    }
    return result;
}

std::size_t
prologue_end(const SourceFile& file) {
    // Start just before the first executable statement. Shebang, encoding
    // cookie, module docstring, future imports and their comments stay put.
    bool first = true;
    for (const Node* entry : file.tree.root().children("body")) {
        const Node* value = entry->child("value");
        const bool doc = first
                         && entry->kind == "Expr"
                         && value
                         && value->kind == "Constant"
                         && value->text("value_type") == "str";
        first = false;
        if (doc || (entry->kind == "ImportFrom" && entry->text("module") == "__future__"))
            continue;
        const auto start = entry->decorated().begin;
        const auto prior = std::string_view(file.text).substr(0, start);
        const auto line = prior.find_last_of("\r\n") + 1;
        return prior.substr(line).find_first_not_of(" \t\f") == prior.npos ? line : start;
    }
    return file.text.size();
}

void
add(std::map<std::size_t, Changes>& files,
    const Context& context,
    const std::string& site,
    Alternative& choice) {
    for (TextEdit& edit : choice.edits) {
        const auto file = edit.span.file;
        if (file >= context.files.size())
            throw std::logic_error(site + ": missing edit location");
        if (context.text(edit.span) == edit.replacement)
            continue;
        syntax::preserve_comments(context, edit);
        Changes& out = files[file];
        out.import_torch |= edit.replacement.contains(context.torch_alias(file));
        out.edits.push_back({site, std::move(edit)});
    }
    for (Helper& helper : choice.helpers) {
        Changes& out = files[helper.file];
        if (helper.sidecar.empty())
            out.import_torch |= helper.source.contains(context.torch_alias(helper.file));
        Helpers& bucket = helper.sidecar.empty() ? out.helpers : out.siblings[helper.sidecar];
        auto [it, inserted] = bucket.try_emplace(helper.key, std::move(helper.source));
        if (!inserted && it->second != helper.source)
            throw std::logic_error(site + ": inconsistent helper " + helper.key);
    }
}

void
materialize(Plan& plan, const Context& context, std::size_t file, Changes& edits) {
    const SourceFile& snapshot = context.files[file];
    const std::string& text = snapshot.text;
    const auto ending = newline(text);
    if (edits.import_torch || !edits.helpers.empty()) {
        const auto offset = prologue_end(snapshot);
        std::string code;
        if (offset > 0 && text[offset - 1] != '\n' && text[offset - 1] != '\r')
            code += '\n';
        if (edits.import_torch)
            code += "import torch as " + context.torch_alias(file) + "\n\n";
        code += definitions(edits.helpers);
        edits.edits.push_back({"helpers", {{file, offset, offset}, std::move(code)}});
    }
    // The edits address one original revision. A single forward copy keeps
    // byte positions independent of all earlier, length-changing rewrites.
    std::ranges::stable_sort(edits.edits, {}, [](const Modification& value) {
        const auto span = value.edit.span;
        return std::tuple{span.begin, span.end, value.site != "helpers"};
    });
    std::string updated;
    updated.reserve(text.size());
    std::size_t cursor = 0;
    std::size_t delimiter = std::string::npos;
    std::unordered_set<std::string_view> keywords;
    for (auto& modification : edits.edits) {
        TextEdit& edit = modification.edit;
        const auto span = edit.span;
        if (edit.keyword) {
            if (span.begin != delimiter) {
                keywords.clear();
                delimiter = span.begin;
            }
            if (!keywords.insert(edit.keyword->name).second)
                continue;
            if (keywords.size() > 1)
                edit.replacement = edit.keyword->continuation;
        }
        edit.replacement = lines(edit.replacement, ending);
        if (!plan.changes.empty()
            && span == plan.changes.back().edit.span
            && edit.replacement == plan.changes.back().edit.replacement)
            continue;
        if (span.begin < cursor || span.end < span.begin || span.end > text.size())
            throw std::logic_error(modification.site + ": incompatible spans in " + snapshot.path);
        updated.append(text, cursor, span.begin - cursor);
        updated += edit.replacement;
        cursor = span.end;
        plan.changes.push_back(std::move(modification));
    }
    updated.append(text, cursor);
    if (updated != text)
        plan.revisions.push_back({file, {}, std::move(updated)});
    for (const auto& [sibling, helpers] : edits.siblings) {
        std::string source = definitions(helpers);
        if (const auto last = source.find_last_not_of("\r\n"); last != std::string::npos)
            source.resize(last + 1);
        source += '\n';
        plan.revisions.push_back({file, sibling, std::move(source)});
    }
}

} // namespace

Plan
select(const Context& context, Families families) {
    Plan result;
    detail::specialize(context, families);
    detail::schedule(context, families, result);
    for (std::size_t i = 0; i < families.size(); ++i) {
        Selection& selection = result.decisions[i];
        selection.choice_ids = families[i].choice_ids;
        if (const std::size_t index = selection.decision.selected)
            selection.paired_saving_us = families[i].alternatives.at(index - 1).saving_us;
    }
    graph_fusion::realize_sequences(context, families, result);
    detail::route(context, families, result);
    record_placements(context, families, result);
    std::map<std::size_t, Changes> files;
    for (std::size_t i = 0; i < families.size(); ++i) {
        const auto& choice = result.decisions[i].decision;
        if (choice.selected)
            add(files, context, choice.site, families[i].alternatives.at(choice.selected - 1));
    }
    auto playback = detail::forward_replay(
        context,
        result,
        [&](std::size_t file) -> std::span<const Modification> {
            const auto it = files.find(file);
            return it == files.end() ? std::span<const Modification>{} : it->second.edits;
        }
    );
    add(files, context, "forward_replay", playback);
    for (auto& [file, changes] : files)
        materialize(result, context, file, changes);
    return result;
}

Plan
optimize(const Context& context) {
    Families candidates;
    auto append = [&](Families group) {
        for (auto& family : group)
            candidates.push_back(std::move(family));
    };
    auto ssa = ssa_source(context);
    append(weights(context));
    append(demand(context));
    append(row_stream(context));
    append(decode(context));
    append(spatial(context));
    append(train_memory(context));
    auto kernels = implementations(context, ssa);
    // Some GPU offers also contain the standalone product tree. Retire
    // its smaller cut once both implementations share the epilogue quote.
    std::set<std::pair<std::string_view, Id>> expanded;
    for (const auto& kernel : kernels)
        if (kernel.product)
            expanded.emplace(kernel.symbol, kernel.product->root);
    if (!expanded.empty())
        std::erase_if(ssa, [&](const auto& tree) {
            return tree.product && expanded.contains({tree.symbol, tree.product->root});
        });
    append(std::move(kernels));
    append(std::move(ssa));
    return select(context, std::move(candidates));
}

} // namespace proofline::transformation::deploy
