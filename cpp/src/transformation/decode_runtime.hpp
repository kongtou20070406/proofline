#pragma once

#include "module_observation.hpp"
#include "proofline/transformation/decode.hpp"
#include "source_text.hpp"

#include <algorithm>
#include <string>
#include <string_view>

namespace proofline::transformation::deploy::decoding {

// The cache belongs to one generation, not to the model. Slots refer to
// execution order: a repeated module instance can occur at several depths.
inline std::string
runtime(std::string_view prefix, const Request& request, std::string_view input_name) {
    std::string source = R"PY(class @P@Decode:
    def __init__(self, owner, prompt, steps, window):
        self.position = 0
        self.slot = 0
        self.slots = []
        self.capacity = prompt.size(1) + steps - 1
        if window is not None:
            self.capacity = min(self.capacity, window)
        self.active = (steps > 1 and not owner.training and not @P@torch.is_grad_enabled()
                       and prompt.size(1) < self.capacity)
        # A hook can inspect the complete sequence, including the rows
        # skipped by compact decoding as well as by graph replay.
        if self.active and (@GLOBAL@ or any(m.training or 'forward' in vars(m) or @HOOKS@
                                            for m in owner.modules())):
            self.active = False

    def step(self, owner, tokens):
        length = tokens.size(1)
        if not self.active:
            return owner(@INPUT@tokens)
        if length > self.capacity or (self.position and length != self.position + 1):
            # A shifted context changes positions and earlier hidden states.
            self.active = False
            self.discard()
            return owner(@INPUT@tokens)
        self.slot = 0
        output = self.decode(owner, tokens[:, -1:] if self.position else tokens)
        self.position = length
        return output

    def decode(self, owner, tokens):
        return owner(@INPUT@tokens, @P@kv=self)

    def discard(self):
        self.slots.clear()

    def reserve(self, tensor):
        return tensor.new_empty((tensor.size(0), self.capacity, *tensor.shape[2:]))

    def update(self, column, tensor):
        # The two incoming edges of a layer can be evaluated in either
        # order. Preserve their evaluation sites, including inline operands.
        index = self.slot // 2
        self.slot += 1
        start = self.position
        stop = start + tensor.size(1)
        if not start:
            if len(self.slots) == index:
                self.slots.append([None, None])
            history = self.reserve(tensor)
            self.slots[index][column] = history
        else:
            history = self.slots[index][column]
        history[:, start:stop].copy_(tensor)
        return history[:, :stop] if start else tensor

    @property
    def mask(self):
        return None

    @property
    def causal(self):
        # A single query at absolute position t sees all t + 1 populated keys.
        # Dynamo can lift the growing cursor into a SymInt. Branch on
        # the phase so SDPA gets a literal bool, not a symbolic comparison.
        return False if self.position else True
)PY";
    if (std::ranges::contains(request.positions, Coordinate::Table, &Position::kind))
        source += R"PY(
    def offset(self, table, length, axis):
        return table.narrow(axis, self.position, length)
)PY";
    if (std::ranges::contains(request.positions, Coordinate::Range, &Position::kind))
        source += R"PY(
    def positions(self, *args, **options):
        if not self.position:
            return @P@torch.arange(*args, **options)
        return @P@torch.full((1,), self.position, dtype=options.get('dtype'),
                             device=options.get('device'))
)PY";
    source.replace(source.find("@GLOBAL@"), 8, global_observation("@P@torch"));
    source.replace(source.find("@HOOKS@"), 7, hook_observation("m._"));
    const std::string key = input_name.empty() ? "" : std::string(input_name) + "=";
    return syntax::prefixed(syntax::expand(source, "@INPUT@", key), prefix);
}

} // namespace proofline::transformation::deploy::decoding
