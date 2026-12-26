#include "decode_graph.hpp"
#include "source_text.hpp"
#include "torch_runtime.hpp"

#include <algorithm>

namespace proofline::transformation::deploy::decoding {

std::string
graph_runtime(std::string_view prefix, std::string_view dtype, const Request& request) {
    // Capture only the deterministic projection/attention step. The author's
    // sampling code, RNG, stop conditions and context cropping remain outside.
    std::string source = compiler_binding("@P@compiling_decode", "@P@torch") + R"PY(
import threading as @P@threading

@P@streams = @P@threading.local()


def @P@arena(cuda, device, request):
    import weakref
    pools = vars(@P@streams).setdefault((device, 'pools'), [])
    for i, (keeper, lease) in enumerate(pools):
        prior = lease()
        if prior is None or prior.graph is None:
            pools[i] = keeper, weakref.ref(request)
            return keeper.pool()
    # Keep both the device and pinned-host pool IDs live. This tiny graph
    # owns no model data and is never replayed. Each overlapping request
    # gets its own arena on this thread's capture stream.
    keeper = cuda.CUDAGraph()
    with @P@capture(keeper):
        @P@torch.empty((), device=device).zero_()
    pools.append((keeper, weakref.ref(request)))
    return keeper.pool()


class @P@@CLASS@(@P@Decode):
    def __init__(self, owner, prompt, steps, window):
        super().__init__(owner, prompt, steps, window)
        self.stream = self.graph = self.bias = None
        self.enabled = False
        if not (self.active and prompt.is_cuda and @P@torch.version.cuda
                and self.capacity - prompt.size(1) >= @GROWTH@):
            return
        if @P@compiling_decode():
            return
        with @P@torch.cuda.device(prompt.device):
            if @P@torch.cuda.is_current_stream_capturing():
                return
        self.enabled = True

    def discard(self):
        super().discard()
        self.graph = self.logits = self.stream = self.token = self.cursor = self.bias = None

    def reserve(self, tensor):
        if not self.enabled:
            return super().reserve(tensor)
        # Store [batch, groups, time, width] physically, but present the
        # author's [batch, time, groups, width] interface to the append.
        b, _, groups, width = tensor.shape
        return tensor.new_zeros((b, groups, self.capacity, width)).transpose(1, 2)

    def update(self, column, tensor):
        if self.stream is None:
            return super().update(column, tensor)
        history = self.slots[self.slot // 2][column]
        self.slot += 1
        history.index_copy_(1, self.cursor, tensor)
        return history

    @property
    def mask(self):
        return self.bias
)PY";
    if (std::ranges::contains(request.positions, Coordinate::Table, &Position::kind))
        source += R"PY(
    def offset(self, table, length, axis):
        if self.stream is None:
            return super().offset(table, length, axis)
        return table.index_select(axis, self.cursor)
)PY";
    if (std::ranges::contains(request.positions, Coordinate::Range, &Position::kind))
        source += R"PY(
    def positions(self, *args, **options):
        if self.stream is None:
            return super().positions(*args, **options)
        return self.cursor.to(dtype=options.get('dtype'), device=options.get('device'))
)PY";
    if (request.attention.grouped)
        source += R"PY(
    @property
    def fast(self):
        return self.stream is not None

    def attend(self, query, key, value):
        # In a one-token step, each query head within a group is one row
        # against a shared K/V matrix. No repeat-interleave or K/V copies.
        b, heads, _, d = query.shape
        groups, n = key.shape[1:3]
        rows = heads // groups
        dv = value.size(3)
        if query.dtype == @P@torch.float32 and not @P@torch.backends.cuda.matmul.allow_tf32:
            q = query.reshape(b * groups, rows, d)
            k = key.reshape(b * groups, n, d)
            v = value.reshape(b * groups, n, dv)
            scores = @P@torch.baddbmm(self.bias, q, k.transpose(1, 2), alpha=d ** -0.5)
            out = @P@torch.bmm(scores.softmax(-1), v)
        else:
            q = query.reshape(b, groups, rows, d)
            out = @P@torch.nn.functional.scaled_dot_product_attention(q, key, value, attn_mask=self.bias)
        return out.reshape(b, heads, 1, dv)

)PY";
    source += R"PY(
    def _advance(self, owner):
        self.bias.index_fill_(1, self.cursor, 0.)
        logits = super().decode(owner, self.token)
        self.cursor.add_(1)
        return logits

    def decode(self, owner, tokens):
        if not self.enabled or not self.position or not self.slots:
            return super().decode(owner, tokens)
        cuda = @P@torch.cuda
        caller = cuda.current_stream(tokens.device)
        warm = self.stream is None
        if warm:
            self.token = tokens.new_empty(tokens.shape)
            self.cursor = @P@torch.full((1,), self.position, device=tokens.device, dtype=@P@torch.long)
            stride = (self.capacity + 7) // 8 * 8
            self.bias = self.slots[0][0].new_full((1, stride), float('-inf'))[:, :self.capacity]
            self.bias[:, :self.position].zero_()
            # Reuse a side stream, not the graph or its weights. cuBLAS owns
            # device workspaces per stream; a new stream per request retains them.
            streams = vars(@P@streams)
            self.stream = streams.get(tokens.device)
            if self.stream is None:
                streams[tokens.device] = self.stream = cuda.Stream(device=tokens.device)
        self.token.copy_(tokens)
        self.stream.wait_stream(caller)
        with cuda.stream(self.stream):
            if warm:
                # The first real incremental step doubles as warm-up.
                output = self._advance(owner)
            else:
                if self.graph is None:
                    self.graph = cuda.CUDAGraph()
                    pool = @P@arena(cuda, tokens.device, self)
                    with @P@capture(self.graph, pool):
                        self.logits = self._advance(owner)
                self.graph.replay()
                # The author may retain a score for more than one iteration.
                output = self.logits.clone()
        caller.wait_stream(self.stream)
        output.record_stream(caller)
        return output
)PY";
    const bool half = request.attention.grouped && (dtype == "fp16" || dtype == "bf16");
    source.replace(source.find("@GROWTH@"), 8, std::to_string(graph_min_growth));
    source.replace(source.find("@CLASS@"), 7, half ? "MaskedDecode" : "GraphDecode");
    // FlashAttention's variable-length interface separates fixed storage
    // offsets from the device-side valid length. See attention.cu in
    // PyTorch 2.11: only the varlen branch forwards seqused_k to the kernel.
    if (half)
        source += R"PY(

class @P@GraphDecode(@P@MaskedDecode):
    flash = None

    def reserve(self, tensor):
        if self.enabled and tensor.dtype in (@P@torch.float16, @P@torch.bfloat16):
            # Physical [batch, capacity, group, width] lets the variable-
            # length kernel read all slots without packing the live prefix.
            return tensor.new_zeros((tensor.size(0), self.capacity, *tensor.shape[2:]))
        return super().reserve(tensor)

    def discard(self):
        super().discard()
        self.flash = self.q_start = self.k_start = self.used = None

    def _advance(self, owner):
        if self.graph is None and self.bias.dtype in (@P@torch.float16, @P@torch.bfloat16):
            cuda = @P@torch.backends.cuda
            available = getattr(cuda, 'is_flash_attention_available', None)
            flash = getattr(@P@torch.ops.aten, '_flash_attention_forward', None)
            b = self.token.size(0)
            if (available and available() and cuda.flash_sdp_enabled()
                    and @P@torch.version.cuda and @P@torch.cuda.get_device_capability()[0] >= 8
                    and flash is not None and 'seqused_k' in str(flash.default._schema)
                    and b * self.capacity < 2 ** 31):
                self.flash = flash.default
                self.q_start = @P@torch.arange(b + 1, dtype=@P@torch.int32, device=self.token.device)
                self.k_start = self.q_start * self.capacity
                self.used = self.q_start.new_full((b,), self.position)
        if self.flash is not None:
            self.used.add_(1)
        return super()._advance(owner)

    def attend(self, query, key, value):
        d = query.size(-1)
        if (self.flash is not None and d == value.size(-1) and d <= 256 and d % 8 == 0
                and query.stride(-1) == 1 and query.dtype == self.bias.dtype):
            # Physical lengths stay constant through graph replay. Only
            # used[b] grows, so no dense mask changes the attention backend.
            q = query[:, :, 0]
            k = key.transpose(1, 2).flatten(0, 1)
            v = value.transpose(1, 2).flatten(0, 1)
            output = self.flash(q, k, v, self.q_start, self.k_start, 1, self.capacity,
                                0., False, False, seqused_k=self.used)[0]
            return output.unsqueeze(2)
        return super().attend(query, key, value)
)PY";
    return syntax::prefixed(source, prefix);
}

} // namespace proofline::transformation::deploy::decoding
