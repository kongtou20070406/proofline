#include "../../src/kernels/emit_rotary.hpp"
#include "../../src/kernels/emission_internal.hpp"
#include "../../src/kernels/emit_library.hpp"

#include <cassert>
#include <proofline/kernels/emission.hpp>
#include <stdexcept>

namespace {
void
library_product() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    KernelProgram product{KernelFamily::Gemm, 3, {{Op::Relu, {0}}}, {}, false, true};
    assert(library_epilogue_symbol(product) == "torch._addmm_activation");
    for (const std::string_view dtype : {"fp16", "bf16", "fp32"})
        assert(supports_library_epilogue(product, dtype));
    assert(!supports_library_epilogue(product, "fp64"));
    const std::string prepared = library_epilogue(product, "p", LibraryMode::Prepared);
    assert(prepared.contains("_addmm_activation(b, x, w)"));
    assert(prepared.contains("return run(args), run"));
    const std::string matrix = library_epilogue(product, "p", LibraryMode::Prepared, 2);
    assert(!matrix.contains(".ndim") && !matrix.contains(".shape"));
    assert(matrix.contains("_addmm_activation(b, x, w)"));
    const std::string batched = library_epilogue(product, "p", LibraryMode::Admitted, 4, {19, 31});
    assert(!batched.contains(".ndim") && !batched.contains("w.shape"));
    assert(batched.contains("(*x.shape[:-1], 31)"));
    assert(batched.contains("x.reshape(-1, 19)"));
    product.transpose_b = true;
    product.program.front().op = Op::GeluTanh;
    assert(supports_library_epilogue(product, "fp32"));
    assert(!supports_library_epilogue(product, "fp16"));
    assert(!supports_library_epilogue(product, "bf16"));
    const std::string admitted = library_epilogue(product, "p", LibraryMode::Admitted);
    assert(admitted.contains("_addmm_activation(b, x.reshape(-1, k), w.t(), use_gelu=True)"));
    assert(!admitted.contains("is_grad_enabled") && !admitted.contains("def run("));
    const std::string direct = library_epilogue(product, "p", LibraryMode::Direct);
    assert(direct.contains("torch.nn.functional.linear(x, w, b), approximate='tanh'"));
    product.program.front().op = Op::Gelu;
    assert(!supports_library_epilogue(product, "fp32"));
    product.program.front().op = Op::Relu;
    product.bias = false;
    assert(!supports_library_epilogue(product, "fp32"));
    product.bias = true;
    product.program.push_back({Op::Relu, {3}});
    assert(!supports_library_epilogue(product, "fp32"));
}

void
fixed_product() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    const KernelProgram gate{KernelFamily::Pointwise, 2, {{Op::Silu, {0}}, {Op::Mul, {2, 1}}}};
    const KernelProgram gemm{KernelFamily::Gemm, 2, {}, {}, true};
    const auto emit = [&](bool direct, FixedProduct product) {
        return triton_graph_launcher(
            gemm,
            "p",
            TritonForm::PackedGemm,
            &gate,
            direct,
            false,
            {},
            {},
            {},
            false,
            product
        );
    };
    const auto packed = emit(true, {172, 64});
    assert(packed.contains("@triton.jit\ndef _kernel_p(x0, x1, out, m, BLOCK: tl.constexpr)"));
    assert(packed.contains("if simulate_bf16:"));
    assert(packed.contains("m: int = args[0].numel() // 344"));
    assert(packed.contains("offsets = row[:, None] * 344 + inner[None, :]"));
    assert(packed.contains("x0 + 172 + offsets"));
    assert(packed.contains("triton.cdiv(64, block)"));
    assert(packed.contains("(*args[0].shape[:-1], 64)"));
    assert(!packed.contains(".shape[-1]") && !packed.contains("args[1].shape"));
    // Prefill, the final query and decode share one definition. Only the
    // first use of a given geometry should need the product's tile table.
    const Guard guard = plan_kernel({"gemm", "triton", "fp32", "numerical", {}}, {});
    const auto phased = triton_graph_launcher(
        gemm,
        "p",
        TritonForm::PackedGemm,
        &gate,
        true,
        false,
        {},
        {},
        {},
        false,
        {172, 64},
        guard.buckets
    );
    const std::string selection =
        "block, warps = (16, 2) if m <= 16 else (32, 4) if m <= 32 else (64, 4)";
    assert(!packed.contains(selection));
    assert(phased.contains("def _launch_p(args: tuple[torch.Tensor, ...])"));
    assert(phased.contains(selection));
    assert(phased.find("return hit(args)") < phased.find(selection));
    assert(phased.find("numel() // 344") < phased.find(selection));
    assert(phased.find(selection) < phased.find("triton.cdiv(m, block)"));
    const auto bound = emit(false, {172, 64});
    assert(bound.starts_with("@_triton_definitions.append\ndef _define_p() -> None:\n"));
    assert(bound.contains("global _kernel_p\n") && bound.contains("    @triton.jit\n"));
    assert(triton_graph_imports().contains("@_triton_definitions.append\ndef _triton_precision"));
    assert(!triton_graph_imports(true).contains("_triton_definitions"));
    assert(triton_graph_imports(true).contains("\n_triton_interpret = tl.constexpr("));
    assert(bound.contains("run(args[0], args[1], out, m, block)"));
    assert(emit(true, {172, {}}).contains("out, m, n, BLOCK: tl.constexpr"));
    assert(emit(true, {{}, 64}).contains("out, m, k: tl.constexpr, BLOCK: tl.constexpr"));
    const auto cuda = cuda_graph_launcher(gemm, "g", true, {}, {}, {}, {172, 64});
    assert(cuda.contains("scalar* out, int m)"));
    // Dense Linear loads weight rows along K even when N and K are
    // constants; masked loads and the multiply loop still use logical K.
    assert(cuda.contains("float b[TILE][TILE + 32/TILE]"));
    assert(cuda.contains("b_row = base + tx, b_col = first_col + y"));
    assert(cuda.contains("b[tx][y] = b_row < k && b_col < n ? decode(x1[b_col * k + b_row])"));
    static_assert(cuda_gemm_shared_bytes(32, true) == 8320);
    static_assert(cuda_gemm_shared_bytes(16, true, true) == 2304);
    static_assert(cuda_gemm_shared_bytes(16, false) == 2048);
    assert(cuda.contains("m: int = x.numel() // 172"));
    assert(cuda.contains("(*x.shape[:-1], 64), (m,), grid"));
    assert(cuda_graph_launcher(gemm, "g", false, {}, {}, {}, {172, {}}).contains("(m, n), grid"));
    assert(cuda_graph_launcher(gemm, "g", false, {}, {}, {}, {{}, 64}).contains("(m, k), grid"));
}

void
output_order() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    const InputMap transpose{{3, 37}, {1, 3}};
    const KernelProgram relu{KernelFamily::Pointwise, 1, {{Op::Relu, {0}}}};
    const auto fixed = triton_graph_launcher(
        relu,
        "p",
        TritonForm::Standard,
        nullptr,
        true,
        false,
        {},
        {},
        transpose
    );
    assert(fixed.contains("new_empty_strided((3,37,), (1,3,))"));
    assert(fixed.contains("tl.store(out + (offsets // 37) + (offsets % 37) * 3,"));
    assert(fixed.contains("mask = offsets < 111"));
    const auto cuda = cuda_graph_launcher(relu, "p", true, {}, {}, transpose);
    assert(cuda.contains("out[(idx / 37) + (idx % 37) * 3LL]"));
    assert(cuda.contains(".as_strided((3,37,), (1,3,))"));
    const auto dynamic = triton_graph_launcher(
        relu,
        "p",
        TritonForm::Standard,
        nullptr,
        false,
        true,
        {},
        {},
        {},
        true
    );
    assert(dynamic.contains("tl.store(out + offset_1,"));
    assert(dynamic.contains("LAYOUT[1]"));
    assert(dynamic.contains("_launch_p(values, block, warps, layout, out_strides)[0]"));
    assert(dynamic.contains("new_empty_strided(args[0].shape, out_strides)"));
}

void
fixed_input_maps() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    const InputMap view{{2, 3, 1, 37}, {37, 74, 37, 1}};
    const InputMap sliced{{2, 3, 1, 37}, {0, 74, 0, 2}};
    const InputMap weight{{2, 3, 1, 37}, {0, 0, 0, 3}};
    const std::vector<InputMap> maps{view, sliced, weight};
    const KernelProgram add{KernelFamily::Pointwise, 2, {{Op::Add, {0, 1}}}, {}, false, false, {1}};
    const KernelProgram rms{KernelFamily::RmsNorm, 3, add.program, 1e-4, false, true, {1}};
    const auto point = triton_graph_launcher(
        add,
        "p",
        TritonForm::Standard,
        nullptr,
        true,
        true,
        {},
        std::span(maps).first(2)
    );
    assert(!point.contains("LAYOUT") && !point.contains("_span"));
    assert(point.contains("args[0].new_empty((2,3,1,37,))"));
    assert(point.contains("(offsets // 111) * 37 + ((offsets // 37) % 3) * 74 + (offsets % 37)"));
    // Two coalesced axes separated by a singleton, repeated for each batch.
    assert(point.contains("x1 + (offsets % 111) * 2"));
    const auto norm =
        triton_graph_launcher(rms, "r", TritonForm::Standard, nullptr, true, false, {}, maps);
    assert(norm.contains("x2 + (offsets % 37) * 3"));
    assert(norm.contains("grid: tuple[int] = (6,)"));
    const auto cuda = cuda_graph_launcher(rms, "r", true, {}, maps);
    assert(cuda.contains("x2[((start + j) % 37) * 3LL]"));
    assert(cuda.contains("x1[(idx % 111) * 2LL]"));
    assert(!cuda.contains("_span"));

    const KernelProgram affine{KernelFamily::Gemm, 3, {}, {}, true, true};
    const std::vector<InputMap> factors{
        {{2, 3, 37}, {74, 148, 2}},
        {{17, 37}, {1, 17}},
        {{17}, {3}}
    };
    const auto dot = triton_graph_launcher(
        affine,
        "m",
        TritonForm::TiledGemm,
        nullptr,
        true,
        false,
        {},
        factors
    );
    assert(dot.contains("col[None, :] + inner[:, None].to(tl.int64) * 17"));
    assert(dot.contains("x2 + col * 3"));
    const auto linear = cuda_graph_launcher(affine, "m", true, {}, factors);
    assert(linear.contains("x0[(row / 3) * 74LL + (row % 3) * 148LL + (base + tx) * 2LL]"));
    assert(linear.contains("x1[col + b_row * 17LL]"));
    assert(linear.contains("float b[TILE][TILE];"));
    assert(linear.contains("x2[col * 3LL]"));

    // A logical A @ B with both factors column-major should transpose
    // both panels. Here the leading batch axis is folded into M.
    const std::vector<InputMap> column_major{{{2, 3, 37}, {3, 1, 6}}, {{37, 17}, {1, 37}}};
    const KernelProgram product{KernelFamily::Gemm, 2, {}};
    const std::string tiled = cuda_graph_launcher(product, "ab", false, {}, column_major);
    assert(tiled.contains("float a[TILE][TILE + 32/TILE]"));
    assert(tiled.contains("float b[TILE][TILE + 32/TILE]"));
    assert(
        tiled.contains("a[tx][y] = row < m && base + y < k ? decode(x0[row + (base + y) * 6LL])")
    );
    assert(tiled.contains("b[tx][y] = b_row < k && b_col < n ? decode(x1[b_row + b_col * 37LL])"));
}

void
fixed_row_width() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    const KernelProgram softmax{KernelFamily::Softmax, 1, {}};
    const KernelProgram norm{KernelFamily::RmsNorm, 2, {{Op::Add, {0, 1}}}, {}, false, false, {1}};
    for (const bool direct : {true, false}) {
        const auto soft =
            triton_graph_launcher(softmax, "s", TritonForm::Standard, nullptr, direct, false, 37);
        assert(soft.contains("def _kernel_s(x0, out, BLOCK: tl.constexpr)"));
        assert(soft.contains("* 37 + col") && soft.contains("mask = col < 37"));
        assert(soft.contains("numel() // 37") && !soft.contains("width"));
        assert(soft.contains("_kernel_s[grid](*args, out, BLOCK=block"));
        const auto rms =
            triton_graph_launcher(norm, "r", TritonForm::DynamicNorm, nullptr, direct, false, 37);
        assert(rms.contains("axis=0) / 37") && !rms.contains("width"));
        assert(rms.contains("out, epsilon, span_1, n_1, BLOCK=block"));
        if (!direct) {
            assert(soft.contains("run(args[0], out, block)"));
            assert(rms.contains("run(args[0], args[1], out, epsilon, span_1, n_1, block)"));
        }
        const auto cuda_soft = cuda_graph_launcher(softmax, "s", direct, 37);
        assert(cuda_soft.contains("scalar* out) {"));
        assert(cuda_soft.contains("constexpr int width = 37;"));
        assert(cuda_soft.contains("__shared__ float row[width];"));
        assert(cuda_soft.contains("tuple(x.shape), (), x.numel() // 37"));
        assert(!cuda_soft.contains("shared_bytes=") && !cuda_soft.contains("x.shape[-1]"));
        const auto cuda_rms = cuda_graph_launcher(norm, "r", direct, 37);
        assert(cuda_rms.contains("scalar* out, int span_1, int n_1)"));
        assert(cuda_rms.contains("args[1].numel(),), x.numel() // 37"));
    }
}

void
normalized_suffix() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    const KernelProgram
        layer{KernelFamily::LayerNorm, 4, {{Op::Add, {0, 1}}}, {}, false, true, {1}, {3, 37}, true};
    const std::vector<InputMap> maps{
        {{2, 3, 37}, {37, 74, 1}},
        {{2, 3, 37}, {0, 37, 1}},
        {{2, 3, 37}, {0, 74, 2}},
        {{2, 3, 37}, {0, 37, 1}}
    };
    for (const bool direct : {true, false}) {
        const std::string triton = triton_graph_launcher(
            layer,
            "layer",
            TritonForm::Standard,
            nullptr,
            direct,
            false,
            {},
            maps
        );
        assert(triton.contains("grid: tuple[int] = (2,)"));
        assert(triton.contains("mean = tl.sum(row, axis=0) / 111"));
        assert(triton.contains("row = tl.where(mask, row - mean, 0.0)"));
        assert(triton.contains("weight = tl.load(x2 + (offsets % 111) * 2"));
        assert(triton.contains("shift = tl.load(x3 + (offsets % 111)"));
        assert(triton.contains("normalized * weight + shift"));
        const std::string cuda = cuda_graph_launcher(layer, "layer", direct, {}, maps);
        assert(cuda.contains("constexpr int width = 111;"));
        assert(cuda.contains("(2,3,37,), (), 2,"));
        assert(cuda.contains("row[j] = (row[j] - anchor) - mean;"));
        assert(cuda.contains("decode(x2[((start + j) % 111) * 2LL])"));
        assert(cuda.contains(" + decode(x3[((start + j) % 111)])"));
    }

    // An optional bias can be present without a learned scale. The
    // parameter belongs to the affine tail, never to the prefix's data.
    const KernelProgram shifted{KernelFamily::LayerNorm, 2, {}, {}, false, true};
    const std::string live = emit_dynamic_norm(shifted, "shifted");
    assert(live.contains("shift = tl.load(x1 + col") && !live.contains("weight = tl.load("));
    assert(live.contains("epsilon: float = args[-1]"));
    for (const bool direct : {true, false}) {
        const std::string cuda = cuda_graph_launcher(shifted, "s", direct, {}, {}, {}, {}, true);
        assert(cuda.contains("scalar* out, int width, float epsilon)"));
        assert(cuda.contains(" / width + epsilon)"));
        assert(cuda.contains("source, args[:-1], tuple(x.shape), (width,)"));
        assert(cuda.contains("shared_bytes=width * 4, scalar=float(args[-1])"));
    }
    const KernelProgram rms{KernelFamily::RmsNorm, 2, {}, 1e-5, false, true, {}, {3, 37}};
    const std::string scale = emit_launcher(rms, Backend::Triton, "scale");
    assert(scale.contains("args[0].numel() // 111") && !scale.contains("mean = "));
}

void
activation_modes() {
    using namespace proofline::kernels;
    const KernelProgram prefix{KernelFamily::Pointwise, 1, {{Op::GeluTanh, {0}}}};
    const KernelProgram product{KernelFamily::Gemm, 2, {{Op::Gelu, {0}}}};
    // Both formulas can occur in the same launch. In this direction only
    // the rematerialized producer needs Triton's interpreter fallback.
    const std::string tiled = emit_tiled_gemm(product, "mixed", &prefix);
    assert(tiled.contains("_triton_interpret = tl.constexpr("));
    assert(tiled.find("libdevice.tanh(") < tiled.find("tl.dot("));
    assert(tiled.find("tl.dot(") < tiled.find("tl.erf("));

    for (Backend backend : {Backend::Triton, Backend::Cuda}) {
        for (const std::string_view name :
             {"gelu", "gelu_tanh", "relu6", "hardswish", "hardsigmoid", "sqrt"}) {
            const KernelProgram activation{KernelFamily::Pointwise, 1, {{parse_opcode(name), {0}}}};
            const KernelSpec spec = kernel_spec(activation, backend, "bf16", "numerical");
            assert(spec.ops.size() == 1 && spec.ops.front() == name);
            assert(plan_kernel(spec, {}).supported);
            assert(
                plan_kernel(kernel_spec(activation, backend, "bf16", "exact"), {}).supported
                == !name.starts_with("gelu")
            );
            const std::string code = emit_launcher(activation, backend, "activation");
            const bool cuda = backend == Backend::Cuda;
            assert(code.contains(cuda ? "erff(" : "tl.erf(") == (name == "gelu"));
            assert(code.contains(cuda ? "tanhf(" : "libdevice.tanh(") == (name == "gelu_tanh"));
            // A half-precision activation rounds only the returned value.
            const std::string_view cast = cuda ? " = rounded(" : ".to(out.dtype.element_ty)";
            const std::size_t rounding = code.find(cast);
            assert(rounding != code.npos && rounding == code.rfind(cast));
        }
        for (Op op : {Op::Maximum, Op::Minimum}) {
            const KernelProgram pair{KernelFamily::Pointwise, 2, {{op, {0, 1}}}};
            assert(plan_kernel(pair, backend, "fp32", "exact", {}).supported);
        }
    }
}

void
graph_launchers() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    const KernelProgram add{KernelFamily::Pointwise, 2, {{Op::Add, {0, 1}}}, {}, false, false, {1}};
    const auto direct = triton_graph_launcher(add, "add", TritonForm::Standard, nullptr, true);
    assert(triton_graph_imports().contains("import triton.language as tl"));
    assert(!direct.contains("import triton"));
    assert(direct.contains("layout: tuple[_Layout, ...] | None = None"));
    assert(direct.contains("1 if layout is not None else _span(args[0], args[1])"));
    assert(direct.contains("_triton_runner") && !direct.contains("_lookup("));
    assert(direct.contains("return hit(args)"));
    const auto flat = triton_graph_launcher(add, "add", TritonForm::Standard, nullptr, true, false);
    assert(!flat.contains("LAYOUT") && !flat.contains("_Layout"));
    assert(flat.contains("span_1: int = _span(args[0], args[1])"));
    const auto bound = triton_graph_launcher(add, "add");
    assert(bound.contains("return out, warmed"));
    assert(bound.contains("_launch_add(values, block, warps, layout)[0]"));
    assert(!bound.contains("_prepare_") && !bound.contains(".prepare"));
    const KernelProgram norm{KernelFamily::RmsNorm, 2, add.program, {}, false, false, {1}};
    const auto live = triton_graph_launcher(norm, "norm", TritonForm::DynamicNorm);
    assert(live.contains("        epsilon: float = args[-1]"));
    assert(live.contains("run(args[0], args[1], out, width, epsilon, span_1, n_1, block)"));

    const auto base = cuda_graph_preamble();
    assert(base.contains("def _cuda_run(") && !base.contains("_Dispatch"));
    assert(!base.contains("_cuda_reduction"));
    assert(base + cuda_graph_reduction() == cuda_graph_preamble(true));
    const auto run = cuda_graph_launcher(add, "add", true);
    assert(run.contains("return _cuda_run(") && !run.contains("_CudaPrepared"));
    const auto bind = cuda_graph_launcher(add, "add");
    assert(bind.contains("return _cuda_prepare(") && !bind.contains("@_cuda_site"));
    assert(!cuda_graph_runtime().contains("_cuda_site"));
}
} // namespace

void
triton_autograd_vjp() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    const KernelProgram swiglu{KernelFamily::Pointwise, 2, {{Op::Silu, {0}}, {Op::Mul, {2, 1}}}};
    const KernelProgram rms{KernelFamily::RmsNorm, 2, {}, 1e-5, false, true};
    const KernelProgram rms_dyn{KernelFamily::RmsNorm, 2, {}, {}, false, true};
    const KernelProgram ln{KernelFamily::LayerNorm, 3, {}, 1e-5, false, true, {}, {}, true};
    const KernelProgram sm{KernelFamily::Softmax, 1, {}};
    const KernelProgram gemm{KernelFamily::Gemm, 2, {}};
    KernelProgram approx = swiglu;
    approx.approx_sfu = true;
    KernelProgram bcast = swiglu;
    bcast.broadcast_inputs = {1};

    assert(supports_autograd(swiglu));
    assert(supports_autograd(rms));
    assert(supports_autograd(ln));
    assert(supports_autograd(sm));
    assert(supports_autograd(bcast));
    assert(!supports_autograd(gemm));
    assert(!supports_autograd(approx));

    const std::string sg_code = emit_autograd_launcher(swiglu, "swiglu");
    assert(sg_code.contains("def _fwd_kernel_swiglu("));
    assert(sg_code.contains("def _bwd_kernel_swiglu("));
    assert(sg_code.contains("class _Autograd_swiglu(torch.autograd.Function):"));
    assert(sg_code.contains("NEED_0: tl.constexpr, NEED_1: tl.constexpr"));
    assert(sg_code.contains("_sig_2 = tl.sigmoid(v0)"));
    assert(sg_code.contains("grad_out.contiguous()"));
    assert(!sg_code.contains("atomic_add"));

    // Broadcast-input VJP: emits _span, FP32 scratch, exact host reduction, zero atomics
    const std::string bcast_code = emit_autograd_launcher(bcast, "bc");
    assert(bcast_code.contains("def _span("));
    assert(bcast_code.contains("((offsets // span_1) % n_1)"));
    assert(bcast_code.contains("dx1_full = torch.empty((size,)"));
    assert(bcast_code.contains("dx1_full.view(size // (n_1 * span_1), n_1, span_1).sum(dim=(0, 2))"));
    assert(!bcast_code.contains("atomic_add"));

    // Pure-identity pointwise (x + y): zero backward kernel, zero saved tensors, zero-copy dy
    const KernelProgram pure_add{KernelFamily::Pointwise, 2, {{Op::Add, {0, 1}}}};
    const std::string add_code = emit_autograd_launcher(pure_add, "padd");
    assert(!add_code.contains("def _bwd_kernel_padd("));
    assert(!add_code.contains("ctx.save_for_backward("));
    assert(add_code.contains("dx0 = dy if need_0 else None"));
    assert(add_code.contains("dx1 = dy if need_1 else None"));

    // Fern-R erasure-combine: x0 + sigmoid(lam) * ht + sigmoid(g) * (a_t + y_ffn)
    // x0 is zero-copy identity (never saved/loaded/stored); a_t & y_ffn share ONE dx buffer!
    const KernelProgram erasure_full{
        KernelFamily::Pointwise,
        6,
        {
            {Op::Sigmoid, {1}},       // v6 = sigmoid(lam)
            {Op::Mul, {6, 2}},        // v7 = v6 * ht
            {Op::Add, {0, 7}},        // v8 = x0 + v7
            {Op::Sigmoid, {3}},       // v9 = sigmoid(g)
            {Op::Add, {4, 5}},        // v10 = a_t + y_ffn
            {Op::Mul, {9, 10}},       // v11 = v9 * v10
            {Op::Add, {8, 11}},       // v12 = v8 + v11
        }
    };
    const std::string er_code = emit_autograd_launcher(erasure_full, "er");
    assert(er_code.contains("dx0 = dy if need_0 else None"));
    assert(er_code.contains("need_grp_4: bool = need_4 or need_5"));
    assert(er_code.contains("dx4 = dx_buf_4 if need_4 else None"));
    assert(er_code.contains("dx5 = dx_buf_4 if need_5 else None"));
    assert(!er_code.contains("NEED_0"));
    assert(!er_code.contains("NEED_5"));
    assert(er_code.contains("ctx.save_for_backward(x1, x2, x3, x4, x5)"));

    // Rotary forward + backward autograd (both LAYOUT and RotaryAxes direct)
    const KernelProgram rope{
        KernelFamily::Pointwise,
        4,
        {
            {Op::Mul, {0, 2}},
            {Op::Mul, {1, 3}},
            {Op::Mul, {0, 3}},
            {Op::Mul, {1, 2}},
            {Op::Sub, {4, 5}},
            {Op::Add, {6, 7}},
        }
    };
    const std::string rope_prep = rotary_autograd_launcher(rope, "rp", false);
    assert(rope_prep.contains("def _fwd_rotary_rp("));
    assert(rope_prep.contains("def _bwd_rotary_rp("));
    assert(rope_prep.contains("class _RotaryAutograd_rp(torch.autograd.Function):"));
    assert(rope_prep.contains("s0 = x0 if (x2.requires_grad or x3.requires_grad) else None"));
    assert(rope_prep.contains("LOAD_0: tl.constexpr"));
    assert(!rope_prep.contains("atomic_add"));
    RotaryAxes axes{4, {{{{0, 0}, {1, 1}, {2, 2}, {3, 3}}, {{0, 0}, {1, 1}, {2, 2}, {3, 3}}, {{1, 1}, {3, 3}}, {{1, 1}, {3, 3}}}}};
    const std::string rope_direct = rotary_autograd_launcher(rope, "rd", true, axes);
    assert(rope_direct.contains("DIMS: tl.constexpr, STEPS: tl.constexpr"));
    assert(rope_direct.contains("ctx.dims = dims"));
    assert(!rope_direct.contains("_Layout"));

    const std::string rms_code = emit_autograd_launcher(rms_dyn, "rmsd", true);
    assert(rms_code.contains("SAVE_STATS: tl.constexpr"));
    assert(rms_code.contains("NEED_WEIGHT: tl.constexpr"));
    assert(rms_code.contains("partial_dw.sum(dim=0)"));
    assert(rms_code.contains("float(args[-1])"));
    assert(!rms_code.contains("atomic_add"));

    const std::string ln_code = emit_autograd_launcher(ln, "ln");
    assert(ln_code.contains("ctx.save_for_backward(x0, x1, mean, rstd)"));
    assert(ln_code.contains("partial_dw.sum(dim=0)"));
    assert(ln_code.contains("partial_db.sum(dim=0)"));
    assert(!ln_code.contains("atomic_add"));

    const std::string sm_code = emit_autograd_launcher(sm, "sm");
    assert(sm_code.contains("ctx.save_for_backward(out)"));
    assert(sm_code.contains("def _bwd_kernel_sm(out_ptr, dy_ptr, dx0,"));

    const std::string prep = triton_autograd(swiglu, "p", false, LaunchMode::Prepared);
    assert(prep.contains("@_triton_definitions.append"));
    assert(prep.contains("global _fwd_kernel_p, _bwd_kernel_p"));
    assert(prep.contains("return out, lambda values: _run_p(values, block, warps)"));

    LaunchDomain domain;
    domain.shapes = {{16, 64}};
    domain.autograd = true;
    const auto site = emit_site(swiglu, Backend::Triton, "fp32", "numerical", domain, "sg");
    assert(site.guard.supported);
    assert(site.source.contains("autograd=True"));
    assert(site.source.contains("class _Autograd_sg(torch.autograd.Function):"));
    const auto declined_cuda = emit_site(swiglu, Backend::Cuda, "fp32", "numerical", domain, "sg");
    assert(!declined_cuda.guard.supported);
    const auto declined_gemm = emit_site(gemm, Backend::Triton, "fp32", "numerical", domain, "mm");
    assert(!declined_gemm.guard.supported);
}

int
main() {
    library_product();
    activation_modes();
    normalized_suffix();
    graph_launchers();
    fixed_product();
    fixed_row_width();
    fixed_input_maps();
    output_order();
    triton_autograd_vjp();
    using namespace proofline::kernels;
    const KernelProgram pointwise{
        KernelFamily::Pointwise,
        1,
        {{Op::Constant, {}, 1.0}, {Op::Add, {0, 1}}, {Op::Relu, {2}}, {Op::Mul, {0, 3}}}
    };
    for (const auto backend : {Backend::Triton, Backend::Cuda}) {
        const auto result = emit_kernel(pointwise, backend, "fp32", "exact");
        assert(result.guard.supported);
        assert(result.source.contains("run = dispatch_region"));
        assert(result.source.contains(backend == Backend::Triton ? "@triton.jit" : "__global__"));
        assert(!result.source.contains("import proofline"));
        const KernelProgram softmax{KernelFamily::Softmax, 1, {}};
        assert(!emit_kernel(softmax, backend, "fp32", "exact").guard.supported);
        const std::vector<std::int64_t> shape{17, 127};
        const auto rows = emit_kernel(softmax, backend, "fp32", "algebraic", shape);
        assert(rows.guard.block == 128);
        assert(rows.guard.warps == (backend == Backend::Triton ? 1 : 4));
        assert(rows.source.contains(
            "static={(17,127,): (128, " + std::to_string(rows.guard.warps) + ")}"
        ));
    }
    const auto rejects = [](const KernelProgram& program) {
        try {
            (void)kernel_spec(program, Backend::Triton, "fp32", "numerical");
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    assert(rejects({KernelFamily::Pointwise, 1, {{Op::Neg, {1}}}}));
    assert(rejects({KernelFamily::Gemm, 2, {{Op::Relu, {1}}}}));
    assert(rejects({KernelFamily::Pointwise, 1, {{Op::Where, {0, 0, 0}}}}));
    assert(rejects({KernelFamily::Pointwise, 1, {{Op::Lt, {0, 0}}}}));

    // The gated product consumes both inputs inside the reduction loop;
    // its weight and bias start after the entire pointwise input tuple.
    const KernelProgram gate{KernelFamily::Pointwise, 2, {{Op::Silu, {0}}, {Op::Mul, {2, 1}}}};
    const KernelProgram affine{KernelFamily::Gemm, 3, {{Op::Relu, {0}}}, {}, true, true};
    const KernelProgram matrix{KernelFamily::Gemm, 2, {}};
    const auto linear = emit_tiled_gemm(affine, "gate", &gate);
    const auto loop = linear.find("for step in range");
    const auto compute = linear.find("v2 = (v0 * tl.sigmoid(v0))");
    const auto masked = linear.find("tl.where(valid, v3, 0.0)");
    assert(loop < compute && compute < masked && masked < linear.find("tl.dot("));
    assert(linear.contains("def _kernel_gate(x0, x1, x2, x3, out, m, n, k: tl.constexpr,"));
    assert(linear.contains("tl.load(x2 + col[None, :] * k + inner[:, None]"));
    assert(linear.contains("tl.load(x3 + col, mask=col < n"));
    const auto clamp = linear.find("tl.where(v0 <= 0.0");
    assert(clamp != linear.npos && linear.find("acc = acc + (") < clamp);
    assert(linear.contains("n: int = args[2].shape[0]"));
    assert(linear.contains("tl.store(out +"));
    assert(linear.find("tl.store(") == linear.rfind("tl.store("));
    const auto plain = emit_tiled_gemm(matrix, "plain", &gate);
    assert(plain.contains("num_stages=1,"));
    assert(plain.contains("def _kernel_plain(x0, x1, x2, out, m, n, k: tl.constexpr,"));
    assert(plain.contains("tl.load(x2 + inner[:, None] * n + col[None, :]"));
    assert(plain.contains("n: int = args[2].shape[1]"));
    const auto direct = emit_tiled_gemm(matrix, "direct");
    assert(direct.contains("num_stages=3,"));
    // A standalone program may receive the legacy 64-row output tile.
    // Its reduction panel must remain bounded for IEEE and producer GEMMs.
    assert(direct.contains("tl.cdiv(k, 32)"));
    assert(plain.contains("tl.cdiv(k, 16)"));

    assert(direct.contains("def _kernel_direct(x0, x1, out, m, n, k: tl.constexpr,"));
    assert(direct.contains("n: int = args[1].shape[1]"));
    const auto packed = emit_tiled_gemm(affine, "packed", &gate, true);
    assert(packed.contains("num_stages=1,"));
    assert(packed.contains("tl.cdiv(k, 16)"));
    assert(packed.contains("def _kernel_packed(x0, x1, x2, out, m, n, k: tl.constexpr,"));
    assert(packed.contains("k: int = args[0].shape[-1] // 2"));
    assert(packed.contains("m: int = args[0].numel() // args[0].shape[-1]"));
    assert(packed.contains("offsets = row[:, None] * 2 * k"));
    assert(packed.contains("tl.load(x0 + 1 * k + offsets"));
    assert(packed.contains("tl.load(x1 + col[None, :] * k + inner[:, None]"));
    const KernelProgram weighted{KernelFamily::RmsNorm, 2, {}, {}, false, true};
    const auto live = emit_dynamic_norm(weighted, "norm");
    assert(live.contains("epsilon: float = args[-1]"));
    assert(live.contains("[grid](*args[:-1], out, width, epsilon,"));
    assert(live.contains("weight = tl.load(x1"));
    LaunchDomain domain;
    domain.shapes = {{17, 127}};
    for (const auto backend : {Backend::Triton, Backend::Cuda}) {
        const auto binding = emit_binding(pointwise, backend, "fp32", "exact", domain, "a", "b");
        assert(binding.guard.supported);
        assert(binding.source.starts_with("dispatch_a = _Dispatch("));
        assert(binding.source.contains("'a', _launch_b,"));
        const auto site = emit_site(pointwise, backend, "fp32", "exact", domain, "a");
        const auto own = emit_binding(pointwise, backend, "fp32", "exact", domain, "a", "a");
        assert(site.source.ends_with("\n\n" + own.source));
        const auto launcher = emit_launcher(pointwise, backend, "a");
        if (backend == Backend::Triton) {
            assert(site.source.contains("@_triton_definitions.append"));
            assert(!site.source.contains("import triton"));
            assert(launcher.contains("import triton"));
            assert(kernel_preamble(backend).contains("def _load_triton()"));
        } else
            assert(site.source.starts_with(launcher));
    }
    const auto invalid = [](auto&& emit) {
        try {
            (void)emit();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    assert(invalid([&] { return emit_tiled_gemm(matrix, "invalid", &weighted); }));
    assert(invalid([&] { return emit_tiled_gemm(matrix, "x)", &gate); }));
    assert(invalid([&] { return emit_dynamic_norm(weighted, ""); }));
    assert(invalid([&] {
        return emit_dynamic_norm({KernelFamily::RmsNorm, 1, {}, 1e-5}, "fixed");
    }));
    assert(invalid([&] {
        return emit_binding(pointwise, Backend::Triton, "fp32", "exact", domain, "a", "b,a");
    }));
}
