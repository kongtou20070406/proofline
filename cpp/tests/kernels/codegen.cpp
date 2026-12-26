#include "proofline/kernels/emission.hpp"

#include <array>
#include <cassert>
#include <limits>
#include <stdexcept>

using namespace proofline::kernels;

namespace {
void
compare_dispatch(const KernelSpec& spec, const std::int64_t extent) {
    const std::array<std::int64_t, 2> shape{1, extent};
    const Guard fixed = plan_kernel(spec, shape);
    const Guard dynamic = plan_kernel(spec, {});
    assert(fixed.supported && dynamic.supported);
    for (const auto& [limit, block, warps] : dynamic.buckets) {
        if (extent <= limit) {
            assert(fixed.block == block && fixed.warps == warps);
            return;
        }
    }
    throw std::logic_error("missing dispatch bucket");
}
} // namespace

int
main() {
    const FxGemmLaunch default_tile{128, 128, 64, 4, 3};
    const FxGemmLaunch fallback = fx_gemm_launch(nullptr, 8, 64, 128, 255, default_tile, false);
    assert(fallback.m == 32 && fallback.n == 32 && fallback.k == 64);
    assert(fx_gemm_launch(nullptr, 8, 63, 128, 255, default_tile, true).n == 64);
    assert(fx_gemm_launch(nullptr, 8, 129, 128, 255, default_tile, true).n == 128);
    const FxGemmLaunch tiny{16, 16, 32, 8, 3};
    assert(fx_gemm_launch(nullptr, 16, 16, 128, 255, tiny, false).warps == 2);
    // FP8 scale ownership changes the output tile before warp allocation.
    const FxGemmLaunch wide{16, 128, 32, 8, 3};
    assert(fx_gemm_launch(nullptr, 16, 9, 128, 255, wide, true).warps == 2);
    for (const std::string backend : {"triton", "cuda"}) {
        KernelSpec expr{"pointwise", backend, "fp32", "exact", {"constant", "add", "relu", "mul"}};
        assert(plan_kernel(expr, {}).min_sm == 70);
        for (const int width :
             {1,
              16,
              31,
              32,
              63,
              64,
              65,
              511,
              512,
              513,
              1024,
              32768,
              static_cast<int>(Guard::max_elements)}) {
            compare_dispatch(expr, width);
            const Guard guard = plan_kernel(expr, std::array<std::int64_t, 1>{width});
            if (backend == "triton")
                assert((std::pair{guard.block, guard.warps} == fx_pointwise_launch(width)));
            else
                assert(guard.warps * 32 == guard.block);
        }
        assert(!plan_kernel(expr, std::array<std::int64_t, 2>{3, 0}).supported);
        assert(!plan_kernel(
                    expr,
                    std::array<std::int64_t, 2>{3, std::numeric_limits<std::int64_t>::max()}
        )
                    .supported);
        assert(!plan_kernel(expr, std::array<std::int64_t, 1>{Guard::max_elements + 1}).supported);
        KernelSpec scalar{
            "pointwise",
            backend,
            "fp16",
            "exact",
            {"constant", "add"},
            {65504., 0x1p-24, -0.5}
        };
        assert(plan_kernel(scalar, {}).supported);
        for (const double value : {0.1, 65536., 0x1p-25}) {
            scalar.constants = {value};
            assert(!plan_kernel(scalar, {}).supported);
        }
        scalar.dtype = "bf16";
        scalar.constants = {0x1p-133, 0x1p+127, 256.};
        assert(plan_kernel(scalar, {}).supported);
        scalar.constants.push_back(257.);
        assert(!plan_kernel(scalar, {}).supported);
        scalar.dtype = "fp32";
        assert(plan_kernel(scalar, {}).supported);
        expr.ops.push_back("sin");
        assert(!plan_kernel(expr, {}).supported);
        expr.semantics = "numerical";
        assert(plan_kernel(expr, {}).supported);
        expr.ops.push_back("unknown");
        assert(!plan_kernel(expr, {}).supported);
        const KernelSpec norm{"rmsnorm", backend, "bf16", "algebraic", {"add"}};
        assert(plan_kernel(norm, {}).min_sm == 80);
        for (const int width : {1, 16, 17, 255, 257, 1025, 4096, 4097, 8192})
            compare_dispatch(norm, width);
        assert(!plan_kernel(norm, std::array<std::int64_t, 1>{8193}).supported);
        assert(fx_reduction_launch(8193).first == 4096);
        KernelSpec product{"gemm", backend, "fp16", "exact", {}};
        assert(!plan_kernel(product, {}).supported);
        product.semantics = "algebraic";
        assert(plan_kernel(product, {}).warps == (backend == "cuda" ? 8 : 4));
        const Guard small = plan_kernel(product, std::array<std::int64_t, 2>{12, 96});
        assert(small.block == 16 && small.warps == (backend == "cuda" ? 4 : 2));
        assert(std::get<2>(plan_kernel(product, {}).buckets.front()) == small.warps);
        assert(plan_kernel(product, std::array<std::int64_t, 2>{32, 4}).block == 32);
        assert(
            plan_kernel(product, std::array<std::int64_t, 2>{1024, 1024}).block
            == (backend == "triton" ? 64 : 32)
        );
        assert(plan_kernel(product, std::array<std::int64_t, 3>{1, 16, 16}).block == 16);
        assert(plan_kernel(product, std::array<std::int64_t, 3>{2, 16, 16}).block == 32);
        const Guard vector = plan_kernel(product, std::array<std::int64_t, 1>{16});
        assert(vector.supported && vector.block == 16);

        const KernelProgram layer{
            KernelFamily::LayerNorm,
            4,
            {{Op::Add, {0, 1}}},
            1e-5,
            false,
            true,
            {},
            {3, 257},
            true
        };
        const auto device = parse_backend(backend);
        const auto named = kernel_spec(layer, device, "fp16", "numerical");
        const auto typed = [&](std::span<const std::int64_t> shape) {
            const Guard result = plan_kernel(layer, device, "fp16", "numerical", shape);
            const Guard wire = plan_kernel(named, shape);
            assert(result.supported == wire.supported && result.reason == wire.reason);
            assert(result.block == wire.block && result.warps == wire.warps);
            return result;
        };
        // A 3 x 257 feature suffix needs a 1024 lane tile. Last-axis-only
        // geometry would silently run three independent reductions.
        assert(typed({}).block == 1024);
        assert(typed(std::array<std::int64_t, 4>{2, 5, 3, 257}).block == 1024);
        assert(!typed(std::array<std::int64_t, 3>{2, 257, 3}).supported);
        assert(!typed(std::array<std::int64_t, 1>{771}).supported);
        assert(!plan_kernel(layer, device, "fp16", "exact", {}).supported);
    }
}
