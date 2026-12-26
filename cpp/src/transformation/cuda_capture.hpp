#pragma once

#include "proofline/transformation/deployment.hpp"
#include "source_text.hpp"

namespace proofline::transformation::deploy::detail {

// Both persistent forwards and request-scoped decoder graphs can outlive
// cuBLAS's per-stream workspace map. Inductor clears that map around its
// own captures (torch/_inductor/cudagraph_trees.py: clear_cublas_manager).
// Allocate the workspace *inside* the graph's private pool instead of
// recording a warm-up address that another client is free to retire.
inline Helper
capture_helper(const Context& context, std::size_t file) {
    constexpr std::string_view source = R"PY(
from contextlib import contextmanager as @P@contextmanager
from threading import Lock as @P@Lock

@P@capture_lock = @P@Lock()


@@P@contextmanager
def @P@capture(graph, pool=None):
    # The recording owns its BLAS scratch, even if Inductor later clears
    # the process workspace cache and releases the general allocator pool.
    with @P@capture_lock:
        clear = getattr(@P@torch._C, '_cuda_clearCublasWorkspaces', None)
        if clear is not None:
            clear()
        # A warm autocast weight belongs to the caller's autocast scope.
        # Record the cast in the private pool so the graph can outlive it.
        cache = @P@torch.is_autocast_cache_enabled()
        @P@torch.set_autocast_cache_enabled(False)
        try:
            graph.capture_begin(pool=pool, capture_error_mode='thread_local')
            try:
                yield
            finally:
                graph.capture_end()
        finally:
            @P@torch.set_autocast_cache_enabled(cache)
            if clear is not None:
                clear()
)PY";
    return {file, "cuda.capture", syntax::prefixed(source, context.prefix(file))};
}

} // namespace proofline::transformation::deploy::detail
