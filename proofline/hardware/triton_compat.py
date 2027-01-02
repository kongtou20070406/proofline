"""Shared Triton 3.x CPU interpreter (`TRITON_INTERPRET=1`) compatibility patches.

Fixes two upstream Triton 3.x + NumPy 2.x interpreter crashes on pure CPU:
  1. NumPy 2.x `int(1-element ndarray)` raises `TypeError: only 0-dimensional arrays can be converted to Python scalars`
     inside `for kt in range(0, tl.cdiv(...))` loops.
  2. `tl.dot` on `bfloat16` tensors fails inside Triton's NumPy interpreter backend.

Zero overhead when `TRITON_INTERPRET` is unset or on real CUDA execution.
"""

from __future__ import annotations

import os


def patch_triton_cpu_interpreter() -> bool:
    """Idempotently patch `triton.runtime.interpreter` when `TRITON_INTERPRET=1`."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        return False
    try:
        import numpy as _np
        import triton.language as _tl
        import triton.runtime.interpreter as _ti
    except Exception:
        return False

    if getattr(_ti, "_proofline_cpu_compat_patched", False):
        return True

    try:
        _orig_dot = _ti.InterpreterBuilder.create_dot

        def _patched_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
            if a.dtype.is_bf16() or b.dtype.is_bf16():
                ad = (
                    _ti._convert_float(a.data, a.dtype, _tl.float32, None).view(_np.float32)
                    if a.dtype.is_bf16()
                    else a.data.astype(_np.float32)
                )
                bd = (
                    _ti._convert_float(b.data, b.dtype, _tl.float32, None).view(_np.float32)
                    if b.dtype.is_bf16()
                    else b.data.astype(_np.float32)
                )
                out_arr = _np.matmul(ad, bd)
                if d is not None:
                    dd = (
                        _ti._convert_float(d.data, d.dtype, _tl.float32, None).view(_np.float32)
                        if d.dtype.is_bf16()
                        else d.data.astype(_np.float32)
                    )
                    out_arr = out_arr + dd
                    if d.dtype.is_bf16():
                        out_bf = _ti._convert_float(out_arr.astype(_np.float32), _tl.float32, _tl.bfloat16, None)
                        return _ti.TensorHandle(out_bf, _tl.bfloat16)
                    return _ti.TensorHandle(out_arr.astype(d.data.dtype), d.dtype.scalar)
                return _ti.TensorHandle(out_arr.astype(_np.float32), _tl.float32)
            return _orig_dot(self, a, b, d, input_precision, max_num_imprecise_acc)

        _ti.InterpreterBuilder.create_dot = _patched_dot
    except Exception:
        pass

    try:
        if hasattr(_ti, "_patch_lang_tensor"):
            _orig_plt = _ti._patch_lang_tensor

            def _patched_plt(tensor, scope):
                _orig_plt(tensor, scope)
                scope.set_attr(
                    tensor,
                    "__index__",
                    lambda self: int(self.handle.data.item()) if hasattr(self.handle, "data") else 0,
                )

            _ti._patch_lang_tensor = _patched_plt
    except Exception:
        pass

    _ti._proofline_cpu_compat_patched = True
    return True
