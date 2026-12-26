"""Standalone functions inserted selectively into Python source artifacts."""

from typing import Any as _pl_Any

import torch as _pl_torch

from proofline.compiler.specialization._dispatch import _pl_execution_mode, _pl_plain


def _pl_tensor(x: _pl_Any) -> bool:
    return (
        type(x) in (_pl_torch.Tensor, _pl_torch.nn.Parameter)
        and x.layout == _pl_torch.strided
        and not x.is_nested
    )


def _pl_cse_input(x: _pl_Any) -> bool:
    return (
        not _pl_execution_mode()
        and _pl_tensor(x)
        and not (_pl_torch.is_grad_enabled() and x.requires_grad)
    )


def _pl_chain(shapes: tuple[tuple[int, int], ...], *operands: _pl_Any) -> bool:
    return not _pl_execution_mode() and all(
        _pl_tensor(value)
        and value.is_floating_point()
        and value.shape == shape
        and value.dtype == operands[0].dtype
        and value.device == operands[0].device
        for shape, value in zip(shapes, operands)
    )


def _pl_can_pack(
    x: _pl_Any, shape: tuple[int, ...], widths: tuple[int, ...], *layers: _pl_Any
) -> bool:
    return (
        not _pl_execution_mode()
        and _pl_tensor(x)
        and x.shape == shape
        and x.is_floating_point()
        and all(
            _pl_plain(layer, _pl_torch.nn.Linear)
            and _pl_tensor(layer.weight)
            and layer.weight.shape == (width, x.shape[-1])
            and layer.weight.dtype == x.dtype
            and layer.weight.device == x.device
            and (
                layer.bias is None
                or (
                    _pl_tensor(layer.bias)
                    and layer.bias.dtype == x.dtype
                    and layer.bias.device == x.device
                    and layer.bias.shape == (width,)
                )
            )
            for width, layer in zip(widths, layers)
        )
    )


def _pl_project(
    x: _pl_torch.Tensor, layers: tuple[_pl_torch.nn.Linear, ...], copy_outputs: bool
) -> tuple[_pl_torch.Tensor, ...]:
    # The checkpoint's parameters remain the sole source of truth. Cat also
    # routes gradients to the original optimizer slots, including tied weights.
    weight: _pl_torch.Tensor = _pl_torch.cat([layer.weight for layer in layers])
    widths: list[int] = [layer.weight.shape[0] for layer in layers]
    bias: _pl_torch.Tensor | None = None
    if any(layer.bias is not None for layer in layers):
        bias = _pl_torch.cat(
            [
                layer.bias if layer.bias is not None else x.new_zeros(width)
                for layer, width in zip(layers, widths)
            ]
        )
    packed: _pl_torch.Tensor = _pl_torch.nn.functional.linear(x, weight, bias)
    outputs: tuple[_pl_torch.Tensor, ...] = _pl_torch.split(packed, widths, -1)
    if copy_outputs:
        return tuple(
            out.clone(memory_format=_pl_torch.contiguous_format) for out in outputs
        )
    return outputs


def _pl_can_fold(x: _pl_Any, layer: _pl_Any, norm: _pl_Any) -> bool:
    if _pl_execution_mode() or _pl_torch.is_grad_enabled() or not _pl_tensor(x):
        return False
    nn: _pl_Any = _pl_torch.nn
    dimensions: dict[type, tuple[type, int]] = {
        nn.Linear: (nn.BatchNorm1d, 2),
        nn.Conv1d: (nn.BatchNorm1d, 3),
        nn.Conv2d: (nn.BatchNorm2d, 4),
        nn.Conv3d: (nn.BatchNorm3d, 5),
    }
    if type(layer) not in dimensions:
        return False
    bn, rank = dimensions[type(layer)]
    return (
        _pl_plain(layer, type(layer))
        and _pl_plain(norm, bn)
        and not layer.training
        and not norm.training
        and norm.track_running_stats
        and x.ndim == rank
        and norm.running_mean is not None
        and norm.running_var is not None
        and layer.weight.shape[0] == norm.num_features
        and all(
            _pl_tensor(t) and t.dtype == x.dtype and t.device == x.device
            for t in (
                layer.weight,
                layer.bias,
                norm.running_mean,
                norm.running_var,
                norm.weight,
                norm.bias,
            )
            if t is not None
        )
    )


def _pl_fold(
    x: _pl_torch.Tensor,
    layer: _pl_torch.nn.Linear
    | _pl_torch.nn.Conv1d
    | _pl_torch.nn.Conv2d
    | _pl_torch.nn.Conv3d,
    norm: _pl_torch.nn.BatchNorm1d
    | _pl_torch.nn.BatchNorm2d
    | _pl_torch.nn.BatchNorm3d,
) -> _pl_torch.Tensor:
    # Fold the live affine transform, including state loaded after import.
    nn: _pl_Any = _pl_torch.nn
    weight, bias = nn.utils.fusion.fuse_conv_bn_weights(
        layer.weight,
        layer.bias,
        norm.running_mean,
        norm.running_var,
        norm.eps,
        norm.weight,
        norm.bias,
    )
    result: _pl_torch.Tensor
    if isinstance(layer, _pl_torch.nn.Linear):
        result = _pl_torch.nn.functional.linear(x, weight, bias)
    else:
        result = layer._conv_forward(x, weight, bias)
    return result


def _pl_attention_domain(q: _pl_Any, k: _pl_Any, v: _pl_Any) -> bool:
    return (
        not _pl_execution_mode()
        and all(_pl_tensor(t) and t.ndim >= 3 for t in (q, k, v))
        and q.is_floating_point()
        and q.dtype == k.dtype == v.dtype
        and q.device == k.device == v.device
        and q.shape[-1] > 0
        and q.shape[:-2] == k.shape[:-2] == v.shape[:-2]
        and q.shape[-1] == k.shape[-1]
        and k.shape[-2] == v.shape[-2]
        and hasattr(_pl_torch.nn.functional, "scaled_dot_product_attention")
    )


def _pl_can_chunk_ce(
    x: _pl_Any,
    head_or_weight: _pl_Any,
    targets: _pl_Any,
    is_module: bool,
    require_2d: bool = False,
    target_flattened: bool = True,
    target_used_view: bool = False,
) -> bool:
    if _pl_execution_mode() or not _pl_tensor(x) or not _pl_tensor(targets):
        return False
    if (
        x.dtype not in (_pl_torch.float16, _pl_torch.bfloat16, _pl_torch.float32)
        or x.ndim < 2
        or x.shape[-1] <= 0
        or targets.dtype != _pl_torch.long
    ):
        return False
    if targets.device != x.device:
        return False
    tokens: int = x.numel() // x.shape[-1]
    if tokens <= 0:
        return False
    if target_used_view and not targets.is_contiguous():
        return False
    if require_2d:
        # Unflattened F.cross_entropy treats dim=1 as class axis for >=3D tensors;
        # chunked last-dim CE is only semantically identical when logits are 2D (N, V).
        if x.ndim != 2 or targets.ndim != 1 or targets.shape[0] != x.shape[0]:
            return False
    else:
        if targets.numel() != tokens:
            return False
        if not target_flattened and targets.ndim != 1:
            return False
    if is_module:
        if not _pl_plain(head_or_weight, _pl_torch.nn.Linear):
            return False
        weight = head_or_weight.weight
        bias = head_or_weight.bias
    else:
        weight = head_or_weight
        bias = None
    if (
        not _pl_tensor(weight)
        or weight.ndim != 2
        or weight.shape[1] != x.shape[-1]
        or weight.dtype != x.dtype
        or weight.device != x.device
    ):
        return False
    return bias is None or (
        _pl_tensor(bias)
        and bias.ndim == 1
        and bias.shape[0] == weight.shape[0]
        and bias.dtype == x.dtype
        and bias.device == x.device
    )


def _pl_chunked_ce(
    x: _pl_torch.Tensor,
    head_or_weight: _pl_Any,
    targets: _pl_torch.Tensor,
    is_module: bool,
    ignore_index: int = -100,
    reduction: str = "mean",
    chunk_size: int = 1024,
) -> _pl_torch.Tensor:
    fn = getattr(_pl_chunked_ce, "_fn", None)
    if fn is None:

        class _ChunkedLinearCE(_pl_torch.autograd.Function):
            @staticmethod
            def forward(
                ctx: _pl_Any,
                h: _pl_torch.Tensor,
                weight: _pl_torch.Tensor,
                bias: _pl_torch.Tensor | None,
                t: _pl_torch.Tensor,
                ign: int,
                red: str,
                csize: int,
            ) -> _pl_torch.Tensor:
                h_2d = h.reshape(-1, h.shape[-1])
                t_1d = t.reshape(-1)
                n_tok: int = h_2d.shape[0]
                valid_count = (t_1d != ign).sum(dtype=_pl_torch.float32)
                loss_sum = h.new_zeros((), dtype=_pl_torch.float32)
                for start in range(0, n_tok, csize):
                    end = min(start + csize, n_tok)
                    logits_c = _pl_torch.nn.functional.linear(
                        h_2d[start:end], weight, bias
                    )
                    loss_sum = loss_sum + _pl_torch.nn.functional.cross_entropy(
                        logits_c, t_1d[start:end], ignore_index=ign, reduction="sum"
                    ).float()
                out = loss_sum / valid_count if red == "mean" else loss_sum
                ctx.save_for_backward(h, weight, bias, t, valid_count)
                ctx.ignore_index = ign
                ctx.reduction = red
                ctx.chunk_size = csize
                return out.to(h.dtype)

            @staticmethod
            def backward(
                ctx: _pl_Any, grad_out: _pl_torch.Tensor | None
            ) -> tuple[_pl_Any, ...]:
                need_h, need_w, need_b = (
                    ctx.needs_input_grad[0],
                    ctx.needs_input_grad[1],
                    ctx.needs_input_grad[2],
                )
                if grad_out is None or not (need_h or need_w or need_b):
                    return (None, None, None, None, None, None, None)
                h, weight, bias, t, valid_count = ctx.saved_tensors
                h_2d = h.reshape(-1, h.shape[-1])
                t_1d = t.reshape(-1)
                n_tok: int = h_2d.shape[0]
                scale = (
                    grad_out.float() / valid_count.clamp_min(1.0)
                    if ctx.reduction == "mean"
                    else grad_out.float()
                )
                csize: int = ctx.chunk_size
                ign: int = ctx.ignore_index
                higher_order: bool = _pl_torch.is_grad_enabled()
                if higher_order:
                    if n_tok == 0:
                        return (
                            _pl_torch.zeros_like(h) if need_h else None,
                            _pl_torch.zeros_like(weight) if need_w else None,
                            _pl_torch.zeros_like(bias) if (need_b and bias is not None) else None,
                            None,
                            None,
                            None,
                            None,
                        )
                    dh_chunks: list[_pl_torch.Tensor] = []
                    dw_acc: _pl_torch.Tensor | None = None
                    db_acc: _pl_torch.Tensor | None = None
                    vocab: int = weight.shape[0]
                    for start in range(0, n_tok, csize):
                        end = min(start + csize, n_tok)
                        hc = h_2d[start:end]
                        tc = t_1d[start:end]
                        valid_c = tc != ign
                        safe_tc = _pl_torch.where(valid_c, tc, 0)
                        logits_c = _pl_torch.nn.functional.linear(
                            hc, weight, bias
                        ).float()
                        oh = _pl_torch.nn.functional.one_hot(safe_tc, vocab).to(
                            _pl_torch.float32
                        )
                        dlogits = (_pl_torch.softmax(logits_c, dim=-1) - oh) * (
                            valid_c.to(_pl_torch.float32).unsqueeze(1) * scale
                        )
                        if need_b and bias is not None:
                            part_b = dlogits.sum(dim=0)
                            db_acc = part_b if db_acc is None else db_acc + part_b
                        dlogits_cast = dlogits.to(h.dtype)
                        if need_h:
                            dh_chunks.append(dlogits_cast @ weight)
                        if need_w:
                            part_w = (
                                dlogits_cast.t().float() @ hc.float()
                                if h.dtype in (_pl_torch.float16, _pl_torch.bfloat16)
                                else dlogits_cast.t() @ hc
                            )
                            dw_acc = part_w if dw_acc is None else dw_acc + part_w
                    dh = (
                        _pl_torch.cat(dh_chunks, dim=0).reshape(h.shape)
                        if need_h
                        else None
                    )
                    dw_out = dw_acc.to(weight.dtype) if dw_acc is not None else None
                    db_out = db_acc.to(bias.dtype) if db_acc is not None else None
                    return (dh, dw_out, db_out, None, None, None, None)

                dh_2d = _pl_torch.empty_like(h_2d) if need_h else None
                dw = (
                    _pl_torch.zeros_like(weight, dtype=_pl_torch.float32)
                    if need_w
                    else None
                )
                db = (
                    _pl_torch.zeros_like(bias, dtype=_pl_torch.float32)
                    if (need_b and bias is not None)
                    else None
                )
                is_fp16: bool = h.dtype == _pl_torch.float16
                is_bf16: bool = h.dtype == _pl_torch.bfloat16
                scale_d: _pl_torch.Tensor = scale.to(h.dtype)
                use_mm_fp32_out: bool = (is_fp16 or is_bf16) and h.is_cuda
                for start in range(0, n_tok, csize):
                    end = min(start + csize, n_tok)
                    hc = h_2d[start:end]
                    tc = t_1d[start:end]
                    valid_c = tc != ign
                    safe_tc = _pl_torch.where(valid_c, tc, 0)
                    logits_c = _pl_torch.nn.functional.linear(hc, weight, bias)
                    dlogits = _pl_torch.softmax(logits_c, dim=-1)
                    del logits_c
                    valid_f = valid_c.to(dlogits.dtype).unsqueeze(1)
                    dlogits.scatter_add_(1, safe_tc.unsqueeze(1), -valid_f)
                    if is_fp16:
                        # Keep FP16 dlogits unscaled in [-1, 1] and accumulate GEMMs into FP32
                        # (native CUDA mm(..., out_dtype=float32) or vocab-tiled FP32 fallback)
                        # to avoid FP16 GEMM overflow and cross-chunk rounding distortion.
                        dlogits.mul_(valid_f)
                        if db is not None:
                            db.add_(dlogits.sum(dim=0, dtype=_pl_torch.float32))
                        if dh_2d is not None:
                            dh_c: _pl_torch.Tensor | None = None
                            if use_mm_fp32_out:
                                try:
                                    dh_c = _pl_torch.mm(
                                        dlogits, weight, out_dtype=_pl_torch.float32
                                    )
                                except (TypeError, NotImplementedError, RuntimeError):
                                    use_mm_fp32_out = False
                            if dh_c is None:
                                dh_c = hc.new_zeros(
                                    (end - start, hc.shape[1]), dtype=_pl_torch.float32
                                )
                                vocab_n: int = weight.shape[0]
                                for v0 in range(0, vocab_n, 4096):
                                    v1 = min(v0 + 4096, vocab_n)
                                    dh_c.addmm_(
                                        dlogits[:, v0:v1].float(), weight[v0:v1].float()
                                    )
                            dh_2d[start:end] = dh_c.mul_(scale).to(_pl_torch.float16)
                        if dw is not None:
                            dw_c: _pl_torch.Tensor | None = None
                            if use_mm_fp32_out:
                                try:
                                    dw_c = _pl_torch.mm(
                                        dlogits.t(), hc, out_dtype=_pl_torch.float32
                                    )
                                except (TypeError, NotImplementedError, RuntimeError):
                                    use_mm_fp32_out = False
                            if dw_c is None:
                                dw_c = _pl_torch.mm(dlogits.t().float(), hc.float())
                            dw.add_(dw_c)
                    else:
                        # FP32 & BF16 have full 8-bit exponent (up to 3.4e38): pre-GEMM scaling
                        # matches eager log_softmax_backward without overflow on large mean batches.
                        # For BF16, accumulate dW directly from FP32-output GEMM so 7-bit mantissa
                        # rounding does not break cross-chunk cancellation.
                        dlogits.mul_(valid_f * scale_d)
                        if db is not None:
                            db.add_(dlogits.sum(dim=0, dtype=_pl_torch.float32))
                        if dh_2d is not None:
                            dh_2d[start:end] = dlogits @ weight
                        if dw is not None:
                            if is_bf16:
                                dw_b: _pl_torch.Tensor | None = None
                                if use_mm_fp32_out:
                                    try:
                                        dw_b = _pl_torch.mm(
                                            dlogits.t(), hc, out_dtype=_pl_torch.float32
                                        )
                                    except (TypeError, NotImplementedError, RuntimeError):
                                        use_mm_fp32_out = False
                                if dw_b is None:
                                    dw_b = _pl_torch.mm(dlogits.t().float(), hc.float())
                                dw.add_(dw_b)
                            else:
                                dw.add_(dlogits.t() @ hc)
                    del dlogits
                dh = dh_2d.reshape(h.shape) if dh_2d is not None else None
                if is_fp16:
                    dw_out = dw.mul_(scale).to(weight.dtype) if dw is not None else None
                    db_out = db.mul_(scale).to(bias.dtype) if db is not None else None
                else:
                    dw_out = dw.to(weight.dtype) if dw is not None else None
                    db_out = db.to(bias.dtype) if db is not None else None
                return (dh, dw_out, db_out, None, None, None, None)

        fn = _ChunkedLinearCE
        _pl_chunked_ce._fn = fn  # type: ignore[attr-defined]
    if is_module:
        weight = head_or_weight.weight
        bias = head_or_weight.bias
    else:
        weight = head_or_weight
        bias = None
    return fn.apply(x, weight, bias, targets, ignore_index, reduction, chunk_size)
