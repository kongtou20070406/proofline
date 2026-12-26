# Specialize dynamic paths with Triton or CUDA

Original Python control flow selects the branch; a runtime predicate
inside the branch selects an implementation. A trace describes just
one path. Start with `proofline skill compile` for the export command.

Choose `--specialize` from the expected workload:

- `aot`: preselect tiles for known shapes and masked buckets for compatible
  new shapes. This generates source; a binary can still compile on first use.
- `jit`: run the reference until a shape reaches its admission threshold.
- `hybrid`: use preselected winners immediately and admit new hot shapes.
  Add `--no-dynamic` to restrict eligibility to selected shapes.

For a real shape mix, supply `--profile mix.json`. Example structure
with relative occurrence counts:

```json
{"shapes":[{"shape":[256,16],"weight":9},{"shape":[17,16],"weight":1}],
 "max_variants":4,"hot_threshold":4,"reuse":100}
```

Use the region's leading operand shape. Optional paired `reference_us` and
`kernel_us` belong to each shape; `dispatch_us` and `setup_us` are common
overheads. Use measurements from matching variants. A device calibration
profile goes to `--gpu` instead.

Inspect each site's `last` and `counts` under `dispatch`. Empty counts
mean the site was never reached. `static` selects a preplanned winner,
`cold` counts a miss, `admit` specializes and `hot` reuses. Every
`reference:...` result ran the original expression. Check the suffix:
`grad`, `layout`, `device` or `backend_unavailable`. For `execution_mode`,
inspect autocast, forward AD and active PyTorch overrides. Even an explicit
default device can install a function mode. Keep the requested semantics
when reporting how often the fast path actually ran.

Test a changed branch, new shape, noncontiguous input and a backward call.
Hotness requires repeated calls in **one process**. With Triton installed,
set `TRITON_INTERPRET=1` before import for supported FP32, FP16 and BF16 paths on CPU.
Look for `triton_interpreter:...`; GPU speed requires target-device timings.
