---
type: algorithm
status: tested
tags: [easyrobot, nn, tensor, softmax]
workstream: [W9]
module: "[[tensor]]"
summary: "correct for any rank and dim (outer x dim x inner), contiguous and views; no LogSoftmax"
source: [x/math/tensor/eager/activations.go, x/math/primitive/fp32/activations.go]
tests: [x/math/tensor/eager/activations_test.go, x/math/tensor/eager/softmax_rank_test.go]
test_result: pass
complete: no
correct: yes
evidence: "go test -count=1 ./x/... (2026-11-09) → TestSoftmax pass (values); probe (2026-11-09): Softmax1DGrad vs numeric 3.5e-6; rank-3 input panicked until 2026-12-25 (ER-READ-CODE-39: 110 of 110 rank 3 and 4 calls panicked, none was wrong); TestSoftmaxAnyRankAnyDim and TestSoftmaxGradAnyRankAnyDim now compare ranks 1 to 4, every dim, with a float64 reference (limit 1e-6)"
---
# Softmax and SoftmaxGrad

**What it does:** Numerically stable softmax along one dimension (subtract the max, exp, normalise) and its vector-Jacobian product. Any rank.

**Where:**
- Eager `x/math/tensor/eager/activations.go`: `Softmax(dim, dst)` 330-391, `SoftmaxGrad(dst, gradOutput, dim)` 269-325.
- fp32 `x/math/primitive/fp32/activations.go`: `Softmax1D(src,dst,n)` 100-133, `Softmax2DRows` 137-170, `Softmax2DCols` 174-209, `Softmax1DGrad` 213-228, `Softmax2DRowsGrad` 232-251, `Softmax2DColsGrad` 255-276.
- Any rank: `fp32.SoftmaxAxis(dst, src, outer, n, inner)` and `fp32.SoftmaxAxisGrad`, called by eager `Softmax` and `SoftmaxGrad` for every rank (the `(outer, axis, inner)` decomposition of `x/math/tensor/eager/SOFTMAX_MULTIDIM_PLAN.md`, without its scratch buffer). Their results for rank 1 and 2 are bit-identical to `Softmax1D`, `Softmax2DRows`, `Softmax2DCols` and the `*Grad` kernels above, which nothing in the module calls any more.

**Inputs → outputs:**
- Rank 1: any dim 0.
- Rank 2:
  - `dim=0` normalises down each column; `Softmax2DRows` is a misleading name, but it is axis-0 semantics.
  - `dim=1` normalises each row; probe rows [1,2,3] gave [0.090 0.245 0.665].
- Rank ≥3: softmax along any dim, with or without dst, on contiguous tensors and on views (a strided operand or destination goes through a contiguous copy). It panicked with "only 1D and 2D tensors supported" until ER-READ-CODE-39.
- With nil dst it works in place on the receiver. Probe [1,2,1000] gave [0 0 1], so the max-subtraction keeps it stable.
- `SoftmaxGrad` uses `dx = y ⊙ (dy − Σ dy⊙y)` and takes the forward output as the receiver.
- There is no log-softmax and no masked or causal softmax. FP32 only.

## Completeness review

- Complete: no, for transformer use: there is no log-softmax, which cross-entropy needs for stability. Attention scores `[B,H,T,T]` and sequence logits `[B,T,V]` are softmaxed directly now (no reshape to 2D needed).
- Tested: `TestSoftmax` (activations_test.go:117-184) checks 1D and 2D values. There is no test of `SoftmaxGrad`. Pass (2026-11-09).
- Correct: yes, for rank ≤2 contiguous inputs. `Softmax1DGrad` vs central differences: maxAbsErr 3.5e-6 (probe p2). The rank-2 grads use the same formula per row or column (derivation). An empty row with sum 0 is left unnormalised (`if sum > 0`).
  - The eager path ignores offset and strides. In the dst path it copies with strides, but `Softmax1D` reads `t.Data()` raw (activations.go:367-369).

## Embedded suitability

- Float64 `math.Exp` per element (fp32/activations.go:121, 157, 196) is a soft-float double on ESP32.
- No allocations in the kernels.
- `Softmax2DRows` walks columns with stride `cols`, which is cache-hostile.
- No goroutines.

## TODOs

- [ ] Add LogSoftmax (and optionally a fused causal-mask softmax for decoder attention) — activations.go #p2
- [ ] Add a numerical-gradient test for SoftmaxGrad (1D, both 2D dims) — x/math/tensor/eager/activations_test.go #p2
- [ ] Use math32.Exp instead of float64 math.Exp — x/math/primitive/fp32/activations.go:121,157,196 #p2
- [ ] Honour offset/strides in eager Softmax — activations.go:346-387 #p1 #ER-020

## Links

- Module: [[tensor]]
- Related: [[activation-kernels]], [[tensor-matmul]], [[nn]]
