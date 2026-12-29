---
type: algorithm
status: partial
tags: [easyrobot, nn, layers, rnn]
workstream: W9
module: "[[nn]]"
summary: "one stateful time step per Forward; Backward is BPTT over the recorded steps (checked against float64 differences); FP32 only…"
source: [x/math/nn/layers/lstm.go, x/math/nn/layers/lstm_backward.go]
tests: [x/math/nn/layers/lstm_backward_test.go]
test_result: pass
complete: no
correct: yes
evidence: "TestLSTMBackwardGradients: every gradient of a sequence (inputs, initial state, all parameters) within 5e-6 relative of float64 central differences, Forward within 1e-5 of a float64 reference (2026-12-29); TestLSTMLearnsADelay: loss 0.19 -> 0.0005"
---
# LSTM layer (single step, stateful)

**What it does:** one LSTM time step per `Forward`. Keeps h and c inside the layer between calls. Gate order is i, f, g, o. `Backward` walks the recorded steps back (backpropagation through time).

**Where:** `x/math/nn/layers/lstm.go` (layer, `Forward`, state) and `lstm_backward.go` (step records, `Backward`, `StateGradient`, `SetBPTTSteps`).

**Inputs → outputs:** `x[in]` or `x[B,in]` → `h[hid]` or `h[B,hid]`. Params: `ParamLSTMWeightIH [4h,in]`, `ParamLSTMWeightHH [4h,h]`, `ParamLSTMBias [4h]` (types/parameter.go:23-27). No sequence input `[B,T,in]`; the caller loops over time. Kernels in [[tensor]]: `MatMulTransposed`, `Add`, `BroadcastTo`, `Slice`, `Sigmoid`, `Tanh`, `Multiply`, `Copy`.

## Training

```go
layer.ZeroGrad()                                  // once per sequence: gradients are added up over the steps
for t := 0; t < T; t++ { out[t], _ = layer.Forward(x[t]) }
for t := T - 1; t >= 0; t-- { dx[t], _ = layer.Backward(dLoss_dOut[t]) }   // newest step first, once per Forward
dh0, dc0 := layer.StateGradient()                 // gradient w.r.t. the state the sequence started from
```

- `Forward` copies what `Backward` needs (input, previous h and c, the four gate activations, tanh of the new c) into a ring of step records. The ring is made once: `SetBPTTSteps(n)` sets its length (`n = 0` keeps nothing), the default is one step for a layer that can learn and none otherwise. With a ring shorter than the sequence the oldest steps are overwritten, which is truncated BPTT: only the newest `n` steps can be walked back.
- `ResetState` and `SetState` forget the recorded steps.
- `Backward` returns the gradient w.r.t. the input of that step, adds the step's gradients to the three parameters (when the layer can learn), and keeps the gradient that flows back through h and c for the next, older step.
- Equations (i, f, o sigmoid; g tanh): `dc = dcNext + dh·o·(1-tanh²c)`, `da_i = dc·g·i(1-i)`, `da_f = dc·cPrev·f(1-f)`, `da_g = dc·i(1-g²)`, `da_o = dh·tanh c·o(1-o)`; `dW_ih += daᵀx`, `dW_hh += daᵀhPrev`, `db += Σ_batch da`, `dx = da·W_ih`, `dhNext = da·W_hh`, `dcNext = dc·f`.

## Completeness review

- Complete: no. No sequence-mode `Forward [B,T,in]`; FP32 only (the matrix products of `Forward` and `Backward` are float32).
- Tested: `lstm_backward_test.go`. Forward and every gradient of a sequence (unbatched and batched, 1 and several steps, hidden ≠ input) against an independent float64 LSTM; truncated windows; refusals; the allocation count of `Forward` with and without recording; a task that needs the state (output half the previous input) is learned by BPTT.
- Correct: yes for the tested cases. The earlier note that `Forward` read all gates from `gates[0:h]` no longer holds: `Forward` agrees with the float64 reference to 3e-8.

## Defects

- Batch-size and 1D/2D mode are frozen at `Init`. `Forward` checks hidden-state shape equality.
- `hasBias` is always true; there is no `UseBias` support.
- Bias is Xavier-initialised. PyTorch-style LSTMs typically use a uniform(±1/√h) init and often forget-gate bias = 1.
- `Backward` accumulates the parameter gradients (needed to add up the steps of a sequence), where `Dense.Backward` overwrites them; `learn.TrainStep` calls `ZeroGrad` before `Backward`, so it works with both.

## TODOs

- [ ] Sequence-mode Forward `[B,T,in]` → `[B,T,h]` — x/math/nn/layers/lstm.go #p3

## Embedded suitability

Many scratch tensors are preallocated in `Init`, and `Backward` and the step records add no allocation to `Forward`. FP32 only. No goroutines. Stateful layer: not reentrant.

## Links

- Module: [[nn]] · kernels: [[tensor]], [[mat-vec]] · related: [[sequential-model-and-backprop]], [[activation-layers]]
