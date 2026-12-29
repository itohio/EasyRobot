package layers

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nn/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensorTypes "github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// lstmSeq describes one sequence for the gradient check: batch 0 is an unbatched layer ([in] inputs).
type lstmSeq struct {
	name                  string
	batch, steps, in, hid int
}

func (c lstmSeq) inShape() shape.Shape {
	if c.batch == 0 {
		return sh(c.in)
	}
	return sh(c.batch, c.in)
}

func (c lstmSeq) stateShape() shape.Shape {
	if c.batch == 0 {
		return sh(c.hid)
	}
	return sh(c.batch, c.hid)
}

func randomTensor(r *rand.Rand, dt tensorTypes.DataType, s shape.Shape, scale float64) tensorTypes.Tensor {
	x := tensor.New(dt, s)
	for i := 0; i < x.Size(); i++ {
		x.SetAt(scale*(2*r.Float64()-1), i)
	}
	return x
}

// refLSTM is an independent float64 LSTM, written from the equations alone: the sequence loss
// L = sum_t sum_i h_t[i] * g_t[i] from the given parameters, initial state and inputs. Matrices are row-major.
type refLSTM struct {
	batch, in, hid int
	wih, whh, bias []float64 // [4*hid, in], [4*hid, hid], [4*hid]; gate order i, f, g, o
	h0, c0         []float64 // [batch, hid]
	xs, gs         [][]float64
}

// run returns the loss and the hidden state after every step.
func (m refLSTM) run() (float64, [][]float64) {
	sig := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	h, c := append([]float64(nil), m.h0...), append([]float64(nil), m.c0...)
	var loss float64
	outs := make([][]float64, len(m.xs))
	for t := range m.xs {
		next := make([]float64, len(h))
		for b := 0; b < m.batch; b++ {
			pre := make([]float64, 4*m.hid)
			for k := range pre {
				s := m.bias[k]
				for j := 0; j < m.in; j++ {
					s += m.wih[k*m.in+j] * m.xs[t][b*m.in+j]
				}
				for j := 0; j < m.hid; j++ {
					s += m.whh[k*m.hid+j] * h[b*m.hid+j]
				}
				pre[k] = s
			}
			for j := 0; j < m.hid; j++ {
				i, f, g, o := sig(pre[j]), sig(pre[m.hid+j]), math.Tanh(pre[2*m.hid+j]), sig(pre[3*m.hid+j])
				k := b*m.hid + j
				c[k] = f*c[k] + i*g
				next[k] = o * math.Tanh(c[k])
				loss += next[k] * m.gs[t][k]
			}
		}
		h, outs[t] = next, next
	}
	return loss, outs
}

func tensorValues(x tensorTypes.Tensor) []float64 {
	v := make([]float64, x.Size())
	for i := range v {
		v[i] = x.At(i)
	}
	return v
}

// TestLSTMBackwardGradients checks the gradients of a whole sequence. The layer is float32 (the matrix products of
// Forward are float32 only), so the reference is float64: central differences of the loss L = sum_t sum_i h_t[i] * g_t[i]
// of refLSTM, with random upstream gradients g_t, for every input x_t, the initial hidden and cell state and all three
// parameters, compared with what Backward and StateGradient return. The tolerance is relErr (gradcheck_test.go,
// |num-ana| / max(1e-6, |num|+|ana|)) <= 1e-3: the layer's float32 rounding is about 1e-6 relative, a thousand times
// less. The step is stepFor(FP64, w), the central-difference optimum for float64 (6e-6 times max(1, |w|)). The outputs
// of Forward are also compared with the float64 reference (absolute difference <= 1e-5).
//
// checkLayerGradients (gradcheck_test.go) cannot be used: its loss calls Forward again, which advances the state of a
// recurrent layer.
func TestLSTMBackwardGradients(t *testing.T) {
	defer deadline(t)()
	for _, c := range []lstmSeq{
		{"unbatched, 1 step", 0, 1, 3, 2},
		{"unbatched, 4 steps", 0, 4, 3, 2},
		{"batch 1, 3 steps, hidden > input", 1, 3, 2, 4},
		{"batch 3, 1 step", 3, 1, 3, 2},
		{"batch 3, 4 steps", 3, 4, 2, 3},
	} {
		c := c
		t.Run(c.name, func(t *testing.T) { checkLSTMSequence(t, c) })
	}
}

func checkLSTMSequence(t *testing.T, c lstmSeq) {
	t.Helper()
	const tol, forwardTol = 1e-3, 1e-5
	dt := tensor.DTFP32
	l, err := NewLSTM(c.in, c.hid, learnable(dt)...)
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Init(c.inShape()); err != nil {
		t.Fatal(err)
	}
	if err := l.SetBPTTSteps(c.steps); err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewSource(20261229))
	h0, c0 := randomTensor(r, dt, c.stateShape(), 0.5), randomTensor(r, dt, c.stateShape(), 0.5)
	xs := make([]tensorTypes.Tensor, c.steps)
	gs := make([]tensorTypes.Tensor, c.steps)
	ref := refLSTM{batch: max(c.batch, 1), in: c.in, hid: c.hid, h0: tensorValues(h0), c0: tensorValues(c0)}
	for s := range xs {
		xs[s] = randomTensor(r, dt, c.inShape(), 1)
		gs[s] = randomTensor(r, dt, c.stateShape(), 1)
		ref.xs = append(ref.xs, tensorValues(xs[s]))
		ref.gs = append(ref.gs, tensorValues(gs[s]))
	}
	wih, _ := l.Parameter(types.ParamLSTMWeightIH)
	whh, _ := l.Parameter(types.ParamLSTMWeightHH)
	bias, _ := l.Parameter(types.ParamLSTMBias)
	ref.wih, ref.whh, ref.bias = tensorValues(wih.Data), tensorValues(whh.Data), tensorValues(bias.Data)

	// The layer's Forward against the reference.
	if err := l.SetState(h0, c0); err != nil {
		t.Fatal(err)
	}
	_, refOuts := ref.run()
	for s := range xs {
		out, err := l.Forward(xs[s])
		if err != nil {
			t.Fatal(err)
		}
		for i, want := range refOuts[s] {
			if d := math.Abs(out.At(i) - want); d > forwardTol {
				t.Fatalf("Forward step %d output %d = %.8g, float64 reference %.8g", s, i, out.At(i), want)
			}
		}
	}

	// The analytic gradients: the same sequence again from the same state, then walked back.
	l.ZeroGrad()
	if err := l.SetState(h0, c0); err != nil {
		t.Fatal(err)
	}
	for s := range xs {
		if _, err := l.Forward(xs[s]); err != nil {
			t.Fatal(err)
		}
	}
	dx := make([][]float64, c.steps)
	for s := c.steps - 1; s >= 0; s-- {
		g, err := l.Backward(gs[s])
		if err != nil {
			t.Fatalf("Backward of step %d: %v", s, err)
		}
		if !g.Shape().Equal(c.inShape()) {
			t.Fatalf("input gradient of step %d has shape %v, want %v", s, g.Shape(), c.inShape())
		}
		dx[s] = tensorValues(g)
	}
	if _, err := l.Backward(gs[0]); err == nil {
		t.Fatalf("a Backward after all %d steps were walked back did not fail", c.steps)
	}
	dh0, dc0 := l.StateGradient()
	if !dh0.Shape().Equal(c.stateShape()) || !dc0.Shape().Equal(c.stateShape()) {
		t.Fatalf("StateGradient shapes %v, %v, want %v", dh0.Shape(), dc0.Shape(), c.stateShape())
	}
	grad := func(idx types.ParamIndex) []float64 {
		p, _ := l.Parameter(idx)
		if tensor.IsNil(p.Grad) {
			t.Fatalf("parameter %d has no gradient after Backward", idx)
		}
		return tensorValues(p.Grad)
	}

	type target struct {
		name  string
		value []float64 // the reference's copy of the value, perturbed in place
		ana   []float64
	}
	targets := []target{
		{"weight_ih", ref.wih, grad(types.ParamLSTMWeightIH)},
		{"weight_hh", ref.whh, grad(types.ParamLSTMWeightHH)},
		{"bias", ref.bias, grad(types.ParamLSTMBias)},
		{"initial hidden state", ref.h0, tensorValues(dh0)},
		{"initial cell state", ref.c0, tensorValues(dc0)},
	}
	for s := range xs {
		targets = append(targets, target{fmt.Sprintf("input of step %d", s), ref.xs[s], dx[s]})
	}
	worst, entries := 0.0, 0
	for _, tg := range targets {
		var group float64
		for i, ana := range tg.ana {
			w := tg.value[i]
			h := stepFor(tensor.DTFP64, w)
			tg.value[i] = w + h
			lp, _ := ref.run()
			tg.value[i] = w - h
			lm, _ := ref.run()
			tg.value[i] = w
			num := (lp - lm) / (2 * h)
			e := relErr(num, ana)
			group = math.Max(group, e)
			entries++
			if e > tol {
				t.Errorf("%s[%d]: analytic %.8g numeric %.8g (relative error %.3g, tolerance %.3g)", tg.name, i, ana, num, e, tol)
			}
		}
		worst = math.Max(worst, group)
	}
	t.Logf("%d gradient entries, worst relative error %.3g (tolerance %.3g)", entries, worst, tol)
}

// TestLSTMBackwardDefaultWindow: a layer that can learn keeps one step by default, so after several Forward calls one
// Backward gives the truncated gradient: that of the last step alone, started from the state the earlier steps left, which
// counts as a constant. It is checked as in TestLSTMBackwardGradients, against central differences of the float64
// reference run for that one step from that state, for the parameters, the input and the state, and a second Backward fails.
func TestLSTMBackwardDefaultWindow(t *testing.T) {
	defer deadline(t)()
	const tol = 1e-3
	c := lstmSeq{"", 2, 3, 3, 4}
	dt := tensor.DTFP32
	l, err := NewLSTM(c.in, c.hid, learnable(dt)...)
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Init(c.inShape()); err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewSource(77))
	xs := make([]tensorTypes.Tensor, c.steps)
	for s := range xs {
		xs[s] = randomTensor(r, dt, c.inShape(), 1)
	}
	g := randomTensor(r, dt, c.stateShape(), 1)
	l.ZeroGrad()
	for s := 0; s < c.steps-1; s++ {
		if _, err := l.Forward(xs[s]); err != nil {
			t.Fatal(err)
		}
	}
	h0, c0 := l.GetState() // the state the last step starts from
	last := xs[c.steps-1]
	if _, err := l.Forward(last); err != nil {
		t.Fatal(err)
	}
	dx, err := l.Backward(g)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := l.Backward(g); err == nil {
		t.Fatal("a second Backward did not fail: the default window is one step")
	}
	dh0, dc0 := l.StateGradient()

	wih, _ := l.Parameter(types.ParamLSTMWeightIH)
	whh, _ := l.Parameter(types.ParamLSTMWeightHH)
	bias, _ := l.Parameter(types.ParamLSTMBias)
	ref := refLSTM{batch: c.batch, in: c.in, hid: c.hid, h0: tensorValues(h0), c0: tensorValues(c0),
		xs: [][]float64{tensorValues(last)}, gs: [][]float64{tensorValues(g)},
		wih: tensorValues(wih.Data), whh: tensorValues(whh.Data), bias: tensorValues(bias.Data)}
	grad := func(idx types.ParamIndex) []float64 {
		p, _ := l.Parameter(idx)
		return tensorValues(p.Grad)
	}
	for _, tg := range []struct {
		name  string
		value []float64
		ana   []float64
	}{
		{"weight_ih", ref.wih, grad(types.ParamLSTMWeightIH)},
		{"weight_hh", ref.whh, grad(types.ParamLSTMWeightHH)},
		{"bias", ref.bias, grad(types.ParamLSTMBias)},
		{"state before the step, hidden", ref.h0, tensorValues(dh0)},
		{"state before the step, cell", ref.c0, tensorValues(dc0)},
		{"input of the step", ref.xs[0], tensorValues(dx)},
	} {
		for i, ana := range tg.ana {
			w := tg.value[i]
			h := stepFor(tensor.DTFP64, w)
			tg.value[i] = w + h
			lp, _ := ref.run()
			tg.value[i] = w - h
			lm, _ := ref.run()
			tg.value[i] = w
			if e := relErr((lp-lm)/(2*h), ana); e > tol {
				t.Errorf("%s[%d]: analytic %.8g numeric %.8g (relative error %.3g)", tg.name, i, ana, (lp-lm)/(2*h), e)
			}
		}
	}
}

// TestLSTMBackwardTruncated: a ring of 2 steps lets the newest two steps be walked back and no more. The input gradient of
// a step depends only on the later steps, so for those two it equals the one of the full walk.
func TestLSTMBackwardTruncated(t *testing.T) {
	defer deadline(t)()
	c := lstmSeq{"", 2, 4, 3, 2}
	dt := tensor.DTFP32
	r := rand.New(rand.NewSource(5))
	xs := make([]tensorTypes.Tensor, c.steps)
	gs := make([]tensorTypes.Tensor, c.steps)
	for s := range xs {
		xs[s] = randomTensor(r, dt, c.inShape(), 1)
		gs[s] = randomTensor(r, dt, c.stateShape(), 1)
	}
	walk := func(window int) [][]float64 {
		l, err := NewLSTM(c.in, c.hid, learnable(dt)...)
		if err != nil {
			t.Fatal(err)
		}
		if err := l.Init(c.inShape()); err != nil {
			t.Fatal(err)
		}
		if err := l.SetBPTTSteps(window); err != nil {
			t.Fatal(err)
		}
		for s := range xs {
			if _, err := l.Forward(xs[s]); err != nil {
				t.Fatal(err)
			}
		}
		var dx [][]float64
		for s := c.steps - 1; s >= 0; s-- {
			g, err := l.Backward(gs[s])
			if err != nil {
				if len(dx) != window {
					t.Fatalf("window %d: Backward failed after %d steps: %v", window, len(dx), err)
				}
				return dx
			}
			v := make([]float64, g.Size())
			for i := range v {
				v[i] = g.At(i)
			}
			dx = append(dx, v)
		}
		if window < c.steps {
			t.Fatalf("window %d: all %d steps could be walked back", window, c.steps)
		}
		return dx
	}
	full, trunc := walk(c.steps), walk(2)
	if len(trunc) != 2 || len(full) != 4 {
		t.Fatalf("walked %d and %d steps, want 2 and 4", len(trunc), len(full))
	}
	for s := range trunc {
		for i := range trunc[s] {
			if trunc[s][i] != full[s][i] {
				t.Errorf("step %d from the end, input gradient %d: truncated %v, full %v", s, i, trunc[s][i], full[s][i])
			}
		}
	}
}

func TestLSTMBackwardRefusals(t *testing.T) {
	defer deadline(t)()
	mk := func(opts ...Option) *LSTM {
		l, err := NewLSTM(3, 2, opts...)
		if err != nil {
			t.Fatal(err)
		}
		if err := l.Init(sh(3)); err != nil {
			t.Fatal(err)
		}
		return l
	}
	x := tensor.New(tensor.DTFP32, sh(3))
	g := tensor.New(tensor.DTFP32, sh(2))
	for _, c := range []struct {
		name string
		l    *LSTM
		fwd  bool
		g    tensorTypes.Tensor
		want string
	}{
		{"before Forward", mk(WithCanLearn(true)), false, g, "no recorded step"},
		{"layer that cannot learn, no steps set", mk(WithCanLearn(false)), true, g, "no recorded step"},
		{"wrong gradient shape", mk(WithCanLearn(true)), true, tensor.New(tensor.DTFP32, sh(3)), "gradOutput shape"},
		{"empty gradient", mk(WithCanLearn(true)), true, nil, "empty gradOutput"},
	} {
		if c.fwd {
			if _, err := c.l.Forward(x); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := c.l.Backward(c.g); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: Backward = %v, want an error containing %q", c.name, err, c.want)
		}
	}
	off := mk(WithCanLearn(true))
	if err := off.SetBPTTSteps(0); err != nil {
		t.Fatal(err)
	}
	if _, err := off.Forward(x); err != nil {
		t.Fatal(err)
	}
	if _, err := off.Backward(g); err == nil {
		t.Error("Backward after SetBPTTSteps(0) did not fail")
	}
	if err := off.SetBPTTSteps(-1); err == nil {
		t.Error("SetBPTTSteps(-1) did not fail")
	}
}

// TestLSTMBackwardWithoutLearning: a layer that cannot learn still returns the input gradient when it is given steps
// (Layer.Backward: "if false, only the gradient w.r.t. the input"), and leaves its parameters' gradients alone.
func TestLSTMBackwardWithoutLearning(t *testing.T) {
	defer deadline(t)()
	l, err := NewLSTM(3, 2, WithCanLearn(false), WithDataType(tensor.DTFP32), WithRNG(rand.New(rand.NewSource(7))))
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Init(sh(3)); err != nil {
		t.Fatal(err)
	}
	if err := l.SetBPTTSteps(1); err != nil {
		t.Fatal(err)
	}
	x := randomTensor(rand.New(rand.NewSource(1)), tensor.DTFP32, sh(3), 1)
	if _, err := l.Forward(x); err != nil {
		t.Fatal(err)
	}
	g, err := l.Backward(randomTensor(rand.New(rand.NewSource(2)), tensor.DTFP32, sh(2), 1))
	if err != nil {
		t.Fatal(err)
	}
	var norm float64
	for i := 0; i < g.Size(); i++ {
		norm += math.Abs(g.At(i))
	}
	if norm == 0 {
		t.Error("input gradient is all zero")
	}
	for idx, p := range l.Parameters() {
		if tensor.IsNil(p.Grad) {
			continue
		}
		for i := 0; i < p.Grad.Size(); i++ {
			if p.Grad.At(i) != 0 {
				t.Fatalf("parameter %d got a gradient although the layer cannot learn", idx)
			}
		}
	}
}

// backwardFixture is a layer that keeps steps, an input and an upstream gradient for it.
func backwardFixture(t *testing.T, in shape.Shape) (*LSTM, tensorTypes.Tensor, tensorTypes.Tensor) {
	l, err := NewLSTM(3, 5, WithCanLearn(true), WithRNG(rand.New(rand.NewSource(7))))
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Init(in); err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewSource(3))
	return l, randomTensor(r, tensor.DTFP32, in, 1), randomTensor(r, tensor.DTFP32, l.Output().Shape(), 1)
}

// TestLSTMRecordingKeepsForward: keeping steps for Backward changes neither the output of Forward (bit for bit) nor
// the number of allocations of a Forward call. It also logs what a Backward call allocates.
func TestLSTMRecordingKeepsForward(t *testing.T) {
	defer deadline(t)()
	for _, in := range []shape.Shape{sh(3), sh(4, 3)} {
		in := in
		t.Run(fmt.Sprint([]int(in)), func(t *testing.T) {
			run := func(steps int) (outs []uint64, allocs float64) {
				l, err := NewLSTM(3, 5, WithCanLearn(true), WithRNG(rand.New(rand.NewSource(7))))
				if err != nil {
					t.Fatal(err)
				}
				if err := l.Init(in); err != nil {
					t.Fatal(err)
				}
				if err := l.SetBPTTSteps(steps); err != nil {
					t.Fatal(err)
				}
				r := rand.New(rand.NewSource(3))
				for s := 0; s < 6; s++ {
					out, err := l.Forward(randomTensor(r, tensor.DTFP32, in, 1))
					if err != nil {
						t.Fatal(err)
					}
					for i := 0; i < out.Size(); i++ {
						outs = append(outs, math.Float64bits(out.At(i)))
					}
				}
				x := randomTensor(r, tensor.DTFP32, in, 1)
				allocs = testing.AllocsPerRun(20, func() { _, _ = l.Forward(x) })
				return outs, allocs
			}
			offOut, offAllocs := run(0)
			onOut, onAllocs := run(4)
			for i := range offOut {
				if offOut[i] != onOut[i] {
					t.Fatalf("output %d differs when steps are kept", i)
				}
			}
			if onAllocs != offAllocs {
				t.Errorf("Forward allocates %v times with steps kept, %v without", onAllocs, offAllocs)
			}
			t.Logf("Forward allocations per call: %v with steps kept, %v without", onAllocs, offAllocs)
			l, x, g := backwardFixture(t, in)
			if _, err := l.Forward(x); err != nil {
				t.Fatal(err)
			}
			if _, err := l.Backward(g); err != nil { // the first call allocates the parameter gradients
				t.Fatal(err)
			}
			fwd := testing.AllocsPerRun(20, func() { _, _ = l.Forward(x) })
			both := testing.AllocsPerRun(20, func() {
				_, _ = l.Forward(x)
				_, _ = l.Backward(g)
			})
			t.Logf("one Backward call allocates %v times (a Forward %v)", both-fwd, fwd)
		})
	}
}

// TestLSTMLearnsADelay trains an LSTM by BPTT on a task that needs the state: output x[t-1] / 2 for inputs x[t] = +-1.
// A layer without memory predicts 0, the loss of which is 0.25 per output.
func TestLSTMLearnsADelay(t *testing.T) {
	defer deadline(t)()
	const steps, batch, hidden = 6, 4, 6
	dt := tensor.DTFP32
	l, err := NewLSTM(1, hidden, WithCanLearn(true), WithDataType(dt), WithRNG(rand.New(rand.NewSource(11))))
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Init(sh(batch, 1)); err != nil {
		t.Fatal(err)
	}
	if err := l.SetBPTTSteps(steps); err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewSource(13))
	zero := tensor.New(dt, sh(batch, hidden))
	epoch := func(train bool, lr float64) float64 {
		xs := make([]tensorTypes.Tensor, steps)
		for s := range xs {
			xs[s] = tensor.New(dt, sh(batch, 1))
			for b := 0; b < batch; b++ {
				xs[s].SetAt(float64(1-2*r.Intn(2)), b, 0)
			}
		}
		if err := l.SetState(zero, zero); err != nil {
			t.Fatal(err)
		}
		l.ZeroGrad()
		grads := make([]tensorTypes.Tensor, steps)
		var loss float64
		for s := range xs {
			out, err := l.Forward(xs[s])
			if err != nil {
				t.Fatal(err)
			}
			grads[s] = tensor.New(dt, sh(batch, hidden))
			for b := 0; b < batch; b++ {
				want := 0.0
				if s > 0 {
					want = 0.5 * xs[s-1].At(b, 0)
				}
				d := out.At(b, 0) - want
				loss += d * d / float64(steps*batch)
				grads[s].SetAt(2*d/float64(steps*batch), b, 0)
			}
		}
		if !train {
			return loss
		}
		for s := steps - 1; s >= 0; s-- {
			if _, err := l.Backward(grads[s]); err != nil {
				t.Fatal(err)
			}
		}
		for _, p := range l.Parameters() {
			for i := 0; i < p.Data.Size(); i++ {
				p.Data.SetAt(p.Data.At(i)-lr*p.Grad.At(i), i)
			}
		}
		return loss
	}
	var first, last float64
	for e := 0; e < 600; e++ {
		loss := epoch(true, 0.5)
		if e == 0 {
			first = loss
		}
		last = loss
		if e%100 == 0 {
			t.Logf("epoch %d: loss %.4f", e, loss)
		}
	}
	t.Logf("loss %.4f -> %.4f", first, last)
	if last > 0.3*first {
		t.Errorf("loss went from %.4f to %.4f, want it below 30%% of the start", first, last)
	}
}

// TestLSTMSecondSequenceWithoutReset is the ordinary training loop: Forward and Backward over one sequence, ZeroGrad,
// then the next sequence on the same layer without ResetState or SetState. The second sequence must give the same input
// and parameter gradients as on a layer that never walked the first one back (so no gradient is carried over from the
// first sequence's backward pass into the second one).
func TestLSTMSecondSequenceWithoutReset(t *testing.T) {
	defer deadline(t)()
	const steps, in, hid = 3, 2, 3
	mk := func() *LSTM {
		l, err := NewLSTM(in, hid, learnable(tensor.DTFP32)...)
		if err != nil {
			t.Fatal(err)
		}
		if err := l.Init(sh(in)); err != nil {
			t.Fatal(err)
		}
		if err := l.SetBPTTSteps(steps); err != nil {
			t.Fatal(err)
		}
		return l
	}
	r := rand.New(rand.NewSource(3))
	var x1, x2, g1, g2 [steps]tensorTypes.Tensor
	for s := 0; s < steps; s++ {
		x1[s] = randomTensor(r, tensor.DTFP32, sh(in), 1)
		x2[s] = randomTensor(r, tensor.DTFP32, sh(in), 1)
		g1[s] = randomTensor(r, tensor.DTFP32, sh(hid), 1)
		g2[s] = randomTensor(r, tensor.DTFP32, sh(hid), 1)
	}
	walked, skipped := mk(), mk()
	for s := 0; s < steps; s++ {
		for _, l := range []*LSTM{walked, skipped} {
			if _, err := l.Forward(x1[s]); err != nil {
				t.Fatal(err)
			}
		}
	}
	for s := steps - 1; s >= 0; s-- { // only one of the two layers walks the first sequence back
		if _, err := walked.Backward(g1[s]); err != nil {
			t.Fatal(err)
		}
	}
	walked.ZeroGrad()
	skipped.ZeroGrad()
	for s := 0; s < steps; s++ {
		for _, l := range []*LSTM{walked, skipped} {
			if _, err := l.Forward(x2[s]); err != nil {
				t.Fatal(err)
			}
		}
	}
	for s := steps - 1; s >= 0; s-- {
		a, err := walked.Backward(g2[s])
		if err != nil {
			t.Fatal(err)
		}
		b, err := skipped.Backward(g2[s])
		if err != nil {
			t.Fatal(err)
		}
		va, vb := tensorValues(a), tensorValues(b)
		for i := range va {
			if d := math.Abs(va[i] - vb[i]); d > 1e-6 {
				t.Errorf("input gradient of step %d [%d]: %g after a walked first sequence, %g without (diff %g)", s, i, va[i], vb[i], d)
			}
		}
	}
	for _, idx := range []types.ParamIndex{types.ParamLSTMWeightIH, types.ParamLSTMWeightHH, types.ParamLSTMBias} {
		pa, _ := walked.Parameter(idx)
		pb, _ := skipped.Parameter(idx)
		va, vb := tensorValues(pa.Grad), tensorValues(pb.Grad)
		for i := range va {
			if d := math.Abs(va[i] - vb[i]); d > 1e-6 {
				t.Errorf("parameter %v gradient [%d]: %g after a walked first sequence, %g without (diff %g)", idx, i, va[i], vb[i], d)
			}
		}
	}
}

// TestLSTMStateChangeForgetsTheSteps: SetState and ResetState change the state the recorded steps started from, so the
// gradient through them would be wrong; they forget the steps and Backward then fails instead of returning it.
func TestLSTMStateChangeForgetsTheSteps(t *testing.T) {
	defer deadline(t)()
	for _, c := range []struct {
		name   string
		change func(l *LSTM) error
	}{
		{"SetState", func(l *LSTM) error {
			h, cell := l.GetState()
			return l.SetState(h, cell)
		}},
		{"ResetState", func(l *LSTM) error { l.ResetState(); return nil }},
	} {
		l, x, g := backwardFixture(t, sh(3))
		if err := l.SetBPTTSteps(2); err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 2; i++ {
			if _, err := l.Forward(x); err != nil {
				t.Fatal(err)
			}
		}
		if err := c.change(l); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if _, err := l.Backward(g); err == nil || !strings.Contains(err.Error(), "no recorded step") {
			t.Errorf("%s: Backward after it = %v, want an error containing \"no recorded step\"", c.name, err)
		}
	}
}
