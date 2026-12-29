package layers

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/nn/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensorTypes "github.com/itohio/EasyRobot/x/math/tensor/types"
)

// Backpropagation through time for LSTM.
//
// Forward runs one time step and keeps the layer's state, so a sequence is a loop of Forward calls. To train, Forward
// copies what the backward pass needs into a ring of step records, and Backward walks that ring from the newest step to
// the oldest, one Backward call per Forward call:
//
//	layer.ZeroGrad()
//	for t := 0; t < T; t++ { out[t], _ = layer.Forward(x[t]) }
//	for t := T - 1; t >= 0; t-- { dx[t], _ = layer.Backward(dLoss_dOut[t]) }
//	dh0, dc0 := layer.StateGradient()
//
// Gate order is i, f, g, o. With i, f, o = sigmoid and g = tanh of the pre-activations, c = f*cPrev + i*g and
// h = o*tanh(c), one step goes backward as follows (dh is the gradient of the loss w.r.t. h of this step: the one
// given to Backward plus the one that came back from the next step):
//
//	dc    = dcNext + dh * o * (1 - tanh(c)^2)
//	da_i  = dc * g * i * (1 - i)            da_f = dc * cPrev * f * (1 - f)
//	da_g  = dc * i * (1 - g^2)              da_o = dh * tanh(c) * o * (1 - o)
//	dW_ih += da^T x      dW_hh += da^T hPrev      db += sum over the batch of da
//	dx    = da W_ih      dhNext = da W_hh         dcNext = dc * f
//
// where da is the four da_* side by side, [batch, 4*hidden].

// lstmStep is what one Forward call leaves for Backward. Every tensor is [batch, size], also for an unbatched layer
// (batch 1), so that the matrix products of Backward need no reshaping.
type lstmStep struct {
	x, hPrev, cPrev tensorTypes.Tensor
	i, f, g, o      tensorTypes.Tensor // gate activations
	tanhC           tensorTypes.Tensor // tanh of the new cell state
}

// lstmTape is the ring of recorded steps and the scratch tensors Backward works in. The scratch is allocated in Init, the
// ring in Init and SetBPTTSteps (and in a Forward that finds the capacity changed by SetCanLearn); nothing in it is
// allocated per step.
type lstmTape struct {
	steps       []lstmStep
	head, count int // head is the slot the next step is written to; count the number of recorded steps

	dh, dcPrev     tensorTypes.Tensor // [batch, hidden] scratch
	dhNext, dcNext tensorTypes.Tensor // [batch, hidden]: gradient w.r.t. the state the step walked back last started from
	dgates         tensorTypes.Tensor // [batch, 4*hidden]
	dx             tensorTypes.Tensor // [batch, input]
	dWIH, dWHH     tensorTypes.Tensor // [4*hidden, input], [4*hidden, hidden] products added to the parameter gradients
}

// SetBPTTSteps sets how many Forward steps are kept for Backward, the length of the window that gradients flow back
// through. With n steps a sequence longer than n is trained with truncated BPTT: the oldest steps are overwritten, and
// only the newest n can be walked back. n = 0 keeps nothing, which saves the copies of an inference-only layer (Backward
// then fails). The default is one step when the layer CanLearn and none otherwise.
//
// Setting n discards the steps already recorded. It allocates the ring (once): keeping steps adds no allocation to
// Forward, and Backward allocates nothing. A negative n is an error. Float32 only, like the matrix products of Forward.
func (l *LSTM) SetBPTTSteps(n int) error {
	if l == nil {
		return fmt.Errorf("LSTM.SetBPTTSteps: nil layer")
	}
	if n < 0 {
		return fmt.Errorf("LSTM.SetBPTTSteps: steps must not be negative, got %d", n)
	}
	l.bpttSet = true
	l.bpttSteps = n
	l.resizeTape()
	return nil
}

// bpttCapacity is the number of steps Forward records: the one set by SetBPTTSteps, else one for a layer that CanLearn.
func (l *LSTM) bpttCapacity() int {
	if l.bpttSet {
		return l.bpttSteps
	}
	if l.Base.CanLearn() {
		return 1
	}
	return 0
}

// allocTape allocates the scratch tensors of Backward for the batch size set by Init.
func (l *LSTM) allocTape(dtype tensorTypes.DataType) {
	b, h, in := l.batch, l.hiddenSize, l.inputSize
	t := &l.tape
	t.dh = tensor.New(dtype, tensor.NewShape(b, h))
	t.dcPrev = tensor.New(dtype, tensor.NewShape(b, h))
	t.dhNext = tensor.New(dtype, tensor.NewShape(b, h))
	t.dcNext = tensor.New(dtype, tensor.NewShape(b, h))
	t.dgates = tensor.New(dtype, tensor.NewShape(b, 4*h))
	t.dx = tensor.New(dtype, tensor.NewShape(b, in))
	t.dWIH = tensor.New(dtype, tensor.NewShape(4*h, in))
	t.dWHH = tensor.New(dtype, tensor.NewShape(4*h, h))
	t.steps, t.head, t.count = nil, 0, 0
}

// resizeTape makes the ring hold bpttCapacity() steps and forgets the recorded ones. It does nothing before Init.
func (l *LSTM) resizeTape() {
	t := &l.tape
	t.head, t.count = 0, 0
	if tensor.IsNil(t.dh) {
		return
	}
	n := l.bpttCapacity()
	if len(t.steps) == n {
		return
	}
	dtype := l.Base.DataType()
	b, h, in := l.batch, l.hiddenSize, l.inputSize
	t.steps = make([]lstmStep, n)
	for k := range t.steps {
		s := &t.steps[k]
		s.x = tensor.New(dtype, tensor.NewShape(b, in))
		for _, p := range []*tensorTypes.Tensor{&s.hPrev, &s.cPrev, &s.i, &s.f, &s.g, &s.o, &s.tanhC} {
			*p = tensor.New(dtype, tensor.NewShape(b, h))
		}
	}
}

// clearTape forgets the recorded steps and the gradient that was carried back from them.
func (l *LSTM) clearTape() {
	t := &l.tape
	t.head, t.count = 0, 0
	if !tensor.IsNil(t.dhNext) {
		clear(tensorData(t.dhNext))
		clear(tensorData(t.dcNext))
	}
}

// copyStep copies src, [size] or [batch, size], into dst, [batch, size]. The common case, float32 data on both sides
// without gaps, is one copy of the backing slices (Tensor.Copy allocates, and a step records eight tensors).
func copyStep(dst, src tensorTypes.Tensor) {
	d, dok := dst.Data().([]float32)
	s, sok := src.Data().([]float32)
	if dok && sok && len(d) == len(s) && dst.IsContiguous() && src.IsContiguous() {
		copy(d, s)
		return
	}
	if src.Rank() == dst.Rank() {
		dst.Copy(src)
		return
	}
	src.Reshape(dst, dst.Shape())
}

// recordInputs starts a step: it copies the input and the state Forward is about to change. It returns false when
// nothing is recorded. A new step ends the gradient carried back from an earlier backward pass.
func (l *LSTM) recordInputs(input tensorTypes.Tensor) bool {
	if l.bpttCapacity() == 0 {
		return false
	}
	t := &l.tape
	if len(t.steps) != l.bpttCapacity() { // CanLearn changed since the ring was made
		l.resizeTape()
	}
	clear(tensorData(t.dhNext))
	clear(tensorData(t.dcNext))
	s := &t.steps[t.head]
	copyStep(s.x, input)
	copyStep(s.hPrev, l.hiddenState)
	copyStep(s.cPrev, l.cellState)
	return true
}

// recordGates finishes the step started by recordInputs with what the forward pass computed, and makes it the newest.
func (l *LSTM) recordGates() {
	t := &l.tape
	s := &t.steps[t.head]
	copyStep(s.i, l.iGateSigmoid)
	copyStep(s.f, l.fGateSigmoid)
	copyStep(s.g, l.gGateTanh)
	copyStep(s.o, l.oGateSigmoid)
	copyStep(s.tanhC, l.cellNewTanhTmp)
	t.head = (t.head + 1) % len(t.steps)
	if t.count < len(t.steps) {
		t.count++
	}
}

// StateGradient returns the gradient of the loss w.r.t. the hidden and the cell state the oldest recorded step started
// from (the initial state of the sequence), in the shape of the state. It is meaningful once Backward has walked back
// to that step; before that it is the gradient that has reached the step walked back to last. Zero after Forward.
func (l *LSTM) StateGradient() (dHidden, dCell tensorTypes.Tensor) {
	if l == nil || tensor.IsNil(l.tape.dhNext) {
		return nil, nil
	}
	dHidden, dCell = l.tape.dhNext.Clone(), l.tape.dcNext.Clone()
	if l.hiddenState.Rank() == 1 {
		dHidden = dHidden.Reshape(nil, l.hiddenState.Shape())
		dCell = dCell.Reshape(nil, l.cellState.Shape())
	}
	return dHidden, dCell
}

// Backward walks one recorded step back, the newest not yet walked back: call it once per Forward call, in reverse
// order. gradOutput is the gradient of the loss w.r.t. the output (the new hidden state) of that step; the gradient that
// comes back from the later steps through the hidden and the cell state is added to it. It returns the gradient w.r.t.
// the input of that step (a tensor the layer reuses: copy it before the next call) and, when the layer CanLearn, adds the
// step's gradients to the parameter gradients, so call ZeroGrad once before the first Backward of a sequence.
// StateGradient gives the gradient w.r.t. the initial state after the last Backward of the sequence.
//
// It fails when no step is recorded: before Forward, after every recorded step has been walked back, when
// SetBPTTSteps(0) was set, or for a layer that cannot learn and was not given steps with SetBPTTSteps.
func (l *LSTM) Backward(gradOutput tensorTypes.Tensor) (tensorTypes.Tensor, error) {
	if l == nil {
		return nil, fmt.Errorf("LSTM.Backward: nil layer")
	}
	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("LSTM.Backward: empty gradOutput")
	}
	t := &l.tape
	if t.count == 0 {
		return nil, fmt.Errorf("LSTM.Backward: no recorded step: call Forward first, once per Backward (the layer keeps %d steps; see SetBPTTSteps)", l.bpttCapacity())
	}
	out := l.Base.Output()
	if !gradOutput.Shape().Equal(out.Shape()) {
		return nil, fmt.Errorf("LSTM.Backward: gradOutput shape %v, want the output shape %v", gradOutput.Shape(), out.Shape())
	}
	dtype := l.Base.DataType()
	if dtype != tensor.DTFP32 { // the matrix products of Forward are FP32 only too
		return nil, fmt.Errorf("LSTM.Backward: data type %v is not supported, use FP32", dtype)
	}
	wih, ok := l.Base.Parameter(types.ParamLSTMWeightIH)
	if !ok || tensor.IsNil(wih.Data) {
		return nil, fmt.Errorf("LSTM.Backward: weight_ih parameter not initialized")
	}
	whh, ok := l.Base.Parameter(types.ParamLSTMWeightHH)
	if !ok || tensor.IsNil(whh.Data) {
		return nil, fmt.Errorf("LSTM.Backward: weight_hh parameter not initialized")
	}
	bias, ok := l.Base.Parameter(types.ParamLSTMBias)
	if !ok || tensor.IsNil(bias.Data) {
		return nil, fmt.Errorf("LSTM.Backward: bias parameter not initialized")
	}

	t.head = (t.head + len(t.steps) - 1) % len(t.steps)
	t.count--
	s := &t.steps[t.head]

	copyStep(t.dh, gradOutput)
	lstmGateGradients(l.batch, l.hiddenSize, t.dh.Data().([]float32), t.dhNext.Data().([]float32), t.dcNext.Data().([]float32), s, t.dgates.Data().([]float32), t.dcPrev.Data().([]float32))
	t.dcNext, t.dcPrev = t.dcPrev, t.dcNext

	if l.Base.CanLearn() {
		l.accumulateParamGradients(s, &wih, &whh, &bias, dtype)
	}

	// dx = da W_ih; dhNext = da W_hh (it replaces the gradient the step consumed).
	t.dgates.MatMulTransposed(t.dx, wih.Data, false, false)
	t.dgates.MatMulTransposed(t.dhNext, whh.Data, false, false)

	gradIn := l.Base.Grad()
	copyStep(gradIn, t.dx)
	return gradIn, nil
}

// accumulateParamGradients adds the gradients of one step to the parameters' Grad tensors, allocating them first if the
// parameter has none. A parameter that does not RequiresGrad is left alone.
func (l *LSTM) accumulateParamGradients(s *lstmStep, wih, whh, bias *types.Parameter, dtype tensorTypes.DataType) {
	t := &l.tape
	if wih.RequiresGrad {
		l.paramGrad(types.ParamLSTMWeightIH, wih, dtype)
		t.dgates.MatMulTransposed(t.dWIH, s.x, true, false)
		addInto(wih.Grad, t.dWIH)
		l.Base.SetParam(types.ParamLSTMWeightIH, *wih)
	}
	if whh.RequiresGrad {
		l.paramGrad(types.ParamLSTMWeightHH, whh, dtype)
		t.dgates.MatMulTransposed(t.dWHH, s.hPrev, true, false)
		addInto(whh.Grad, t.dWHH)
		l.Base.SetParam(types.ParamLSTMWeightHH, *whh)
	}
	if bias.RequiresGrad {
		l.paramGrad(types.ParamLSTMBias, bias, dtype)
		addColumnSums(bias.Grad.Data().([]float32), t.dgates.Data().([]float32), l.batch)
		l.Base.SetParam(types.ParamLSTMBias, *bias)
	}
}

// paramGrad makes sure p has a gradient tensor to add to.
func (l *LSTM) paramGrad(idx types.ParamIndex, p *types.Parameter, dtype tensorTypes.DataType) {
	if tensor.IsNil(p.Grad) {
		p.Grad = tensor.New(dtype, p.Data.Shape())
		l.Base.SetParam(idx, *p)
	}
}

// lstmGateGradients is the elementwise part of one backward step (see the formulas at the top of this file). All slices
// are flat [batch*hidden] (dgates: [batch*4*hidden]). dh is the gradient of the loss w.r.t. this step's output, dhNext and
// dcNext the gradients that came back from the later step; dgates receives da, dcPrev the gradient w.r.t. the previous
// cell state.
func lstmGateGradients(batch, hidden int, dh, dhNext, dcNext []float32, s *lstmStep, dgates, dcPrev []float32) {
	i, f, g, o := tensorData(s.i), tensorData(s.f), tensorData(s.g), tensorData(s.o)
	tanhC, cPrev := tensorData(s.tanhC), tensorData(s.cPrev)
	for b := 0; b < batch; b++ {
		row := dgates[b*4*hidden : (b+1)*4*hidden]
		for j := 0; j < hidden; j++ {
			k := b*hidden + j
			ik, fk, gk, ok, tc := float64(i[k]), float64(f[k]), float64(g[k]), float64(o[k]), float64(tanhC[k])
			dhk := float64(dh[k]) + float64(dhNext[k])
			dc := float64(dcNext[k]) + dhk*ok*(1-tc*tc)
			row[j] = float32(dc * gk * ik * (1 - ik))                       // input gate
			row[hidden+j] = float32(dc * float64(cPrev[k]) * fk * (1 - fk)) // forget gate
			row[2*hidden+j] = float32(dc * ik * (1 - gk*gk))                // cell gate
			row[3*hidden+j] = float32(dhk * tc * ok * (1 - ok))             // output gate
			dcPrev[k] = float32(dc * fk)
		}
	}
}

func tensorData(t tensorTypes.Tensor) []float32 { return t.Data().([]float32) }

// addInto adds src to dst, two float32 tensors of the same shape (a parameter's gradient and one step's product).
func addInto(dst, src tensorTypes.Tensor) {
	d, s := tensorData(dst), tensorData(src)
	for k := range d {
		d[k] += s[k]
	}
}

// addColumnSums adds the sum over the rows of src, [rows, len(dst)], to dst.
func addColumnSums(dst, src []float32, rows int) {
	n := len(dst)
	for r := 0; r < rows; r++ {
		row := src[r*n : (r+1)*n]
		for k, v := range row {
			dst[k] += v
		}
	}
}
