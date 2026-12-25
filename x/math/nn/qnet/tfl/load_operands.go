// Converter helpers that read an operator's tensors: shapes, quantisation, dtype, constants, weights, bias, requantisation multipliers and fused-activation ranges.

package tfl

import (
	"encoding/binary"
	"math"
	"unsafe"

	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

func (c *converter) tensorAt(o *operator, k int, outputs bool) (tensor, int, error) {
	v := o.inputs
	if outputs {
		v = o.outputs
	}
	if k >= v.n {
		return tensor{}, -1, c.fail("missing operand")
	}
	idx := int(c.m.f.vecI32(v, k))
	if idx < 0 {
		return tensor{}, -1, nil
	}
	t, err := c.m.tensor(idx)
	if err != nil {
		if err == ErrUnsupported {
			return tensor{}, idx, c.fail("tensor with custom quantisation or rank > 8")
		}
		return tensor{}, idx, err
	}
	if t.sparse {
		return tensor{}, idx, c.fail("sparse tensors are not supported")
	}
	return t, idx, nil
}

// shape maps a TFLite shape with batch 1 to NHWC.
func (c *converter) shape(t *tensor) (qi8.Shape, error) {
	s := t.shape
	for _, d := range s {
		if d <= 0 {
			return qi8.Shape{}, c.fail("non-positive dimension")
		}
	}
	switch len(s) {
	case 0:
		return qi8.Shape{H: 1, W: 1, C: 1}, nil
	case 1:
		return qi8.Shape{H: 1, W: 1, C: int(s[0])}, nil
	case 2:
		if s[0] == 1 {
			return qi8.Shape{H: 1, W: 1, C: int(s[1])}, nil
		}
	case 3:
		if s[0] == 1 {
			return qi8.Shape{H: 1, W: int(s[1]), C: int(s[2])}, nil
		}
	case 4:
		if s[0] == 1 {
			return qi8.Shape{H: int(s[1]), W: int(s[2]), C: int(s[3])}, nil
		}
	}
	return qi8.Shape{}, c.fail("batch must be 1 (rank ≤ 4)")
}

// quant reads a per-tensor activation quantisation. uint8 tensors are
// loaded as int8 (value − 128, exact), so their zero point moves by −128.
func (c *converter) quant(t *tensor) (qnet.Quant, error) {
	var off int64
	switch t.typ {
	case typeInt8:
	case typeUInt8:
		off = -128
	default:
		return qnet.Quant{}, c.failT(t, "activations must be int8 or uint8 (float models are not supported)")
	}
	if t.scale.n != 1 || t.zp.n != 1 {
		return qnet.Quant{}, c.failT(t, "activations must have one scale and zero point")
	}
	s := c.m.scaleAt(t, 0)
	zp := c.m.zpAt(t, 0) + off
	if !(s > 0) || math.IsInf(float64(s), 0) || zp < -128 || zp > 127 {
		return qnet.Quant{}, c.failT(t, "invalid activation scale or zero point")
	}
	return qnet.Quant{Scale: s, ZP: int8(zp)}, nil
}

// failT is fail naming tensor t.
func (c *converter) failT(t *tensor, reason string) error {
	return c.fail("tensor \"" + string(t.name) + "\": " + reason)
}

// uint8Ops are the operators whose uint8 TFLite kernels are verified equal
// to qnet on the value − 128 int8 form (official uint8 MobileNetV1
// models and one-operator models against the LiteRT interpreter).
var uint8Ops = map[int32]bool{
	opConv2D: true, opDepthwiseConv2D: true, opFullyConnected: true,
	opAveragePool2D: true, opMaxPool2D: true, opReshape: true, opSoftmax: true,
	opConcatenation: true, opLogistic: true,
}

// dtype checks that o's int8/uint8 tensors (activations, weights, constant
// operands) share one element type, and that uint8 appears only on
// operators in uint8Ops. QUANTIZE and DEQUANTIZE change the type; they are
// checked where they are converted.
func (c *converter) dtype(o *operator) error {
	if o.code == opQuantize || o.code == opDequantize {
		return nil
	}
	var first tensor
	have := false
	for _, outputs := range []bool{false, true} {
		n := o.inputs.n
		if outputs {
			n = o.outputs.n
		}
		for k := range n {
			t, idx, err := c.tensorAt(o, k, outputs)
			if err != nil {
				return err
			}
			if idx < 0 || (t.typ != typeInt8 && t.typ != typeUInt8) {
				continue
			}
			if !have {
				first, have = t, true
				continue
			}
			if t.typ != first.typ {
				return c.failT(&t, "mixed int8 and uint8 tensors in one operator")
			}
		}
	}
	if have && first.typ == typeUInt8 && !uint8Ops[o.code] {
		return c.failT(&first, "uint8 is supported only for CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, AVERAGE_POOL_2D, MAX_POOL_2D, RESHAPE, SOFTMAX, CONCATENATION and LOGISTIC")
	}
	return nil
}

// input resolves activation input k of o.
func (c *converter) input(o *operator, k int) (act, error) {
	t, idx, err := c.tensorAt(o, k, false)
	if err != nil {
		return act{}, err
	}
	if idx < 0 {
		return act{}, c.fail("missing activation input")
	}
	p, ok := c.prod[idx]
	if !ok {
		return act{}, c.fail("activation input is a constant or not produced yet")
	}
	s, err := c.shape(&t)
	if err != nil {
		return act{}, err
	}
	q, err := c.quant(&t)
	if err != nil {
		return act{}, err
	}
	return act{shape: s, q: q, from: p}, nil
}

// output resolves o's single output.
func (c *converter) output(o *operator) (int, qi8.Shape, qnet.Quant, error) {
	if o.outputs.n != 1 {
		return 0, qi8.Shape{}, qnet.Quant{}, c.fail("need exactly one output")
	}
	t, idx, err := c.tensorAt(o, 0, true)
	if err != nil {
		return 0, qi8.Shape{}, qnet.Quant{}, err
	}
	if idx < 0 {
		return 0, qi8.Shape{}, qnet.Quant{}, ErrFormat
	}
	s, err := c.shape(&t)
	if err != nil {
		return 0, qi8.Shape{}, qnet.Quant{}, err
	}
	q, err := c.quant(&t)
	return idx, s, q, err
}

// actRange is TFLite's CalculateActivationRangeQuantized for int8.
func (c *converter) actRange(fused uint8, q qnet.Quant) (int8, int8, error) {
	quantize := func(v float32) int32 {
		return int32(q.ZP) + int32(math.Round(float64(v/q.Scale)))
	}
	lo, hi := int32(-128), int32(127)
	switch fused {
	case actNone:
	case actRelu:
		lo = max(lo, quantize(0))
	case actRelu6:
		lo, hi = max(lo, quantize(0)), min(hi, quantize(6))
	case actReluN1To1:
		lo, hi = max(lo, quantize(-1)), min(hi, quantize(1))
	default:
		return 0, 0, c.fail("fused activation not supported")
	}
	if lo > hi {
		return 0, 0, c.fail("empty activation range")
	}
	return int8(lo), int8(hi), nil
}

func padding(p uint8) (qi8.Padding, bool) {
	switch p {
	case padSame:
		return qi8.PaddingSame, true
	case padValid:
		return qi8.PaddingValid, true
	}
	return 0, false
}

// constant returns the int8 data of constant input k and its tensor.
func (c *converter) constant(o *operator, k int) (tensor, []byte, error) {
	t, idx, err := c.tensorAt(o, k, false)
	if err != nil {
		return tensor{}, nil, err
	}
	if idx < 0 {
		return tensor{}, nil, nil
	}
	if _, produced := c.prod[idx]; produced {
		return tensor{}, nil, c.fail("weights or bias must be constant")
	}
	d, err := c.m.bufferData(t.buffer)
	if err != nil {
		if err == ErrUnsupported {
			return tensor{}, nil, c.fail("buffers stored outside the flatbuffer are not supported")
		}
		return tensor{}, nil, err
	}
	return t, d, nil
}

func int8s(b []byte) []int8 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*int8)(unsafe.Pointer(&b[0])), len(b))
}

var littleEndian = binary.NativeEndian.Uint16([]byte{1, 0}) == 1

// int32s views (or decodes) little-endian int32 data.
func int32s(b []byte) []int32 {
	n := len(b) / 4
	if n == 0 {
		return nil
	}
	if littleEndian && uintptr(unsafe.Pointer(&b[0]))%4 == 0 {
		return unsafe.Slice((*int32)(unsafe.Pointer(&b[0])), n)
	}
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

// weights reads a weight tensor with n channels along quantised dimension
// dim and returns its data, per-channel scales and zero point. int8 weights
// must be symmetric (per-channel or per-tensor); uint8 weights must be
// per-tensor (asymmetric allowed) and are returned as int8 (value − 128, a
// copy) with their zero point moved by −128.
func (c *converter) weights(o *operator, k int, wantShape []int32, n int, dim int32) ([]int8, []float32, int8, error) {
	t, d, err := c.weightData(o, k, wantShape, n, dim)
	if err != nil {
		return nil, nil, 0, err
	}
	scales := make([]float32, n)
	for ch := range n {
		k := 0
		if t.scale.n > 1 {
			k = ch
		}
		scales[ch] = c.m.scaleAt(&t, k)
	}
	if t.typ == typeInt8 {
		for k := range t.zp.n {
			if c.m.zpAt(&t, k) != 0 {
				return nil, nil, 0, c.failT(&t, "int8 weights must be symmetric (zero point 0)")
			}
		}
		return int8s(d), scales, 0, nil
	}
	w, zp, err := c.uint8Weights(&t, d)
	return w, scales, zp, err
}

// weightData returns constant operand k and its data, checked to be int8 or uint8 data of the shape wantShape with
// scales and zero points that are per-tensor or per output channel (n channels along dimension dim).
func (c *converter) weightData(o *operator, k int, wantShape []int32, n int, dim int32) (tensor, []byte, error) {
	t, d, err := c.constant(o, k)
	if err != nil {
		return t, nil, err
	}
	if d == nil {
		return t, nil, c.fail("missing weights")
	}
	if t.typ != typeInt8 && t.typ != typeUInt8 {
		return t, nil, c.failT(&t, "weights must be int8 or uint8")
	}
	if len(t.shape) != len(wantShape) {
		return t, nil, c.failT(&t, "unexpected weight shape")
	}
	size := 1
	for i, s := range t.shape {
		if s != wantShape[i] {
			return t, nil, c.failT(&t, "unexpected weight shape")
		}
		size *= int(s)
	}
	if len(d) != size {
		return t, nil, ErrFormat
	}
	if t.scale.n != 1 && (t.scale.n != n || t.qdim != dim) {
		return t, nil, c.failT(&t, "weight quantisation must be per-tensor or per output channel")
	}
	if t.zp.n != 0 && t.zp.n != t.scale.n {
		return t, nil, ErrFormat
	}
	return t, d, nil
}

// uint8Weights returns uint8 weights d as int8 (value − 128, a copy) and their zero point moved by −128; the zero
// point must be per-tensor and in 0..255.
func (c *converter) uint8Weights(t *tensor, d []byte) ([]int8, int8, error) {
	if t.scale.n != 1 {
		return nil, 0, c.failT(t, "per-channel uint8 (asymmetric) weights are not supported")
	}
	var zp int64
	if t.zp.n == 1 {
		zp = c.m.zpAt(t, 0)
	}
	if zp < 0 || zp > 255 {
		return nil, 0, c.failT(t, "invalid weight zero point")
	}
	w := make([]int8, len(d))
	for i, v := range d {
		w[i] = int8(v ^ 0x80) // v − 128
	}
	return w, int8(zp - 128), nil
}

// bias reads optional int32 bias input k with n entries.
func (c *converter) bias(o *operator, k, n int) ([]int32, error) {
	if k >= o.inputs.n {
		return nil, nil
	}
	t, d, err := c.constant(o, k)
	if err != nil || d == nil {
		return nil, err
	}
	if t.typ != typeInt32 {
		return nil, c.fail("bias must be int32")
	}
	if len(d) != 4*n {
		return nil, c.fail("bias length does not match the output channels")
	}
	return int32s(d), nil
}

// requants computes TFLite's per-channel multipliers sIn·sW/sOut. Like
// TFLite's QuantizeMultiplier, a multiplier below 2^-32 (or a zero weight
// scale) becomes the zero multiplier: the channel outputs its zero point.
// For uint8 models TFLite forms sIn·sW in float32 before widening
// (GetQuantizedConvolutionMultipler); int8 models widen first.
func (c *converter) requants(sIn float32, sW []float32, sOut float32, uint8Model bool) ([]qi8.Requant, error) {
	rq := make([]qi8.Requant, len(sW))
	for i, w := range sW {
		real := float64(sIn) * float64(w) / float64(sOut)
		if uint8Model {
			real = float64(sIn*w) / float64(sOut)
		}
		if real >= 0 && real < 0x1p-32 {
			continue // zero multiplier
		}
		r, err := qi8.QuantizeMultiplier(real)
		if err != nil {
			return nil, c.fail("requantisation multiplier out of range")
		}
		rq[i] = r
	}
	return rq, nil
}

// operand resolves input k of o like input, except that a constant int8
// tensor becomes a Const layer (one per tensor; its data aliases the model).
func (c *converter) operand(o *operator, k int) (act, error) {
	t, idx, err := c.tensorAt(o, k, false)
	if err != nil {
		return act{}, err
	}
	if idx < 0 {
		return act{}, c.fail("missing activation input")
	}
	if _, ok := c.prod[idx]; ok {
		return c.input(o, k)
	}
	s, err := c.shape(&t)
	if err != nil {
		return act{}, err
	}
	q, err := c.quant(&t)
	if err != nil {
		return act{}, err
	}
	_, d, err := c.constant(o, k)
	if err != nil {
		return act{}, err
	}
	if len(d) != s.Len() {
		return act{}, c.fail("constant operand without data of its shape")
	}
	if len(c.layers) == 0 {
		return act{}, c.fail("a constant operand of the first operator is not supported")
	}
	n := len(c.layers)
	c.layers = append(c.layers, qnet.Layer{Kind: qnet.Const, In: s, Out: s, InQ: q, OutQ: q, Weights: int8s(d)})
	c.prod[idx] = n
	return act{shape: s, q: q, from: n}, nil
}

// ints reads constant integer input k (int32 or int64) of o and its rank.
func (c *converter) ints(o *operator, k int) ([]int64, []int32, error) {
	t, d, err := c.constant(o, k)
	if err != nil {
		return nil, nil, err
	}
	if d == nil && len(t.shape) == 0 {
		return nil, nil, c.fail("missing constant operand")
	}
	var v []int64
	switch t.typ {
	case typeInt32:
		for i := 0; i+4 <= len(d); i += 4 {
			v = append(v, int64(int32(binary.LittleEndian.Uint32(d[i:]))))
		}
	case typeInt64:
		for i := 0; i+8 <= len(d); i += 8 {
			v = append(v, int64(binary.LittleEndian.Uint64(d[i:])))
		}
	default:
		return nil, nil, c.fail("integer operand must be int32 or int64")
	}
	n := 1
	for _, s := range t.shape {
		n *= int(s)
	}
	if len(v) != n {
		return nil, nil, c.fail("integer operand without data of its shape")
	}
	return v, t.shape, nil
}

// rank returns the TFLite rank of activation input k of o.
func (c *converter) rank(o *operator, k int) (int, error) {
	t, _, err := c.tensorAt(o, k, false)
	return len(t.shape), err
}

// nhwcAxis maps axis a of a rank-r batch-1 tensor to the qnet axis (0 = H,
// 1 = W, 2 = C), following shape's mapping of ranks 2–4 to NHWC.
func nhwcAxis(a int64, r int) (int, bool) {
	if a < 0 {
		a += int64(r)
	}
	if r < 2 || r > 4 || a < 1 || a >= int64(r) {
		return 0, false
	}
	return int(a) + 3 - r, true
}
