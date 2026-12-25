// Conversion of the elementwise and requantising operators: ADD, MUL, MEAN, LOGISTIC, LEAKY_RELU, SOFTMAX, QUANTIZE and DEQUANTIZE.

package tfl

import (
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

func (c *converter) softmax(o *operator) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	if o.optType != optSoftmax {
		return ErrFormat
	}
	if oq != qnet.SoftmaxOutQuant {
		return c.fail("int8 softmax output must have scale 1/256 and zero point -128")
	}
	sp, err := qi8.QuantizeSoftmax(c.m.f.fieldF32(o.opts, softmaxBeta, 1), x.q.Scale)
	if err != nil {
		return c.fail("softmax scaling out of range")
	}
	if os != x.shape {
		return c.fail("softmax output shape differs from its input")
	}
	return c.emit(qnet.Layer{Kind: qnet.Softmax, In: x.shape, InQ: x.q, Out: os, OutQ: oq, SoftmaxParams: sp}, outIdx, x.from)
}

func (c *converter) add(o *operator) error {
	a, err := c.operand(o, 0)
	if err != nil {
		return err
	}
	b, err := c.operand(o, 1)
	if err != nil {
		return err
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	if a.shape != b.shape || os != a.shape {
		return c.fail("broadcasting is not supported")
	}
	if o.optType != optAdd && o.optType != 0 {
		return ErrFormat
	}
	lo, hi, err := c.actRange(c.m.f.fieldU8(o.opts, addAct, 0), oq)
	if err != nil {
		return err
	}
	rq, err := qi8.QuantizeAddTFLite(a.q.Scale, b.q.Scale, oq.Scale)
	if err != nil {
		return c.fail("add multipliers out of range")
	}
	l := qnet.Layer{
		Kind: qnet.Add, In: a.shape, InQ: a.q, In2Q: b.q, Out: os, OutQ: oq,
		ActMin: lo, ActMax: hi, Round: qi8.RoundTFLite, AddTFLite: rq,
	}
	return c.emit(l, outIdx, a.from, b.from)
}

// Rounding of the requantising operators added for face detection and YOLO,
// as TFLite's reference kernels round them (see qi8 SPEC.md).
const (
	roundMul        = qi8.RoundTFLite
	roundMean       = qi8.RoundTFLite
	roundRequantize = qi8.RoundTFLite
	roundLeakyRelu  = qi8.RoundTFLite
)

func (c *converter) logistic(o *operator) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	if oq != qnet.LogisticOutQuant {
		return c.fail("int8 logistic output must have scale 1/256 and zero point -128")
	}
	if os != x.shape {
		return c.fail("logistic output shape differs from its input")
	}
	lp, err := qi8.QuantizeLogistic(x.q.Scale, x.q.ZP)
	if err != nil {
		return c.fail("logistic input scaling out of range")
	}
	return c.emit(qnet.Layer{Kind: qnet.Logistic, In: x.shape, InQ: x.q, Out: os, OutQ: oq, LogisticParams: &lp}, outIdx, x.from)
}

func (c *converter) mul(o *operator) error {
	a, err := c.operand(o, 0)
	if err != nil {
		return err
	}
	b, err := c.operand(o, 1)
	if err != nil {
		return err
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	if o.optType != optMul && o.optType != 0 {
		return ErrFormat
	}
	if b.shape.Len() > a.shape.Len() {
		a, b = b, a // the product is symmetric; broadcast the second
	}
	bc := b.shape == qi8.Shape{H: 1, W: 1, C: a.shape.C} || b.shape == qi8.Shape{H: 1, W: 1, C: 1}
	perPixel := !bc && b.shape == qi8.Shape{H: a.shape.H, W: a.shape.W, C: 1} && a.shape.C > 1
	if (b.shape != a.shape && !bc && !perPixel) || os != a.shape {
		return c.fail("broadcasting other than per channel, per pixel or scalar is not supported")
	}
	lo, hi, err := c.actRange(c.m.f.fieldU8(o.opts, mulAct, 0), oq)
	if err != nil {
		return err
	}
	rq, err := qi8.QuantizeMul(a.q.Scale, b.q.Scale, oq.Scale)
	if err != nil {
		return c.fail("mul multiplier out of range")
	}
	l := qnet.Layer{
		Kind: qnet.Mul, In: a.shape, InQ: a.q, In2Q: b.q, Out: os, OutQ: oq,
		ActMin: lo, ActMax: hi, Round: roundMul, RQ: rq, PerPixel: perPixel,
	}
	return c.emit(l, outIdx, a.from, b.from)
}

func (c *converter) mean(o *operator) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	r, err := c.rank(o, 0)
	if err != nil {
		return err
	}
	axes, _, err := c.ints(o, 1)
	if err != nil {
		return err
	}
	var hw [2]bool
	for _, a := range axes {
		ax, ok := nhwcAxis(a, r)
		if !ok || r != 4 || ax == 2 || hw[ax] {
			return c.fail("only the mean over H and W of a rank-4 tensor is supported")
		}
		hw[ax] = true
	}
	if !hw[0] || !hw[1] {
		return c.fail("only the mean over H and W of a rank-4 tensor is supported")
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	if o.optType != optReducer && o.optType != 0 {
		return ErrFormat
	}
	rq, err := qi8.QuantizeMean(x.q.Scale, oq.Scale)
	if err != nil {
		return c.fail("mean multiplier out of range")
	}
	l := qnet.Layer{Kind: qnet.Mean, In: x.shape, InQ: x.q, Out: os, OutQ: oq, Round: roundMean, RQ: rq}
	return c.emit(l, outIdx, x.from)
}

// quantize converts QUANTIZE: int8 → int8 is a Requantize layer; a float or
// uint8 graph input quantised by the first operator is cut (the graph then
// takes the int8 tensor as its input).
func (c *converter) quantize(o *operator) error {
	t, idx, err := c.tensorAt(o, 0, false)
	if err != nil {
		return err
	}
	if ot, oi, err := c.tensorAt(o, 0, true); err == nil {
		if oi < 0 {
			return ErrFormat // no output tensor: malformed, as in output()
		}
		if ot.typ == typeUInt8 && t.typ == typeInt8 {
			return c.quantizeOutput(o, &ot, oi)
		}
		if ot.typ != typeInt8 {
			return c.failT(&ot, "QUANTIZE to a non-int8 type is not supported")
		}
	}
	if t.typ == typeFloat32 || t.typ == typeUInt8 {
		if p, ok := c.prod[idx]; !ok || p != -1 || len(c.layers) != 0 {
			return c.fail("only a float or uint8 graph input may be quantised")
		}
		outIdx, _, _, err := c.output(o)
		if err != nil {
			return err
		}
		c.prod[outIdx] = -1
		delete(c.prod, idx)
		return nil
	}
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	if os != x.shape {
		return c.fail("quantize output shape differs from its input")
	}
	rq, err := qi8.QuantizeRequantize(x.q.Scale, oq.Scale)
	if err != nil {
		return c.fail("requantisation multiplier out of range")
	}
	l := qnet.Layer{Kind: qnet.Requantize, In: x.shape, InQ: x.q, Out: os, OutQ: oq, Round: roundRequantize, RQ: rq}
	return c.emit(l, outIdx, x.from)
}

// dequantize cuts a DEQUANTIZE of the graph output: the graph returns the
// int8 tensor instead.
// quantizeOutput cuts an int8 → uint8 QUANTIZE that produces a graph output
// with the same scale and the zero point shifted by 128 (a uint8 model
// output): the graph returns the int8 tensor and the caller adds 128.
func (c *converter) quantizeOutput(o *operator, ot *tensor, outIdx int) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	if !c.isOutput(outIdx) {
		return c.failT(ot, "QUANTIZE to uint8 is supported only for a graph output")
	}
	if s, err := c.shape(ot); err != nil || s != x.shape {
		return c.failT(ot, "quantize output shape differs from its input")
	}
	if ot.scale.n != 1 || ot.zp.n != 1 || c.m.scaleAt(ot, 0) != x.q.Scale || c.m.zpAt(ot, 0) != int64(x.q.ZP)+128 {
		return c.failT(ot, "uint8 graph output must keep the scale and shift the zero point by 128")
	}
	c.prod[outIdx] = x.from
	return nil
}

func (c *converter) dequantize(o *operator) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	if o.outputs.n != 1 {
		return c.fail("need exactly one output")
	}
	t, outIdx, err := c.tensorAt(o, 0, true)
	if err != nil {
		return err
	}
	if outIdx < 0 || t.typ != typeFloat32 || !c.isOutput(outIdx) {
		return c.fail("only a dequantised graph output is supported")
	}
	c.prod[outIdx] = x.from
	return nil
}

func (c *converter) leakyRelu(o *operator) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	if o.optType != optLeakyRelu && o.optType != 0 {
		return ErrFormat
	}
	if os != x.shape {
		return c.fail("leaky relu output shape differs from its input")
	}
	id, alpha, err := qi8.QuantizeLeakyReLU(x.q.Scale, oq.Scale, c.m.f.fieldF32(o.opts, leakyReluAlpha, 0))
	if err != nil {
		return c.fail("leaky relu alpha or multipliers out of range")
	}
	l := qnet.Layer{Kind: qnet.LeakyReLU, In: x.shape, InQ: x.q, Out: os, OutQ: oq, Round: roundLeakyRelu, RQ: id, RQAlpha: alpha}
	return c.emit(l, outIdx, x.from)
}
