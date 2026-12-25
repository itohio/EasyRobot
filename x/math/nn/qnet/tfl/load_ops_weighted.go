// Conversion of the weighted and spatial operators: CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED and the pools.

package tfl

import (
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

func (c *converter) conv(o *operator, depthwise bool) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	f := &c.m.f
	var pad, act uint8
	var sw, sh, dw, dh, mult int32
	if depthwise {
		if o.optType != optDepthwiseConv2D {
			return ErrFormat
		}
		pad, sw, sh = f.fieldU8(o.opts, dwPadding, 0), f.fieldI32(o.opts, dwStrideW, 1), f.fieldI32(o.opts, dwStrideH, 1)
		mult, act = f.fieldI32(o.opts, dwMultiplier, 1), f.fieldU8(o.opts, dwAct, 0)
		dw, dh = f.fieldI32(o.opts, dwDilW, 1), f.fieldI32(o.opts, dwDilH, 1)
	} else {
		if o.optType != optConv2D {
			return ErrFormat
		}
		pad, sw, sh = f.fieldU8(o.opts, convPadding, 0), f.fieldI32(o.opts, convStrideW, 1), f.fieldI32(o.opts, convStrideH, 1)
		act = f.fieldU8(o.opts, convAct, 0)
		dw, dh = f.fieldI32(o.opts, convDilW, 1), f.fieldI32(o.opts, convDilH, 1)
	}
	if dw != 1 || dh != 1 {
		return c.fail("dilation is not supported")
	}
	p, ok := padding(pad)
	if !ok {
		return ErrFormat
	}
	wt, _, err := c.tensorAt(o, 1, false)
	if err != nil {
		return err
	}
	if len(wt.shape) != 4 {
		return c.fail("weights must be rank 4")
	}
	kh, kw := int(wt.shape[1]), int(wt.shape[2])
	lo, hi, err := c.actRange(act, oq)
	if err != nil {
		return err
	}
	l := qnet.Layer{
		In: x.shape, InQ: x.q, Out: os, OutQ: oq,
		KH: kh, KW: kw, StrideH: int(sh), StrideW: int(sw), Padding: p,
		ActMin: lo, ActMax: hi, Round: qi8.RoundTFLite,
	}
	var scales []float32
	switch {
	case !depthwise:
		l.Kind = qnet.Conv2D
		l.Weights, scales, l.WZP, err = c.weights(o, 1, []int32{int32(os.C), int32(kh), int32(kw), int32(x.shape.C)}, os.C, 0)
	case os.C == x.shape.C:
		l.Kind = qnet.DepthwiseConv2D
		l.Weights, scales, l.WZP, err = c.weights(o, 1, []int32{1, int32(kh), int32(kw), int32(os.C)}, os.C, 3)
	case x.shape.C == 1 && int(mult) == os.C:
		// Depthwise over one channel with multiplier M is a Conv2D with M
		// outputs: weights [1][kh][kw][M] → OHWI [M][kh][kw][1].
		var w []int8
		w, scales, l.WZP, err = c.weights(o, 1, []int32{1, int32(kh), int32(kw), int32(os.C)}, os.C, 3)
		if err == nil {
			l.Kind = qnet.Conv2D
			l.Weights = make([]int8, len(w))
			for m := range os.C {
				for t := range kh * kw {
					l.Weights[m*kh*kw+t] = w[t*os.C+m]
				}
			}
		}
	default:
		return c.fail("depthwise channel multiplier > 1 on a multi-channel input is not supported")
	}
	if err != nil {
		return err
	}
	if l.Bias, err = c.bias(o, 2, os.C); err != nil {
		return err
	}
	if l.Requant, err = c.requants(x.q.Scale, scales, oq.Scale, wt.typ == typeUInt8); err != nil {
		return err
	}
	return c.emit(l, outIdx, x.from)
}

func (c *converter) fc(o *operator) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	if o.optType != optFullyConnected && o.optType != 0 {
		return ErrFormat
	}
	f := &c.m.f
	if f.fieldU8(o.opts, fcWeightsFmt, 0) != 0 {
		return c.fail("shuffled weight formats are not supported")
	}
	n := os.Len()
	lo, hi, err := c.actRange(f.fieldU8(o.opts, fcAct, 0), oq)
	if err != nil {
		return err
	}
	l := qnet.Layer{
		Kind: qnet.FullyConnected, In: x.shape, InQ: x.q, Out: qi8.Shape{H: 1, W: 1, C: n}, OutQ: oq,
		ActMin: lo, ActMax: hi, Round: qi8.RoundExact, // TFLite's FC (int8 and uint8) rounds once, half away from zero
	}
	var scales []float32
	if l.Weights, scales, l.WZP, err = c.weights(o, 1, []int32{int32(n), int32(x.shape.Len())}, n, 0); err != nil {
		return err
	}
	if l.Bias, err = c.bias(o, 2, n); err != nil {
		return err
	}
	wt, _, err := c.tensorAt(o, 1, false)
	if err != nil {
		return err
	}
	if l.Requant, err = c.requants(x.q.Scale, scales, oq.Scale, wt.typ == typeUInt8); err != nil {
		return err
	}
	if err := c.emit(l, outIdx, x.from); err != nil {
		return err
	}
	if os != l.Out {
		// keep_num_dims or a rank-4 output: reshape to the declared shape
		return c.emit(qnet.Layer{Kind: qnet.Reshape, In: l.Out, InQ: oq, Out: os, OutQ: oq}, outIdx, len(c.layers)-1)
	}
	return nil
}

func (c *converter) pool(o *operator) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	if o.optType != optPool2D {
		return ErrFormat
	}
	f := &c.m.f
	if f.fieldU8(o.opts, poolAct, 0) != actNone {
		return c.fail("fused activation on pooling is not supported")
	}
	if oq != x.q {
		return c.fail("pooling must keep the quantisation")
	}
	p, ok := padding(f.fieldU8(o.opts, poolPadding, 0))
	if !ok {
		return ErrFormat
	}
	kind := qnet.AvgPool2D
	if o.code == opMaxPool2D {
		kind = qnet.MaxPool2D
	}
	xt, _, err := c.tensorAt(o, 0, false)
	if err != nil {
		return err
	}
	l := qnet.Layer{
		Kind: kind, In: x.shape, InQ: x.q, Out: os, OutQ: oq,
		KH: int(f.fieldI32(o.opts, poolFilterH, 1)), KW: int(f.fieldI32(o.opts, poolFilterW, 1)),
		StrideH: int(f.fieldI32(o.opts, poolStrideH, 1)), StrideW: int(f.fieldI32(o.opts, poolStrideW, 1)),
		Padding: p,
		// TFLite's uint8 average pool rounds ties up ((Σu + n/2)/n), its int8 one away from zero.
		TiesUp: kind == qnet.AvgPool2D && xt.typ == typeUInt8,
	}
	return c.emit(l, outIdx, x.from)
}
