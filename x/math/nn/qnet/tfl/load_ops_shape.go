// Conversion of the operators that rearrange tensors: RESHAPE, CONCATENATION, PAD, RESIZE and TRANSPOSE.

package tfl

import (
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

func (c *converter) reshape(o *operator) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	if oq != x.q {
		return c.fail("reshape must keep the quantisation")
	}
	return c.emit(qnet.Layer{Kind: qnet.Reshape, In: x.shape, InQ: x.q, Out: os, OutQ: oq}, outIdx, x.from)
}

func (c *converter) concat(o *operator) error {
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	if o.optType != optConcatenation {
		return ErrFormat
	}
	if c.m.f.fieldU8(o.opts, concatAct, 0) != actNone {
		return c.fail("fused activation on concatenation is not supported")
	}
	t, _, err := c.tensorAt(o, 0, true)
	if err != nil {
		return err
	}
	axis, ok := nhwcAxis(int64(c.m.f.fieldI32(o.opts, concatAxis, 0)), len(t.shape))
	if !ok {
		return c.fail("concatenation along the batch axis or of rank > 4 is not supported")
	}
	if o.inputs.n < 1 {
		return c.fail("missing activation input")
	}
	from := make([]int, o.inputs.n)
	var first act
	var rescale []*[256]int8
	for k := range o.inputs.n {
		x, err := c.operand(o, k)
		if err != nil {
			return err
		}
		if x.q != oq {
			if t.typ != typeUInt8 {
				return c.fail("int8 concatenation inputs must share the output's quantisation")
			}
			if rescale == nil {
				rescale = make([]*[256]int8, o.inputs.n)
			}
			if rescale[k], err = qi8.QuantizeConcatRescale(x.q.Scale, x.q.ZP, oq.Scale, oq.ZP); err != nil {
				return c.fail("concatenation rescale out of range")
			}
		}
		if k == 0 {
			first = x
		}
		from[k] = x.from
	}
	l := qnet.Layer{Kind: qnet.Concat, In: first.shape, InQ: first.q, Out: os, OutQ: oq, Axis: axis, Rescale: rescale}
	return c.emit(l, outIdx, from...)
}

func (c *converter) pad(o *operator) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	r, err := c.rank(o, 0)
	if err != nil {
		return err
	}
	pads, ps, err := c.ints(o, 1)
	if err != nil {
		return err
	}
	if len(ps) != 2 || int(ps[0]) != r || ps[1] != 2 || r < 1 || r > 4 {
		return c.fail("paddings must be [rank, 2] for a rank ≤ 4 input")
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	l := qnet.Layer{Kind: qnet.Pad, In: x.shape, InQ: x.q, Out: os, OutQ: oq, PadValue: oq.ZP}
	for d := range r {
		before, after := pads[2*d], pads[2*d+1]
		if before < 0 || after < 0 || before > qi8.MaxElements || after > qi8.MaxElements {
			return c.fail("negative or oversized padding")
		}
		ax, ok := nhwcAxis(int64(d), r)
		if !ok {
			if before != 0 || after != 0 {
				return c.fail("padding the batch dimension is not supported")
			}
			continue
		}
		l.Pads[2*ax], l.Pads[2*ax+1] = int(before), int(after)
	}
	if o.code == opPadV2 && o.inputs.n > 2 {
		vt, v, err := c.constant(o, 2)
		if err != nil {
			return err
		}
		if vt.typ != typeInt8 || len(v) != 1 {
			return c.fail("PADV2 constant must be one int8 value")
		}
		if vq, err := c.quant(&vt); err != nil || vq != oq {
			return c.fail("PADV2 constant must share the output's quantisation")
		}
		l.PadValue = int8(v[0])
	}
	return c.emit(l, outIdx, x.from)
}

func (c *converter) resize(o *operator) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	if r, err := c.rank(o, 0); err != nil || r != 4 {
		return c.fail("resize input must be rank 4")
	}
	size, _, err := c.ints(o, 1)
	if err != nil {
		return err
	}
	if len(size) != 2 {
		return c.fail("resize size must have two entries")
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	kind, optT, alignSlot, halfSlot := qnet.ResizeNearest, uint8(optResizeNearest), resizeAlignCorners, resizeHalfPixel
	if o.code == opResizeBilinear {
		kind, optT, alignSlot, halfSlot = qnet.ResizeBilinear, optResizeBilinear, resizeBilinearAlignCorners, resizeBilinearHalfPixel
	}
	if o.optType != optT && o.optType != 0 {
		return ErrFormat
	}
	if int64(os.H) != size[0] || int64(os.W) != size[1] {
		return c.fail("resize output shape differs from its size operand")
	}
	f := &c.m.f
	l := qnet.Layer{
		Kind: kind, In: x.shape, InQ: x.q, Out: os, OutQ: oq,
		AlignCorners: f.fieldU8(o.opts, alignSlot, 0) != 0,
		HalfPixel:    f.fieldU8(o.opts, halfSlot, 0) != 0,
	}
	return c.emit(l, outIdx, x.from)
}

// transpose converts TRANSPOSE of a rank 2–4 tensor with a constant
// permutation that keeps the batch axis first. Tensor axis a of a rank-r
// tensor is qnet axis a+3−r (the leading qnet axes of a lower rank have
// size 1 and stay in place).
func (c *converter) transpose(o *operator) error {
	x, err := c.input(o, 0)
	if err != nil {
		return err
	}
	r, err := c.rank(o, 0)
	if err != nil || r < 2 || r > 4 {
		return c.fail("transpose input must be rank 2 to 4")
	}
	perm, _, err := c.ints(o, 1)
	if err != nil {
		return err
	}
	if len(perm) != r || perm[0] != 0 {
		return c.fail("transpose permutation must keep the batch axis first")
	}
	l := qnet.Layer{Kind: qnet.Transpose, In: x.shape, InQ: x.q, Perm: [3]int{0, 1, 2}}
	for a := 1; a < r; a++ {
		if perm[a] < 1 || perm[a] >= int64(r) {
			return c.fail("transpose permutation out of range")
		}
		l.Perm[a+3-r] = int(perm[a]) + 3 - r
	}
	outIdx, os, oq, err := c.output(o)
	if err != nil {
		return err
	}
	if oq != x.q {
		return c.fail("transpose must keep the quantisation")
	}
	l.Out, l.OutQ = os, oq
	return c.emit(l, outIdx, x.from) // emit checks Perm (a permutation) against Out
}
