package nn

import (
	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// logitsLoss computes -sum(target * log_softmax(logits)) over the last dimension, with log_softmax(z) = z - max - log(sum(exp(z - max))):
// exact for any logits, with no epsilon floor and no underflow of a probability to 0. It keeps the tensors it works in,
// for the shape of the logits it was last run on.
type logitsLoss struct {
	shape   shape.Shape
	reduced tensor.Tensor // the max, then log(sum(exp(z - max))), over the last dimension
	keep    tensor.Tensor // reduced with the last dimension kept (size 1): shares its data
	broad   tensor.Tensor // keep broadcast to the shape of the logits
	shifted tensor.Tensor // z - max
	exp     tensor.Tensor // exp(z - max)
	logp    tensor.Tensor // log_softmax(z)
	prod    tensor.Tensor // target * logp
	absT    tensor.Tensor // |target|
	mask    tensor.Tensor // 1 where target != 0
	zeros   tensor.Tensor
	masked  tensor.Tensor // prod where target != 0, else 0
	scalar  tensor.Tensor
}

// ensure allocates the tensors for logits of the shape of x, unless they are already.
func (l *logitsLoss) ensure(x tensor.Tensor) {
	s := x.Shape()
	if l.shape != nil && l.shape.Equal(s) && l.reduced.DataType() == x.DataType() {
		return
	}
	last := s.Rank() - 1
	dt := x.DataType()
	l.shape = s.Clone()
	l.reduced = x.Max(nil, []int{last})
	kept := s.Clone()
	kept[last] = 1
	l.keep = l.reduced.Reshape(nil, kept)
	l.broad = tensor.New(dt, s)
	l.shifted = tensor.New(dt, s)
	l.exp = tensor.New(dt, s)
	l.logp = tensor.New(dt, s)
	l.prod = tensor.New(dt, s)
	l.absT = tensor.New(dt, s)
	l.mask = tensor.New(dt, s)
	l.zeros = tensor.ZerosLike(x)
	l.masked = tensor.New(dt, s)
	l.scalar = tensor.New(dt, tensor.NewShape(1))
}

// compute returns -sum(target * log_softmax(logits)) over every element. A term whose target is 0 adds 0, even where the
// logit is -Inf (a class that is masked out); a target on a class of probability 0 gives +Inf.
func (l *logitsLoss) compute(logits, target tensor.Tensor) float32 {
	l.ensure(logits)
	last := logits.Shape().Rank() - 1

	logits.Max(l.reduced, []int{last})
	l.keep.BroadcastTo(l.broad, l.shape)
	logits.Subtract(l.shifted, l.broad)

	l.shifted.Exp(l.exp)
	l.exp.Sum(l.reduced, []int{last})
	l.reduced.Log(l.reduced)
	l.keep.BroadcastTo(l.broad, l.shape)
	l.shifted.Subtract(l.logp, l.broad)

	target.Multiply(l.prod, l.logp)
	target.Abs(l.absT)
	l.absT.GreaterScalar(l.mask, 0)
	l.prod.Where(l.masked, l.mask, l.prod, l.zeros)

	return -float32(l.masked.Sum(l.scalar, nil).At(0))
}
