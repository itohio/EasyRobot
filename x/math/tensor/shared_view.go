package tensor

import (
	"sync/atomic"

	tensorTypes "github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// refCount is a shared atomic reference counter used by all views of the same object.
type refCount struct {
	count int64
}

// SharedTensor wraps a Tensor with reference counting.
// It embeds Tensor interface to promote all methods, allowing direct calls like sharedA.Mul(...).
//
// Example usage:
//
//	sharedA := tensor.NewShared(tensor.DTFP32, tensor.NewShape(2, 3))  // Same signature as tensor.New()
//	// Or: sharedA := tensor.NewShared(tensor.DTFP32, []int{2, 3})
//	a1 := sharedA.View()
//	a2 := sharedA.View()
//	a1.Mul(...)  // Direct method call - no .Value() needed!
//	a1.Release()
//	a2.Release() // Last reference released, underlying tensor is released
type SharedTensor struct {
	tensorTypes.Tensor
	refs     *refCount
	released atomic.Bool // this wrapper has given up its reference
}

// NewShared creates a new SharedTensor with reference counting.
// It accepts the same parameters as New() for consistency.
// The initial reference count is 1.
func NewShared(dtype DataType, shape shape.Shape) *SharedTensor {
	return &SharedTensor{
		Tensor: New(dtype, shape),
		refs:   &refCount{count: 1},
	}
}

// WithRefcount wraps an existing Tensor with reference counting.
// The initial reference count is 1.
func WithRefcount(t tensorTypes.Tensor) *SharedTensor {
	return &SharedTensor{
		Tensor: t,
		refs:   &refCount{count: 1},
	}
}

// View creates a new view of the wrapped tensor.
// The view implements the Tensor interface and can be used directly.
func (s *SharedTensor) View() *TensorView {
	atomic.AddInt64(&s.refs.count, 1)
	return &TensorView{
		Tensor: s.Tensor,
		refs:   s.refs,
	}
}

// Release decrements the reference count and releases the wrapped tensor when count reaches zero.
// Safe to call multiple times (idempotent).
func (s *SharedTensor) Release() {
	// Only the first call of this wrapper, from whichever goroutine, takes its reference.
	if !s.released.CompareAndSwap(false, true) {
		return // already released
	}
	if s.refs == nil {
		return
	}
	if atomic.AddInt64(&s.refs.count, -1) == 0 {
		s.Tensor.Release()
		s.refs = nil
	}
}

// TensorView is an independent view of a SharedTensor.
// It embeds Tensor interface to promote all methods, allowing direct calls like view.Mul(...).
type TensorView struct {
	tensorTypes.Tensor
	refs     *refCount
	released atomic.Bool // this view has given up its reference
}

// Release decrements the reference count and releases the wrapped tensor when count reaches zero.
// Safe to call multiple times (idempotent).
func (v *TensorView) Release() {
	// Only the first call of this view, from whichever goroutine, takes its reference.
	if !v.released.CompareAndSwap(false, true) {
		return // already released
	}
	if v.refs == nil {
		return
	}
	if atomic.AddInt64(&v.refs.count, -1) == 0 {
		v.Tensor.Release()
		v.refs = nil
	}
}

// Note: SharedTensor and TensorView shadow the View() method from the Tensor interface,
// so they don't fully satisfy the Tensor interface. This is intentional - they are
// wrapper types that provide reference counting. All other Tensor methods are promoted
// via embedding and can be called directly (e.g., sharedA.Mul(...)).
