// Element access object and the copy and clone operations.

package gorgonia

import (
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"gorgonia.org/tensor"
)

// element implements types.Element interface for iteration.
type element struct {
	t       Tensor
	indices []int
}

func (e *element) Get() float64 {
	return e.t.At(e.indices...)
}

func (e *element) Set(value float64) {
	e.t.SetAt(value, e.indices...)
}

// Clone creates a deep copy of the tensor.
func (t Tensor) Clone() types.Tensor {
	cloned := t.dense.Clone()
	return Tensor{dense: *cloned.(*tensor.Dense)}
}

// Copy copies data from src tensor into this tensor.
// Automatically handles conversion from eager tensors to gorgonia tensors.
func (t Tensor) Copy(src types.Tensor) types.Tensor {
	if !t.Shape().Equal(src.Shape()) {
		panic("tensor: shapes don't match for Copy")
	}

	if gSrc, ok := src.(Tensor); ok {
		// Source is also a gorgonia tensor - use native copy
		err := tensor.Copy(&t.dense, &gSrc.dense)
		if err != nil {
			panic(err)
		}
	} else {
		// Source is not a gorgonia tensor (e.g., eager_tensor)
		// Copy data directly using Data() for efficiency
		srcData := src.Data()
		dstData := t.Data()

		// Try direct type-matched copy first for better performance
		switch t.DataType() {
		case types.FP32:
			dstSlice := dstData.([]float32)
			if srcSlice, ok := srcData.([]float32); ok {
				copy(dstSlice, srcSlice)
			} else {
				// Type mismatch, fall back to element-by-element with conversion
				for i := 0; i < t.Size(); i++ {
					t.SetAt(src.At(i), i)
				}
			}
		case types.FP64:
			dstSlice := dstData.([]float64)
			if srcSlice, ok := srcData.([]float64); ok {
				copy(dstSlice, srcSlice)
			} else {
				for i := 0; i < t.Size(); i++ {
					t.SetAt(src.At(i), i)
				}
			}
		case types.INT:
			dstSlice := dstData.([]int)
			if srcSlice, ok := srcData.([]int); ok {
				copy(dstSlice, srcSlice)
			} else {
				for i := 0; i < t.Size(); i++ {
					t.SetAt(src.At(i), i)
				}
			}
		case types.INT32:
			dstSlice := dstData.([]int32)
			if srcSlice, ok := srcData.([]int32); ok {
				copy(dstSlice, srcSlice)
			} else {
				for i := 0; i < t.Size(); i++ {
					t.SetAt(src.At(i), i)
				}
			}
		case types.INT64:
			dstSlice := dstData.([]int64)
			if srcSlice, ok := srcData.([]int64); ok {
				copy(dstSlice, srcSlice)
			} else {
				for i := 0; i < t.Size(); i++ {
					t.SetAt(src.At(i), i)
				}
			}
		case types.INT16:
			dstSlice := dstData.([]int16)
			if srcSlice, ok := srcData.([]int16); ok {
				copy(dstSlice, srcSlice)
			} else {
				for i := 0; i < t.Size(); i++ {
					t.SetAt(src.At(i), i)
				}
			}
		case types.INT8:
			dstSlice := dstData.([]int8)
			if srcSlice, ok := srcData.([]int8); ok {
				copy(dstSlice, srcSlice)
			} else {
				for i := 0; i < t.Size(); i++ {
					t.SetAt(src.At(i), i)
				}
			}
		default:
			// Fallback: copy element by element
			for i := 0; i < t.Size(); i++ {
				t.SetAt(src.At(i), i)
			}
		}
	}
	return t
}
