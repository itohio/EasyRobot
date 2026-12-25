// Reductions: sum, mean, max, min and arg-max/min.

package gorgonia

import (
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"gorgonia.org/tensor"
)

// Sum sums along specified dimensions.
func (t Tensor) Sum(dst types.Tensor, dims []int) types.Tensor {
	var result tensor.Tensor
	var err error

	if len(dims) == 0 {
		// Sum all elements
		result, err = tensor.Sum(&t.dense)
	} else {
		// Sum along specific dimensions
		result = &t.dense
		for _, dim := range dims {
			result, err = tensor.Sum(result, dim)
			if err != nil {
				panic(err)
			}
		}
	}

	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// ReduceSum is an alias for Sum.
func (t Tensor) ReduceSum(dst types.Tensor, dims []int) types.Tensor {
	return t.Sum(dst, dims)
}

// Mean computes mean along specified dimensions.
func (t Tensor) Mean(dst types.Tensor, dims []int) types.Tensor {
	// Gorgonia doesn't have a Mean function, implement it using Sum / size
	sum := t.Sum(nil, dims).(Tensor)

	// Calculate the size of the reduced dimensions
	totalSize := float64(t.Size())
	if len(dims) > 0 {
		reducedSize := 1
		shape := t.Shape()
		for _, dim := range dims {
			reducedSize *= shape[dim]
		}
		totalSize = float64(reducedSize)
	}

	// Divide sum by size to get mean
	result := sum.DivScalar(nil, totalSize).(Tensor)

	if dst != nil {
		return dst.(Tensor).Copy(result)
	}
	return result
}

// ReduceMean is an alias for Mean.
func (t Tensor) ReduceMean(dst types.Tensor, dims []int) types.Tensor {
	return t.Mean(dst, dims)
}

// Max computes maximum along specified dimensions.
func (t Tensor) Max(dst types.Tensor, dims []int) types.Tensor {
	// gorgonia doesn't have a Max reduction function in the tensor package
	// This would need to be implemented manually
	panic("gorgonia.Tensor.Max: not implemented")
}

// ReduceMax is an alias for Max.
func (t Tensor) ReduceMax(dst types.Tensor, dims []int) types.Tensor {
	return t.Max(dst, dims)
}

// Min computes minimum along specified dimensions.
func (t Tensor) Min(dst types.Tensor, dims []int) types.Tensor {
	// gorgonia doesn't have a Min reduction function in the tensor package
	// This would need to be implemented manually
	panic("gorgonia.Tensor.Min: not implemented")
}

// ReduceMin is an alias for Min.
func (t Tensor) ReduceMin(dst types.Tensor, dims []int) types.Tensor {
	return t.Min(dst, dims)
}

// ArgMax returns the index of the maximum element along the specified dimension.
func (t Tensor) ArgMax(dst types.Tensor, dim int) types.Tensor {
	result, err := tensor.Argmax(&t.dense, dim)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// ArgMin returns the index of the minimum element along the specified dimension.
func (t Tensor) ArgMin(dst types.Tensor, dim int) types.Tensor {
	result, err := tensor.Argmin(&t.dense, dim)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}
