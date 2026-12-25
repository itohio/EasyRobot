// Transpose and Permute.

package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	types1 "github.com/itohio/EasyRobot/x/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Transpose transposes tensor dimensions. Currently supports 2D transpose.
// Transpose transposes dimensions (matches tf.transpose).
// For 2D: [M, N] → [N, M] (swaps last two dimensions if no dims provided)
// For 4D+: uses Permute to rearrange dimensions
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Transpose(dst types.Tensor, dims []int) types.Tensor {
	if t.shape == nil {
		return nil
	}

	shape := t.Shape()
	rank := shape.Rank()

	// Handle default dims for 2D
	if len(dims) == 0 {
		if rank == 2 {
			// Default: swap last two dimensions
			dims = []int{1, 0}
		} else if rank >= 2 {
			// Default: swap last two dimensions
			dims = make([]int, rank)
			for i := 0; i < rank-2; i++ {
				dims[i] = i
			}
			dims[rank-2] = rank - 1
			dims[rank-1] = rank - 2
		} else {
			panic(fmt.Sprintf("tensor.Transpose: need at least 2 dimensions, got %d", rank))
		}
	}

	// Use Permute for all cases - it uses optimized fp32.ElemCopy with stride-based copying
	// Permute already handles dst parameter efficiently, so pass it directly
	return t.Permute(dst, dims)
}

// Permute permutes dimensions according to the provided permutation
// dims: permutation of [0, 1, 2, ..., rank-1]
// Example: Permute([]int{1, 0, 2, 3}) swaps dimensions 0 and 1 in a 4D tensor
func (t Tensor) Permute(dst types.Tensor, dims []int) types.Tensor {
	if t.shape == nil {
		return nil
	}

	sh := t.Shape()
	rank := sh.Rank()

	if len(dims) != rank {
		panic(fmt.Sprintf("tensor.Permute: permutation length %d must match tensor rank %d", len(dims), rank))
	}

	// Validate permutation
	// Use slice instead of map for better performance on small ranks (common case)
	if rank <= 32 {
		// Fast path: use slice for ranks <= 32 (avoids map allocation overhead)
		used := make([]bool, rank)
		for i, d := range dims {
			if d < 0 || d >= rank {
				panic(fmt.Sprintf("tensor.Permute: invalid dimension %d at position %d (rank %d)", d, i, rank))
			}
			if used[d] {
				panic(fmt.Sprintf("tensor.Permute: duplicate dimension %d in permutation", d))
			}
			used[d] = true
		}
	} else {
		// Fallback to map for large ranks (rare case)
		used := make(map[int]bool, rank)
		for i, d := range dims {
			if d < 0 || d >= rank {
				panic(fmt.Sprintf("tensor.Permute: invalid dimension %d at position %d (rank %d)", d, i, rank))
			}
			if used[d] {
				panic(fmt.Sprintf("tensor.Permute: duplicate dimension %d in permutation", d))
			}
			used[d] = true
		}
	}

	// Compute permuted shape
	newShape := make(shape.Shape, rank)
	for i, d := range dims {
		newShape[i] = sh[d]
	}

	// Handle destination
	if IsNil(dst) {
		// Create zero-copy view with permuted strides
		// Get original strides - use Strides(nil) to get stored strides directly (no copy)
		origStrides := t.Strides(nil)

		// Compute permuted strides (reorder strides according to dims)
		var newStridesStatic [shape.MAX_DIMS]int
		newStrides := newStridesStatic[:rank]
		for i, d := range dims {
			newStrides[i] = origStrides[d]
		}

		// Check if permuted strides match canonical strides for new shape
		var canonicalStridesStatic [shape.MAX_DIMS]int
		canonicalStrides := shape.NewShape(newShape...).Strides(canonicalStridesStatic[:rank])
		isCanonical := true
		for i := range newStrides {
			if newStrides[i] != canonicalStrides[i] {
				isCanonical = false
				break
			}
		}

		// Store strides if they don't match canonical (non-contiguous)
		var storedStrides []int
		if !isCanonical {
			storedStrides = make([]int, rank)
			copy(storedStrides, newStrides)
		}
		// If canonical, storedStrides remains nil (contiguous)

		return Tensor{
			shape:   newShape,
			data:    t.data,        // Same backing array
			strides: storedStrides, // Permuted strides (or nil if canonical)
			offset:  t.offset,      // Same offset
			view:    t.view,        // Same view of it
		}
	}

	// Copy to dst (existing behavior)
	// Validate dst shape matches permuted shape
	if !newShape.Equal(dst.Shape()) {
		panic(fmt.Sprintf("tensor.Permute: destination shape mismatch: expected %v, got %v", newShape, dst.Shape()))
	}

	switch tData := t.Data().(type) {
	case []float32:
		resultData := types.GetTensorData[[]float32](dst)

		// Compute source and destination strides
		srcStrides := t.Strides(nil)
		var dstStridesStatic [shape.MAX_DIMS]int
		dstStrides := shape.NewShape(newShape...).Strides(dstStridesStatic[:rank])

		// Compute permuted source strides (map through permutation)
		permutedSrcStrides := make([]int, rank)
		for i, d := range dims {
			permutedSrcStrides[i] = srcStrides[d]
		}

		// Use fp32.ElemCopy with permuted strides
		types1.CastClampedStridedAny(
			resultData,
			tData,
			[]int(newShape),
			dstStrides,
			permutedSrcStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.Permute: unsupported data type: %T", tData))
	}

	return dst
}
