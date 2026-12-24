package shape

// ComputeStridesRank returns the rank (number of dimensions) of the shape.
// This is a lightweight function that avoids computing full strides when only the rank is needed.
func ComputeStridesRank(shape []int) int {
	return len(shape)
}

// ComputeStrides computes the canonical row-major strides for the given shape into dst.
// If dst is nil or shorter than the rank, the strides go into a newly allocated slice of exactly the rank.
// Example: shape [2,3,4] -> strides [12,4,1].
// Returns the slice containing the computed strides, nil for an empty shape. It works for any rank.
func ComputeStrides(dst []int, shape []int) []int {
	if len(shape) == 0 {
		return nil
	}

	rank := len(shape)
	if dst == nil || len(dst) < rank {
		dst = make([]int, rank)
	} else {
		dst = dst[:rank]
	}

	stride := 1
	for i := rank - 1; i >= 0; i-- {
		dst[i] = stride
		stride *= shape[i]
	}

	return dst
}

// SizeFromShape computes the total number of elements described by the shape.
func SizeFromShape(shape []int) int {
	size := 1
	if len(shape) == 0 {
		return 0
	}
	for _, dim := range shape {
		if dim <= 0 {
			return 0
		}
		size *= dim
	}
	return size
}

// EnsureStrides ensures strides are valid for the shape, computing canonical strides into dst if needed.
// If the provided strides match the shape rank, they are returned as-is.
// Otherwise, canonical row-major strides are computed into dst (or into a newly allocated slice if dst is nil or short).
// Returns the slice containing the valid strides.
func EnsureStrides(dst []int, strides []int, shape []int) []int {
	rank := ComputeStridesRank(shape)
	if rank == 0 {
		return nil
	}
	if len(strides) != rank {
		return ComputeStrides(dst, shape)
	}
	return strides
}

// IsContiguous reports whether the strides describe a dense row-major layout for the shape.
// It allocates nothing and works for any rank.
func IsContiguous(strides []int, shape []int) bool {
	rank := ComputeStridesRank(shape)
	if rank == 0 {
		return true
	}
	// Early exit if rank doesn't match
	if len(strides) != rank {
		return false
	}
	// Walk from the last dimension, the way ComputeStrides builds the canonical strides.
	stride := 1
	for i := rank - 1; i >= 0; i-- {
		if strides[i] != stride {
			return false
		}
		stride *= shape[i]
	}
	return true
}
