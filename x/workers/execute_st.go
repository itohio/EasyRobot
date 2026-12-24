//go:build !use_mt

package workers

// ShouldParallelize always returns false in this single-threaded build.
func ShouldParallelize(n int) bool {
	return false
}

// ParallelChunks calls fn once, synchronously, with the whole range (0, n), even for n <= 0.
func ParallelChunks(n int, fn func(start, end int)) {
	fn(0, n)
}

// ParallelRows calls fn once, synchronously, with (0, rows), even for rows <= 0.
func ParallelRows(rows int, fn func(startRow, endRow int)) {
	fn(0, rows)
}

// ParallelTensorChunks calls fn once, synchronously, with the whole of dimension 0: (0, shape[0]). It does
// nothing for an empty shape or shape[0] <= 0, as the multi-threaded build does.
func ParallelTensorChunks(shape []int, fn func(startDim0, endDim0 int)) {
	if len(shape) == 0 || shape[0] <= 0 {
		return
	}
	fn(0, shape[0])
}

// ParallelIteratorChunks calls fn once, synchronously, with (0, totalSize).
func ParallelIteratorChunks(totalSize int, fn func(startIdx, endIdx int)) {
	fn(0, totalSize)
}

// Execute calls fn once, synchronously, with (0, total).
func Execute(total int, fn func(start, end int)) {
	fn(0, total)
}
