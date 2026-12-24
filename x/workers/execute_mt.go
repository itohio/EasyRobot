//go:build use_mt

package workers

// ShouldParallelize forwards to mt.ShouldParallelize (the multi-threaded build, tag use_mt).
func ShouldParallelize(n int) bool {
	mt.ShouldParallelize(n)
}

// ParallelChunks forwards to mt.ParallelChunks, which runs nothing for n <= 0 and otherwise splits [0, n) over the worker pool.
func ParallelChunks(n int, fn func(start, end int)) {
	mt.ParallelChunks(n, fn)
}

// ParallelRows forwards to mt.ParallelRows, which runs nothing for rows <= 0 and otherwise splits [0, rows) over the worker pool.
func ParallelRows(rows int, fn func(startRow, endRow int)) {
	mt.ParallelRows(rows, fn)
}

// ParallelTensorChunks splits shape[0] over the pool with Execute; it does nothing for an empty shape or shape[0] <= 0.
func ParallelTensorChunks(shape []int, fn func(startDim0, endDim0 int)) {
	if len(shape) == 0 {
		return
	}
	dim0Size := shape[0]
	if dim0Size <= 0 {
		return
	}
	Execute(dim0Size, fn)
}

// ParallelIteratorChunks forwards to mt.ParallelIteratorChunks, which runs nothing for totalSize <= 0 and otherwise splits [0, totalSize) over the worker pool.
func ParallelIteratorChunks(totalSize int, fn func(startIdx, endIdx int)) {
	mt.ParallelIteratorChunks(totalSize, fn)
}

// Execute forwards to mt.Execute, which runs fn over sub-ranges of [0, total) on the worker pool and panics if the pool reports an error.
func Execute(total int, fn func(start, end int)) {
	return mt.Execute(total, fn)
}
