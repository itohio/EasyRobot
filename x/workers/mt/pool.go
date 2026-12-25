package mt

import (
	"fmt"
	"runtime"
	"sync"

	"github.com/itohio/EasyRobot/x/workers"
)

var (
	minParallelSize = 128 * runtime.NumCPU()
	numWorkers      = runtime.NumCPU()
)

var (
	poolOnce sync.Once
	poolErr  error
	pool     workers.WorkerPool
)

func init() {
	poolOnce.Do(func() {
		if numWorkers < 1 {
			numWorkers = 1
		}
		minParallelSize = 128 * numWorkers

		pool.Size = numWorkers
		poolErr = pool.Init()
		if poolErr != nil {
			return
		}
	})
	if poolErr != nil {
		panic(fmt.Errorf("generics/mt: initializing worker pool: %w", poolErr))
	}
}

// ShouldParallelize reports whether n items are worth splitting: n is at least 128 times the number of workers
// (runtime.NumCPU, at least 1) and there is more than one worker. The Parallel* functions and Execute do not check it;
// the caller does.
func ShouldParallelize(n int) bool {
	return n >= minParallelSize && numWorkers > 1
}

// ParallelChunks splits [0, n) into chunks, calls fn(start, end) for each on the worker pool and returns when all have
// finished. fn runs concurrently on disjoint ranges. It does nothing for n of 0 or less, and panics if the pool fails.
func ParallelChunks(n int, fn func(start, end int)) {
	if n <= 0 {
		return
	}
	Execute(n, fn)
}

// ParallelRows is ParallelChunks over rows: it calls fn(startRow, endRow) on the worker pool for disjoint row ranges of
// [0, rows) and waits. It does nothing for rows of 0 or less.
func ParallelRows(rows int, fn func(startRow, endRow int)) {
	if rows <= 0 {
		return
	}
	Execute(rows, fn)
}

// ParallelTensorChunks splits the first dimension, shape[0], into chunks and calls fn(startDim0, endDim0) for each on
// the worker pool, waiting for all. It does nothing for an empty shape or a first dimension of 0 or less.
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

// ParallelIteratorChunks is ParallelChunks over totalSize items: it calls fn(startIdx, endIdx) on the worker pool for
// disjoint ranges of [0, totalSize) and waits. It does nothing for totalSize of 0 or less.
func ParallelIteratorChunks(totalSize int, fn func(startIdx, endIdx int)) {
	if totalSize <= 0 {
		return
	}
	Execute(totalSize, fn)
}

// Execute runs fn(start, end) over disjoint chunks of [0, total) on the shared worker pool and returns when all chunks
// are done; the others in this package call it. It does nothing for total of 0 or less, and panics if the pool fails
// (its message begins "generics/mt", the package's old name).
func Execute(total int, fn func(start, end int)) {
	if err := pool.Execute(total, func(start, end int) error {
		fn(start, end)
		return nil
	}); err != nil {
		panic(fmt.Errorf("generics/mt: executing worker pool job: %w", err))
	}
}
