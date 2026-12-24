//go:build !use_mt

package workers

import (
	"reflect"
	"testing"
)

// ParallelTensorChunks must hand fn every index of dimension 0 exactly once, as the other single-threaded
// entry points do; callers rely on the work having run when it returns.
func TestParallelTensorChunksRunsEveryChunk(t *testing.T) {
	cases := []struct {
		name  string
		shape []int
		want  [][2]int
	}{
		{"vector", []int{5}, [][2]int{{0, 5}}},
		{"matrix", []int{7, 3}, [][2]int{{0, 7}}},
		{"one row", []int{1, 9}, [][2]int{{0, 1}}},
		{"empty shape", nil, nil},
		{"zero first dimension", []int{0, 4}, nil},
		{"negative first dimension", []int{-2, 4}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var got [][2]int
			ParallelTensorChunks(tc.shape, func(start, end int) {
				got = append(got, [2]int{start, end})
			})
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("ParallelTensorChunks(%v) called fn with %v, want %v", tc.shape, got, tc.want)
			}
		})
	}
}

// The chunks of ParallelTensorChunks cover [0, shape[0]) exactly once.
func TestParallelTensorChunksCoversTheRangeOnce(t *testing.T) {
	const n = 11
	seen := make([]int, n)
	ParallelTensorChunks([]int{n, 2}, func(start, end int) {
		for i := start; i < end; i++ {
			seen[i]++
		}
	})
	for i, c := range seen {
		if c != 1 {
			t.Errorf("index %d visited %d times, want 1", i, c)
		}
	}
}
