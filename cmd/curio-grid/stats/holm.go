package main

import "sort"

// Holm returns the Holm-Bonferroni adjusted p-values of p, in the order given: the smallest p is multiplied by
// m, the next by m-1, and so on; each adjusted value is at least the one before it and at most 1.
func Holm(p []float64) []float64 {
	m := len(p)
	idx := make([]int, m)
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return p[idx[a]] < p[idx[b]] })
	adj := make([]float64, m)
	var prev float64
	for rank, i := range idx {
		v := p[i] * float64(m-rank)
		if v < prev {
			v = prev
		}
		if v > 1 {
			v = 1
		}
		adj[i] = v
		prev = v
	}
	return adj
}
