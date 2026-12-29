package main

import (
	"errors"
	"math"
	"sort"
)

// PageResult is the outcome of Page's L test for an ordered alternative.
type PageResult struct {
	Blocks, Columns int
	L               float64
	P               float64 // one-sided: the columns increase in the order given
	Exact           bool
}

// maxPageColumns and maxPageBlocks bound the exact null distribution, which is built from the k! orderings of one block.
const (
	maxPageColumns = 8
	maxPageBlocks  = 100
)

// PageL is Page's L test of the alternative that the columns of data increase from the first to the last. data[b] is
// block b (a seed), one value per column (a condition), in the order the alternative predicts to increase. L is the sum over
// the columns of the column's position (1..k) times the sum of its within-block ranks (the smallest value of a block
// has rank 1). The p-value is the probability, under the hypothesis that every ordering within a block is equally likely,
// of an L at least as large: exact when no block has ties and there are at most 8 columns and 100 blocks, otherwise the
// normal approximation of Page (1963), mean n*k*(k+1)^2/4 and variance n*k^2*(k+1)^2*(k-1)/144 for n blocks and k columns, which is
// what scipy.stats.page_trend_test(method="asymptotic") computes. Ties get average ranks.
func PageL(data [][]float64) (PageResult, error) {
	n := len(data)
	if n == 0 {
		return PageResult{}, errors.New("page: no blocks")
	}
	k := len(data[0])
	if k < 3 {
		return PageResult{}, errors.New("page: needs at least 3 columns")
	}
	colRank := make([]float64, k)
	ties := false
	for _, row := range data {
		if len(row) != k {
			return PageResult{}, errors.New("page: blocks of different lengths")
		}
		for _, v := range row {
			if math.IsNaN(v) {
				return PageResult{}, errors.New("page: a block holds NaN")
			}
		}
		ranks, tieTerm := averageRanks(row)
		if tieTerm != 0 {
			ties = true
		}
		for j, r := range ranks {
			colRank[j] += r
		}
	}
	res := PageResult{Blocks: n, Columns: k}
	for j, s := range colRank {
		res.L += float64(j+1) * s
	}
	if !ties && k <= maxPageColumns && n <= maxPageBlocks {
		res.Exact = true
		res.P = pageExactSF(res.L, n, k)
		return res, nil
	}
	res.P = pageAsymptoticSF(res.L, n, k)
	return res, nil
}

// pageAsymptoticSF is the normal approximation of P(L >= l) for n blocks of k columns.
func pageAsymptoticSF(l float64, n, k int) float64 {
	kf, nf := float64(k), float64(n)
	mean := nf * kf * (kf + 1) * (kf + 1) / 4
	variance := nf * kf * kf * (kf + 1) * (kf + 1) * (kf - 1) / 144
	return normalSF((l - mean) / math.Sqrt(variance))
}

// pageExactSF is P(L >= l) for n blocks of k columns: the n-fold convolution of the distribution of L over the k! orderings of one block.
func pageExactSF(l float64, n, k int) float64 {
	one := map[int]float64{}
	perm := make([]int, k)
	for i := range perm {
		perm[i] = i + 1
	}
	count := 0
	permute(perm, 0, func(p []int) {
		s := 0
		for j, r := range p {
			s += (j + 1) * r
		}
		one[s]++
		count++
	})
	for s := range one {
		one[s] /= float64(count)
	}
	dist := map[int]float64{0: 1}
	for b := 0; b < n; b++ {
		next := map[int]float64{}
		for s, p := range dist {
			for t, q := range one {
				next[s+t] += p * q
			}
		}
		dist = next
	}
	keys := make([]int, 0, len(dist))
	for s := range dist {
		keys = append(keys, s)
	}
	sort.Ints(keys)
	var sf float64
	for _, s := range keys {
		if float64(s) >= l {
			sf += dist[s]
		}
	}
	return sf
}

// permute calls f with every permutation of p (which it reorders in place).
func permute(p []int, i int, f func([]int)) {
	if i == len(p) {
		f(p)
		return
	}
	for j := i; j < len(p); j++ {
		p[i], p[j] = p[j], p[i]
		permute(p, i+1, f)
		p[i], p[j] = p[j], p[i]
	}
}
