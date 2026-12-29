package main

import (
	"errors"
	"math"
	"sort"
)

// Alternative is the side of a one-sided test, or both.
type Alternative int

const (
	// TwoSided tests x != y.
	TwoSided Alternative = iota
	// Greater tests x > y.
	Greater
	// Less tests x < y.
	Less
)

// maxExact is the largest number of non-zero pairs for which the exact null distribution is used.
const maxExact = 50

// WilcoxonResult is the outcome of a paired Wilcoxon signed-rank test.
type WilcoxonResult struct {
	N      int     // pairs with a non-zero difference; zero differences are dropped
	WPlus  float64 // sum of the ranks of the pairs with x > y
	WMinus float64 // sum of the ranks of the pairs with x < y
	P      float64
	Exact  bool // the p-value comes from the exact null distribution, not the normal approximation
}

// Wilcoxon is the paired Wilcoxon signed-rank test of x against y.
//
// Pairs with x == y are dropped (the "wilcox" zero method) and tied absolute differences get their average rank. The
// p-value is exact when no absolute differences tie and at most 50 pairs remain; otherwise it is the normal
// approximation with the tie correction of the variance and no continuity correction, which is what
// scipy.stats.wilcoxon(method="approx") computes.
func Wilcoxon(x, y []float64, alt Alternative) (WilcoxonResult, error) {
	if len(x) != len(y) {
		return WilcoxonResult{}, errors.New("wilcoxon: the samples are not paired (different lengths)")
	}
	var diffs []float64
	for i := range x {
		if math.IsNaN(x[i]) || math.IsNaN(y[i]) {
			return WilcoxonResult{}, errors.New("wilcoxon: a sample holds NaN")
		}
		if d := x[i] - y[i]; d != 0 {
			diffs = append(diffs, d)
		}
	}
	n := len(diffs)
	if n == 0 {
		return WilcoxonResult{}, errors.New("wilcoxon: every difference is zero")
	}
	abs := make([]float64, n)
	for i, d := range diffs {
		abs[i] = math.Abs(d)
	}
	ranks, tieTerm := averageRanks(abs)
	var r WilcoxonResult
	r.N = n
	for i, d := range diffs {
		if d > 0 {
			r.WPlus += ranks[i]
		} else {
			r.WMinus += ranks[i]
		}
	}
	if tieTerm == 0 && n <= maxExact {
		r.Exact = true
		r.P = exactP(n, r.WPlus, alt)
		return r, nil
	}
	mean := float64(n) * float64(n+1) / 4
	variance := float64(n)*float64(n+1)*float64(2*n+1)/24 - tieTerm/48
	z := (r.WPlus - mean) / math.Sqrt(variance)
	switch alt {
	case Greater:
		r.P = normalSF(z)
	case Less:
		r.P = normalSF(-z)
	default:
		r.P = math.Min(1, 2*normalSF(math.Abs(z)))
	}
	return r, nil
}

// exactP is the p-value of w = W+ under the null distribution of n distinct ranks, each positive with probability 1/2.
func exactP(n int, w float64, alt Alternative) float64 {
	counts := signedRankCounts(n)
	total := math.Ldexp(1, n)
	var le, ge float64 // P(W <= w), P(W >= w)
	for s, c := range counts {
		if float64(s) <= w {
			le += c
		}
		if float64(s) >= w {
			ge += c
		}
	}
	le, ge = le/total, ge/total
	switch alt {
	case Greater:
		return ge
	case Less:
		return le
	default:
		return math.Min(1, 2*math.Min(le, ge))
	}
}

// signedRankCounts returns, for s = 0..n(n+1)/2, the number of the 2^n sign patterns whose positive ranks sum to s.
func signedRankCounts(n int) []float64 {
	top := n * (n + 1) / 2
	counts := make([]float64, top+1)
	counts[0] = 1
	for r := 1; r <= n; r++ {
		for s := top; s >= r; s-- {
			counts[s] += counts[s-r]
		}
	}
	return counts
}

// averageRanks returns the 1-based ranks of v, ties sharing their average rank, and sum(t^3 - t) over the groups of t
// tied values.
func averageRanks(v []float64) (ranks []float64, tieTerm float64) {
	idx := make([]int, len(v))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return v[idx[a]] < v[idx[b]] })
	ranks = make([]float64, len(v))
	for i := 0; i < len(idx); {
		j := i
		for j < len(idx) && v[idx[j]] == v[idx[i]] {
			j++
		}
		avg := float64(i+j+1) / 2 // ranks i+1 .. j
		for k := i; k < j; k++ {
			ranks[idx[k]] = avg
		}
		if t := float64(j - i); t > 1 {
			tieTerm += t*t*t - t
		}
		i = j
	}
	return ranks, tieTerm
}

// normalSF is the survival function of the standard normal distribution.
func normalSF(z float64) float64 { return 0.5 * math.Erfc(z/math.Sqrt2) }
