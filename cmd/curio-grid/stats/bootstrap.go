package main

import (
	"hash/fnv"
	"math"
	"math/rand/v2"
	"sort"
)

// BootstrapSeed is the fixed seed of every bootstrap in this program (pre-registered: the confidence intervals are reproducible).
// Each interval derives its own stream from it and the interval's label, so an interval does not depend on which others were computed.
const BootstrapSeed uint64 = 20261229

// Resamples is the number of bootstrap resamples (design 5.4).
const Resamples = 10000

// CI is a two-sided 95% percentile interval.
type CI struct{ Lo, Hi float64 }

// rng returns the stream of the interval with this label.
func rng(label string) *rand.Rand {
	h := fnv.New64a()
	h.Write([]byte(label))
	return rand.New(rand.NewPCG(BootstrapSeed, h.Sum64()))
}

// Percentile is the q-th percentile (0..100) of v by linear interpolation between order statistics, as numpy.percentile does.
func Percentile(v []float64, q float64) float64 {
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	pos := q / 100 * float64(len(s)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	return s[lo] + (s[hi]-s[lo])*(pos-float64(lo))
}

// Median is the median of v.
func Median(v []float64) float64 { return Percentile(v, 50) }

// Mean is the arithmetic mean of v.
func Mean(v []float64) float64 {
	var s float64
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

// IQM is the interquartile mean: the mean of the values left after cutting int(0.25*n) from each end of the sorted
// values, which is scipy.stats.trim_mean(v, 0.25).
func IQM(v []float64) float64 {
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	cut := int(0.25 * float64(len(s)))
	return Mean(s[cut : len(s)-cut])
}

// BootstrapIndices is the percentile bootstrap of stat over the n units (seeds): it draws Resamples index lists of n
// units with replacement, in the stream of label, and returns the 2.5th and 97.5th percentiles of stat over them. A
// statistic of paired samples uses the same indices for both arms, so the pairing is kept.
func BootstrapIndices(label string, n int, stat func(idx []int) float64) CI {
	r := rng(label)
	idx := make([]int, n)
	out := make([]float64, Resamples)
	for b := range out {
		for i := range idx {
			idx[i] = r.IntN(n)
		}
		out[b] = stat(idx)
	}
	return CI{Percentile(out, 2.5), Percentile(out, 97.5)}
}

// pick returns v at the indices idx.
func pick(v []float64, idx []int, buf []float64) []float64 {
	buf = buf[:0]
	for _, i := range idx {
		buf = append(buf, v[i])
	}
	return buf
}

// MedianDiffCI is the median of the paired differences x - y and its bootstrap interval, resampling seeds.
func MedianDiffCI(label string, x, y []float64) (float64, CI) {
	d := make([]float64, len(x))
	for i := range d {
		d[i] = x[i] - y[i]
	}
	var buf []float64
	return Median(d), BootstrapIndices(label, len(d), func(idx []int) float64 {
		buf = pick(d, idx, buf)
		return Median(buf)
	})
}

// RelativeDiffCI is (mean(x) - mean(y)) / mean(y) over the seeds and its bootstrap interval, resampling seeds in pairs
// (the statistic of the H1 coverage non-inferiority check: x is T, y is B1).
func RelativeDiffCI(label string, x, y []float64) (float64, CI) {
	rel := func(xs, ys []float64) float64 { return (Mean(xs) - Mean(ys)) / Mean(ys) }
	var bx, by []float64
	return rel(x, y), BootstrapIndices(label, len(x), func(idx []int) float64 {
		bx, by = pick(x, idx, bx), pick(y, idx, by)
		return rel(bx, by)
	})
}

// StratifiedIQMCI is the interquartile mean of the values of all strata pooled and its stratified bootstrap interval: every
// resample draws, within each stratum, as many values with replacement as the stratum has (Agarwal et al. 2021).
func StratifiedIQMCI(label string, strata [][]float64) (float64, CI) {
	var pooled []float64
	for _, s := range strata {
		pooled = append(pooled, s...)
	}
	r := rng(label)
	out := make([]float64, Resamples)
	buf := make([]float64, 0, len(pooled))
	for b := range out {
		buf = buf[:0]
		for _, s := range strata {
			for range s {
				buf = append(buf, s[r.IntN(len(s))])
			}
		}
		out[b] = IQM(buf)
	}
	return IQM(pooled), CI{Percentile(out, 2.5), Percentile(out, 97.5)}
}
