package main

import (
	"math"
	"testing"
)

// Reference values were computed offline with scipy 1.18.1 / numpy 2.5.3 (Python 3), the call is given with each case.
// Holm's expected values are derived by hand from the method's definition (Holm 1979; R's p.adjust(method="holm")).

func near(t *testing.T, name string, got, want, tol float64) {
	t.Helper()
	if math.IsNaN(got) || math.Abs(got-want) > tol {
		t.Errorf("%s = %.12g, want %.12g (tolerance %g)", name, got, want, tol)
	}
}

// scipy.stats.wilcoxon(d, alternative=..., method="exact") on the 15 differences of the scipy documentation's example
// (Wilcoxon 1945; Cureton 1967): W+ is 96, W- is 24.
func TestWilcoxonExactDocumentationExample(t *testing.T) {
	d := []float64{6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75}
	zero := make([]float64, len(d))
	for _, c := range []struct {
		alt  Alternative
		want float64
	}{{TwoSided, 0.041259765625}, {Greater, 0.0206298828125}, {Less, 0.982330322265625}} {
		r, err := Wilcoxon(d, zero, c.alt)
		if err != nil {
			t.Fatal(err)
		}
		if !r.Exact || r.N != 15 || r.WPlus != 96 || r.WMinus != 24 {
			t.Fatalf("alt %d: %+v, want exact, n=15, W+=96, W-=24", c.alt, r)
		}
		near(t, "p", r.P, c.want, 1e-12)
	}
}

// scipy.stats.wilcoxon(x, y, alternative=..., method="exact") on twelve pairs without ties: W+ = 69, W- = 9.
func TestWilcoxonExactPairs(t *testing.T) {
	x := []float64{1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30, 2.2, 0.9, 1.4}
	y := []float64{0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29, 1.7, 1.1, 0.6}
	for _, c := range []struct {
		alt  Alternative
		want float64
	}{{TwoSided, 0.01611328125}, {Greater, 0.008056640625}, {Less, 0.993896484375}} {
		r, err := Wilcoxon(x, y, c.alt)
		if err != nil {
			t.Fatal(err)
		}
		if !r.Exact || r.WPlus != 69 || r.WMinus != 9 {
			t.Fatalf("%+v, want exact, W+=69, W-=9", r)
		}
		near(t, "p", r.P, c.want, 1e-12)
	}
}

// scipy.stats.wilcoxon(a, b, alternative=..., method="approx", correction=False, zero_method="wilcox"): fourteen pairs of which
// five tie (zero difference, dropped) and the rest have tied absolute differences, so the normal approximation with
// the tie correction is used. 9 pairs remain; W+ = 43.5, W- = 1.5.
func TestWilcoxonTiesAndZerosUseTheCorrectedNormalApproximation(t *testing.T) {
	a := []float64{5, 3, 4, 4, 6, 2, 7, 3, 5, 5, 4, 6, 1, 8}
	b := []float64{4, 3, 2, 4, 3, 2, 5, 1, 5, 2, 4, 3, 2, 4}
	for _, c := range []struct {
		alt  Alternative
		want float64
	}{{TwoSided, 0.012150534020094899}, {Greater, 0.0060752670100474495}, {Less, 0.9939247329899525}} {
		r, err := Wilcoxon(a, b, c.alt)
		if err != nil {
			t.Fatal(err)
		}
		if r.Exact || r.N != 9 || r.WPlus != 43.5 || r.WMinus != 1.5 {
			t.Fatalf("%+v, want approximate, n=9, W+=43.5, W-=1.5", r)
		}
		near(t, "p", r.P, c.want, 1e-12)
	}
}

func TestWilcoxonRefusesUnpairedAndAllZeroInput(t *testing.T) {
	if _, err := Wilcoxon([]float64{1, 2}, []float64{1}, TwoSided); err == nil {
		t.Error("different lengths: want an error")
	}
	if _, err := Wilcoxon([]float64{1, 2}, []float64{1, 2}, TwoSided); err == nil {
		t.Error("all differences zero: want an error")
	}
	if _, err := Wilcoxon([]float64{math.NaN(), 2}, []float64{1, 1}, TwoSided); err == nil {
		t.Error("NaN: want an error")
	}
}

// Holm 1979 by hand: p = 0.01, 0.04, 0.03, 0.005 sorted is 0.005, 0.01, 0.03, 0.04, times 4, 3, 2, 1 is 0.02, 0.03, 0.06,
// 0.04; the running maximum makes the last 0.06. In the order given: 0.03, 0.06, 0.06, 0.02. A product over 1 is
// capped at 1.
func TestHolm(t *testing.T) {
	got := Holm([]float64{0.01, 0.04, 0.03, 0.005})
	for i, want := range []float64{0.03, 0.06, 0.06, 0.02} {
		near(t, "holm", got[i], want, 1e-12)
	}
	got = Holm([]float64{0.4, 0.5, 0.02})
	for i, want := range []float64{0.8, 0.8, 0.06} {
		near(t, "holm capped and monotone", got[i], want, 1e-12)
	}
	if got := Holm([]float64{0.9, 0.8}); got[0] != 1 || got[1] != 1 {
		t.Errorf("Holm(0.9, 0.8) = %v, want both capped at 1", got)
	}
}

var pageData = [][]float64{
	{0.31, 0.35, 0.52}, {0.22, 0.41, 0.39}, {0.18, 0.20, 0.55}, {0.40, 0.33, 0.61},
	{0.12, 0.19, 0.30}, {0.27, 0.44, 0.43}, {0.35, 0.38, 0.70}, {0.09, 0.25, 0.34},
}

// scipy.stats.page_trend_test(data, method="exact") and method="asymptotic" on 8 blocks of 3 columns without ties: L = 109.
func TestPageLExactAndAsymptotic(t *testing.T) {
	r, err := PageL(pageData)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Exact || r.L != 109 || r.Blocks != 8 || r.Columns != 3 {
		t.Fatalf("%+v, want exact, L=109, 8 blocks, 3 columns", r)
	}
	near(t, "exact p", r.P, 0.0003530568891937204, 1e-12)
	near(t, "asymptotic p", pageAsymptoticSF(109, 8, 3), 0.000577025042390766, 1e-12)
}

// The same data with a tie in block 0 and in block 3: average ranks and the asymptotic p, as
// scipy.stats.page_trend_test(data2, method="asymptotic"): L = 106.
func TestPageLWithTiesIsAsymptotic(t *testing.T) {
	data := make([][]float64, len(pageData))
	for i := range data {
		data[i] = append([]float64(nil), pageData[i]...)
	}
	data[0][1] = data[0][0]
	data[3][2] = data[3][1]
	r, err := PageL(data)
	if err != nil {
		t.Fatal(err)
	}
	if r.Exact || r.L != 106 {
		t.Fatalf("%+v, want asymptotic, L=106", r)
	}
	near(t, "p", r.P, 0.006209665325776134, 1e-12)
}

// A trend in the other direction is not evidence for the stated one.
func TestPageLDecreasingColumnsGiveALargeP(t *testing.T) {
	rev := make([][]float64, len(pageData))
	for i, row := range pageData {
		rev[i] = []float64{row[2], row[1], row[0]}
	}
	r, err := PageL(rev)
	if err != nil {
		t.Fatal(err)
	}
	if r.P < 0.99 {
		t.Errorf("p = %g for columns that decrease, want near 1", r.P)
	}
}

func TestPageLRefusesTooFewColumns(t *testing.T) {
	if _, err := PageL([][]float64{{1, 2}}); err == nil {
		t.Error("two columns: want an error")
	}
}

// scipy.stats.trim_mean(v, 0.25).
func TestIQMAndPercentile(t *testing.T) {
	v := []float64{3.1, 0.2, 5.5, 2.2, 9.9, 4.4, 1.0, 7.3, 6.6, 2.8}
	near(t, "iqm of 10", IQM(v), 4.1000000000000005, 1e-12)
	near(t, "iqm of 13", IQM([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}), 7, 1e-12)
	// numpy.percentile(v, [2.5, 50, 97.5])
	near(t, "p2.5", Percentile(v, 2.5), 0.38, 1e-12)
	near(t, "median", Median(v), 3.75, 1e-12)
	near(t, "p97.5", Percentile(v, 97.5), 9.315, 1e-12)
}

// scipy.stats.bootstrap((d,), np.median, n_resamples=100000, method="percentile", confidence_level=0.95) gives
// (0.4, 1.35) for seeds 1, 2 and 3; the median is 0.85. The percentile bootstrap of a median of 12 values takes few values, so
// 10,000 resamples reach the same ends.
func TestMedianDiffCIMatchesScipyBootstrap(t *testing.T) {
	d := []float64{0.8, -0.2, 1.5, 0.3, 2.2, 0.9, -0.4, 1.1, 0.6, 1.7, 0.5, 1.2}
	m, ci := MedianDiffCI("test median", d, make([]float64, len(d)))
	near(t, "median", m, 0.85, 1e-12)
	near(t, "lo", ci.Lo, 0.4, 0.06)
	near(t, "hi", ci.Hi, 1.35, 0.06)
}

// numpy: 400,000 paired resamples of ten seeds give the 95% interval (-0.01735776, 0.04103053) around 0.01272016.
func TestRelativeDiffCIMatchesAnIndependentBootstrap(t *testing.T) {
	x := []float64{102, 95, 110, 98, 105, 120, 99, 101, 97, 108}
	y := []float64{100, 100, 104, 103, 99, 112, 98, 107, 96, 103}
	r, ci := RelativeDiffCI("test relative", x, y)
	near(t, "ratio", r, 0.012720156555772966, 1e-12)
	near(t, "lo", ci.Lo, -0.01735776, 0.003)
	near(t, "hi", ci.Hi, 0.04103053, 0.003)
}

// numpy/scipy: IQM of the two strata pooled is 4.76; 200,000 stratified resamples give (4.17, 5.39).
func TestStratifiedIQMCIMatchesAnIndependentBootstrap(t *testing.T) {
	s1 := []float64{1.0, 2.2, 3.1, 4.8, 5.0, 0.4, 2.9, 3.3, 1.7, 2.5}
	s2 := []float64{5.0, 6.1, 7.7, 6.6, 5.9, 8.2, 6.0, 7.1, 5.5, 9.0}
	m, ci := StratifiedIQMCI("test iqm", [][]float64{s1, s2})
	near(t, "iqm", m, 4.76, 1e-12)
	near(t, "lo", ci.Lo, 4.17, 0.1)
	near(t, "hi", ci.Hi, 5.39, 0.1)
}

// The intervals are reproducible: the same label gives the same interval, another label another stream.
func TestBootstrapIsDeterministicPerLabel(t *testing.T) {
	d := []float64{0.8, -0.2, 1.5, 0.3, 2.2, 0.9, -0.4, 1.1, 0.6, 1.7, 0.5, 1.2}
	z := make([]float64, len(d))
	_, a := MedianDiffCI("same", d, z)
	_, b := MedianDiffCI("same", d, z)
	if a != b {
		t.Errorf("same label: %v then %v", a, b)
	}
	x := []float64{102, 95, 110, 98, 105, 120, 99, 101, 97, 108}
	y := []float64{100, 100, 104, 103, 99, 112, 98, 107, 96, 103}
	_, c := RelativeDiffCI("one", x, y)
	_, e := RelativeDiffCI("two", x, y)
	if c == e {
		t.Errorf("different labels gave the same interval %v: the streams are not separate", c)
	}
}
