package noise

import "testing"

// A parameter block that arrives corrupt (any words at all) must not flood an effect with events or overflow its gap multiply.
func TestApplyClampsCorruptEventParams(t *testing.T) {
	for _, bad := range []EventParams{
		{MeanQ: 0}, {MeanQ: 1}, {MeanQ: 0xFFFFFFFF}, {MeanQ: 1 << 31, Care: -5, Scale: -1, Width: 1 << 30, Cluster: 99, Win: -7},
		{MeanQ: 5000, Care: 1 << 30, Scale: 1 << 30, Win: 1 << 30},
	} {
		d := NewDust(sr, 1, 25, 2, 0.1)
		d.Apply(bad)
		if d.meanQ < minMeanQ || d.meanQ > maxMeanQ || d.clWin < 0 || d.clWin > maxWin || d.cluster < 0 || d.cluster > ClusterMax ||
			d.care < 0 || d.care >= careSteps || d.scale < 0 || d.scale > Q15One || d.width < 0 || d.width > Q15One {
			t.Errorf("%+v left the effect at meanQ %d, window %d, cluster %d, care %d, scale %d, width %d", bad, d.meanQ, d.clWin, d.cluster, d.care, d.scale, d.width)
		}
		l, r := make([]int32, 64), make([]int32, 64)
		for range 2000 { // nothing panics and the gap is always positive
			d.Process(l, r)
			if d.until <= 0 && !d.live {
				t.Fatalf("%+v: a non-positive gap %d with nothing playing", bad, d.until)
			}
		}
	}
}

// The slowest rates keep their mean gap: Pops and Scratch Rate step 0 is 0.05 /s (960,000 samples at 48 kHz), 0.01 /s is 4.8 million, and
// with Cluster 10 the parents are 7 times rarer. Nothing clamps those, and the gap's mean over many draws is the MeanQ it was given (the
// multiply is 64-bit: 2^26 x 6388 does not fit 32 bits).
func TestApplyKeepsTheSlowestRatesMeanGap(t *testing.T) {
	var sum float64
	for _, v := range expTab {
		sum += float64(v)
	}
	factor := sum / float64(len(expTab)) / 1024
	if factor < 0.99 || factor > 1.01 {
		t.Fatalf("the exponential table's mean is %.4f of 1, want 1 +-1 %%", factor)
	}
	for _, m := range []uint32{400000, 960000, 4_800_000, 6_720_000, 33_600_000, maxMeanQ} {
		d := NewDust(sr, 3, 2, 2, 0.1)
		d.Apply(EventParams{MeanQ: m, Care: 6, Scale: 1000})
		if d.meanQ != m {
			t.Fatalf("MeanQ %d was changed to %d by Apply", m, d.meanQ)
		}
		const n = 200000
		var total float64
		for range n {
			g := d.gap()
			if g <= 0 {
				t.Fatalf("MeanQ %d: a gap of %d", m, g)
			}
			total += float64(g)
		}
		if mean := total / n; mean < 0.97*float64(m)*factor || mean > 1.03*float64(m)*factor {
			t.Errorf("MeanQ %d: the mean gap is %.0f samples, want %.0f +-3 %%", m, mean, float64(m)*factor)
		}
	}
}
