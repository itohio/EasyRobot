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
