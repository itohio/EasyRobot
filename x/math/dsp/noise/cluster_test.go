package noise

import (
	"math"
	"sort"
	"testing"
)

// eventTimes runs the effect one sample at a time and returns the times of its events in seconds.
func eventTimes(e interface {
	Effect
	Events() uint32
}, seconds int) []float64 {
	l, r := make([]int32, 1), make([]int32, 1)
	var out []float64
	last := e.Events()
	for i := 0; i < seconds*sr; i++ {
		e.Process(l, r)
		if n := e.Events(); n != last {
			for range n - last {
				out = append(out, float64(i)/sr)
			}
			last = n
		}
	}
	return out
}

func gapStats(t []float64) (mean, cv float64, gaps []float64) {
	for i := 1; i < len(t); i++ {
		gaps = append(gaps, t[i]-t[i-1])
	}
	var m, v float64
	for _, g := range gaps {
		m += g / float64(len(gaps))
	}
	for _, g := range gaps {
		v += (g - m) * (g - m)
	}
	return m, math.Sqrt(v/float64(len(gaps))) / m, gaps
}

// ksExp is the Kolmogorov-Smirnov distance of the gaps from an exponential of the same mean.
func ksExp(gaps []float64, mean float64) float64 {
	g := append([]float64(nil), gaps...)
	sort.Float64s(g)
	var d float64
	for i, x := range g {
		cdf := 1 - math.Exp(-x/mean)
		d = math.Max(d, math.Max(math.Abs(cdf-float64(i)/float64(len(g))), math.Abs(float64(i+1)/float64(len(g))-cdf)))
	}
	return d
}

func clustered(rate float64, level int, win float64, seed uint32) *Dust {
	d := NewDust(sr, seed, rate, 2, 0.1)
	d.Apply(NewEventParams(sr, rate, 2, 0.1, 0).WithCluster(sr, level, win))
	return d
}

func TestClusterZeroIsPoissonOnTheDustTimingFromTheGenerator(t *testing.T) {
	const rate = 20
	b := eventTimes(clustered(rate, 0, 0.04, 5), 600)
	m, cv, gaps := gapStats(b)
	ks := ksExp(gaps, m)
	if lim := 1.36 / math.Sqrt(float64(len(gaps))); ks > lim {
		t.Errorf("Cluster 0: the gaps are not exponential: KS distance %.4f, the 5 %% limit for %d gaps is %.4f", ks, len(gaps), lim)
	}
	if cv < 0.95 || cv > 1.05 {
		t.Errorf("Cluster 0: the coefficient of variation of the gaps is %.3f, want 1 +-0.05", cv)
	}
	t.Logf("Cluster 0: %d gaps, mean %.4f s (rate %.2f /s), CV %.3f, KS %.4f (limit %.4f)", len(gaps), m, 1/m, cv, ks, 1.36/math.Sqrt(float64(len(gaps))))
}

func TestClusteringBunchesTheEventsAndKeepsTheMeanRate(t *testing.T) {
	const rate = 20
	prev := 0.0
	for _, level := range []int{0, 2, 4, 6, 10} {
		b := eventTimes(clustered(rate, level, 0.04, 7), 900)
		m, cv, _ := gapStats(b)
		if got := 1 / m; math.Abs(got-rate) > 0.08*rate {
			t.Errorf("Cluster %d: the mean rate is %.2f /s, want %d +-8 %%", level, got, rate)
		}
		if level > 0 && cv <= prev {
			t.Errorf("Cluster %d: CV %.3f is not above the previous step's %.3f", level, cv, prev)
		}
		prev = cv
		t.Logf("Cluster %d: mean rate %.2f /s, CV %.3f", level, 1/m, cv)
	}
	if prev < 1.5 {
		t.Errorf("Cluster 10 has CV %.3f, want clearly above 1.5", prev)
	}
}

func TestClusterChildrenFallInsideTheWindow(t *testing.T) {
	d := clustered(10, 6, 0.05, 9)
	for range 2000 {
		d.beginEvent()
		for k := range d.nkids {
			if d.kidOff[k] < 1 || d.kidOff[k] > int32(0.05*sr)+1 {
				t.Fatalf("child %d of %d is at %d samples: outside the %d-sample window", k, d.nkids, d.kidOff[k], int32(0.05*sr))
			}
			if k > 0 && d.kidOff[k] < d.kidOff[k-1] {
				t.Fatal("child offsets are not sorted")
			}
		}
		d.inKid = false
		d.kid, d.nkids = 0, 0
	}
}
