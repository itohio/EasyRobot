package noise

import (
	"math"
	"testing"
)

// shapeAt is the spec's depth profile p at x, the share (0 to 1) of the way through the scratch's revolutions.
func shapeAt(p int, x float64) float64 {
	switch p {
	case 1:
		return 0.4 + 0.6*x
	case 2:
		return 1 - 0.6*x
	case 3:
		return 0.4 + 0.6*math.Sin(math.Pi*x)
	}
	return 1
}

// fitError is the RMS difference, in shares of the mean, between the hit depths (scaled to their mean) and profile p scaled to its mean.
func fitError(depth []float64, p int) float64 {
	n := len(depth)
	shape := make([]float64, n)
	var dm, sm float64
	for k := range depth {
		shape[k] = shapeAt(p, float64(k)/float64(n-1))
		dm += depth[k] / float64(n)
		sm += shape[k] / float64(n)
	}
	var e float64
	for k := range depth {
		d := depth[k]/dm - shape[k]/sm
		e += d * d
	}
	return math.Sqrt(e / float64(n))
}

// The spec's depth-profile measure on the generator, with no detector in the way: every scratch of 8 or more revolutions has hit depths
// that fit the profile it drew with an RMS error of at most 0.15 (the per-hit +-12 % is the floor, about 0.07), and all four occur.
func TestEveryScratchOfEightRevolutionsFollowsItsDepthProfile(t *testing.T) {
	s := handScratch(21, 0.5, RPM33, 0)
	seen := map[uint8]int{}
	var worst float64
	tested := 0
	for i := range 3000 {
		s.born(PlannedScratch{Dur: int32((8 + i%90) * int(s.period)), Gain: Q15One}) // 8 to 97 revolutions
		var sl *slot
		for k := range s.slots {
			if s.slots[k].live {
				sl = &s.slots[k]
			}
		}
		if sl == nil {
			t.Fatal("no scratch was born")
		}
		left, prof := int(sl.left), sl.prof
		var depth []float64
		for range left {
			s.hit(sl)
			depth = append(depth, float64(s.recent[(s.recorded-1)%recentEvents]))
			sl.play = false // the hit is not played; the next one is scheduled
		}
		sl.live, sl.play = false, false
		s.active = 0
		if left < 8 {
			continue
		}
		tested++
		seen[prof]++
		if e := fitError(depth, int(prof)); e > worst {
			worst = e
		}
		if e := fitError(depth, int(prof)); e > 0.15 {
			t.Fatalf("a scratch of %d revolutions drew profile %d and fits it with an error of %.3f (want at most 0.15)", left, prof, e)
		}
	}
	t.Logf("%d scratches of 8+ revolutions, worst fit error %.3f; profiles drawn %v", tested, worst, seen)
	if len(seen) != 4 {
		t.Errorf("only %d of the 4 profiles occurred: %v", len(seen), seen)
	}
}
