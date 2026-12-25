package iir

import "testing"

// svfBestNearby searches the lattice within 3 steps of the rounded mantissas on each of the three axes. With the
// identity as the error form and exact coefficients that sit exactly on a lattice point, that point has cost 0 and wins,
// so each edge of the lattice (±3 on each axis) must be reachable, and a point 4 steps away must not be.
func TestSVFBestNearbyReachesEveryLatticeEdge(t *testing.T) {
	const e = 15
	const sc = float64(1 << e)
	identity := [3][3]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
	start := SVFCoeffs{M1: 1000, M2: 2000, M3: 3000}
	for _, c := range []struct {
		name       string
		d1, d2, d3 int
		want       SVFCoeffs // the start moved by (d1, d2, d3) when within 3 steps, else the nearest edge
	}{
		{"d1 -3", -3, 0, 0, SVFCoeffs{M1: 997, M2: 2000, M3: 3000}},
		{"d1 +3", 3, 0, 0, SVFCoeffs{M1: 1003, M2: 2000, M3: 3000}},
		{"d2 -3", 0, -3, 0, SVFCoeffs{M1: 1000, M2: 1997, M3: 3000}},
		{"d2 +3", 0, 3, 0, SVFCoeffs{M1: 1000, M2: 2003, M3: 3000}},
		{"d3 -3", 0, 0, -3, SVFCoeffs{M1: 1000, M2: 2000, M3: 2997}},
		{"d3 +3", 0, 0, 3, SVFCoeffs{M1: 1000, M2: 2000, M3: 3003}},
		{"all corners", -3, 3, -3, SVFCoeffs{M1: 997, M2: 2003, M3: 2997}},
		{"d1 -4 stops at the edge", -4, 0, 0, SVFCoeffs{M1: 997, M2: 2000, M3: 3000}},
		{"d3 +5 stops at the edge", 0, 0, 5, SVFCoeffs{M1: 1000, M2: 2000, M3: 3003}},
	} {
		a1 := float64(int(start.M1)+c.d1) / (1 << 15)
		a2 := float64(int(start.M2)+c.d2) / sc
		g := 8 * float64(int(start.M3)+c.d3) / sc
		got := svfBestNearby(start, identity, a1, a2, g, e)
		if got.M1 != c.want.M1 || got.M2 != c.want.M2 || got.M3 != c.want.M3 {
			t.Errorf("%s: got mantissas (%d, %d, %d), want (%d, %d, %d)", c.name, got.M1, got.M2, got.M3, c.want.M1, c.want.M2, c.want.M3)
		}
	}
}

// A lattice point outside 1..2^15-1 is skipped, so a target below the first mantissa leaves it at 1, and one above the last stops at the last (M3 is scaled by 8, so g = 2 is nearest 3 steps below).
func TestSVFBestNearbyStaysInMantissaRange(t *testing.T) {
	identity := [3][3]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
	const e = 15
	lo := svfBestNearby(SVFCoeffs{M1: 1, M2: 1, M3: 1}, identity, -1, -1, -1, e)
	if lo.M1 != 1 || lo.M2 != 1 || lo.M3 != 1 {
		t.Errorf("below the range: got (%d, %d, %d), want (1, 1, 1)", lo.M1, lo.M2, lo.M3)
	}
	const top = 1<<15 - 1
	hi := svfBestNearby(SVFCoeffs{M1: top, M2: top, M3: top}, identity, 2, 2, 2, e)
	if hi.M1 != top || hi.M2 != top || hi.M3 != top-3 { // M3 is scaled by 8: the nearest point to g = 2 within 3 steps
		t.Errorf("above the range: got (%d, %d, %d), want (%d, %d, %d)", hi.M1, hi.M2, hi.M3, top, top, top-3)
	}
}
