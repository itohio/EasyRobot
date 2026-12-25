package gps

import (
	"math"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// Trilateration returns a point at the three given distances from the three anchors, the one of the two such points on
// the side of (P2-P1) x (P3-P1). Checked on random anchors in general position (coordinates in the hundreds of metres, so
// float32 squares stay exact enough) and points on that side; a point in the anchors' plane and distances that are
// too short to meet are also checked.
func TestTrilaterationReturnsAPointAtTheGivenDistances(t *testing.T) {
	defer deadline(t)()
	r := rand.New(rand.NewSource(4))
	rnd := func() float64 { return float64(float32(r.Float64()*1000 - 500)) }
	dist := func(a [3]float64, b [3]float64) float64 {
		return math.Sqrt((a[0]-b[0])*(a[0]-b[0]) + (a[1]-b[1])*(a[1]-b[1]) + (a[2]-b[2])*(a[2]-b[2]))
	}
	for it := 0; it < 200; it++ {
		p1, p2, p3 := [3]float64{rnd(), rnd(), rnd()}, [3]float64{rnd(), rnd(), rnd()}, [3]float64{rnd(), rnd(), rnd()}
		u := [3]float64{p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]}
		v := [3]float64{p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2]}
		n := [3]float64{u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0]}
		nn := math.Sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2])
		// skip anchors that are nearly collinear
		if nn < 0.2*math.Sqrt(u[0]*u[0]+u[1]*u[1]+u[2]*u[2])*math.Sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]) {
			continue
		}
		// the unknown point: a point of the plane plus 20 to 300 m along +n
		a, b, h := r.Float64(), r.Float64(), 20+r.Float64()*280
		q := [3]float64{}
		for k := range q {
			q[k] = p1[k] + a*u[k] + b*v[k] + h*n[k]/nn
		}
		d1, d2, d3 := dist(q, p1), dist(q, p2), dist(q, p3)
		got := Trilateration(ECEF(vec.Vector3D{float32(p1[0]), float32(p1[1]), float32(p1[2])}), ECEF(vec.Vector3D{float32(p2[0]), float32(p2[1]), float32(p2[2])}),
			ECEF(vec.Vector3D{float32(p3[0]), float32(p3[1]), float32(p3[2])}), float32(d1), float32(d2), float32(d3))
		g := [3]float64{float64(got.X()), float64(got.Y()), float64(got.Z())}
		if e := dist(g, q); e > 0.5 {
			t.Fatalf("anchors %v %v %v, point %v: got %v, %.3f m away", p1, p2, p3, q, g, e)
		}
	}
}

// Distances too short for the spheres to meet (noise on three nearly touching ranges) give the nearest point in the
// anchors' plane, not NaN.
func TestTrilaterationWithRangesThatDoNotMeet(t *testing.T) {
	defer deadline(t)()
	got := Trilateration(ECEF(vec.Vector3D{0, 0, 0}), ECEF(vec.Vector3D{1000, 0, 0}), ECEF(vec.Vector3D{0, 1000, 0}), 490, 490, 700)
	for i := 0; i < 3; i++ {
		if v := float64(got[i]); math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("got %v", got)
		}
	}
	if got.Z() != 0 {
		t.Errorf("z = %g, want 0 (in the plane)", got.Z())
	}
}
