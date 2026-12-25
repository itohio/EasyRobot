package gps

import (
	"math"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// Multilateration with four or more anchors is the least-squares solution of |x-Pi| = di. Linearised by subtracting the
// first sphere from the others: 2 (Pi-P0) . x = |Pi|^2 - |P0|^2 - di^2 + d0^2. For exact distances to anchors in general
// position that is the point itself. Checked for 4 to 8 anchors, near the origin and 6.4e6 m out (an ECEF position,
// where float32 spacing is half a metre).
func TestMultilaterationRecoversThePoint(t *testing.T) {
	defer deadline(t)()
	r := rand.New(rand.NewSource(8))
	for _, base := range []float64{0, 6.4e6} {
		for n := 4; n <= 8; n++ {
			for it := 0; it < 30; it++ {
				pts := make([]struct {
					Coord Coord
					ECEF  ECEF
				}, n)
				var anchors [][3]float64
				for i := range pts {
					a := [3]float64{base + float64(float32(r.Float64()*2000-1000)), float64(float32(r.Float64()*2000 - 1000)), float64(float32(r.Float64()*2000 - 1000))}
					anchors = append(anchors, a)
					pts[i].ECEF = ECEF(vec.Vector3D{float32(a[0]), float32(a[1]), float32(a[2])})
				}
				q := [3]float64{base + r.Float64()*1000 - 500, r.Float64()*1000 - 500, r.Float64()*1000 - 500}
				d := make([]float32, n)
				for i, a := range anchors {
					d[i] = float32(math.Sqrt((a[0]-q[0])*(a[0]-q[0]) + (a[1]-q[1])*(a[1]-q[1]) + (a[2]-q[2])*(a[2]-q[2])))
				}
				got, err := Multilateration(pts, d)
				if err != nil {
					t.Fatalf("base %g, %d anchors: %v", base, n, err)
				}
				e := math.Sqrt(math.Pow(float64(got.X())-q[0], 2) + math.Pow(float64(got.Y())-q[1], 2) + math.Pow(float64(got.Z())-q[2], 2))
				tol := 2.0
				if base != 0 {
					tol = 10
				}
				if e > tol {
					t.Fatalf("base %g, %d anchors: got %v, want %v, %.2f m off", base, n, got, q, e)
				}
			}
		}
	}
}
