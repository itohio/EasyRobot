package rigidbody

import (
	"math"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// Reference: a 3D polyline in float64: the point at arc length s, the arc length of the point of the polyline nearest to q
// (brute force over fine samples of every segment, then refined on the segment), the unit tangent of the segment, and the
// curvature of the circle through three points, 1/R = 4*Area/(a*b*c).

type v3 [3]float64

func (a v3) sub(b v3) v3      { return v3{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
func (a v3) dot(b v3) float64 { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
func (a v3) norm() float64    { return math.Sqrt(a.dot(a)) }
func (a v3) lerp(b v3, t float64) v3 {
	return v3{a[0] + (b[0]-a[0])*t, a[1] + (b[1]-a[1])*t, a[2] + (b[2]-a[2])*t}
}

func toVec(p v3) vec.Vector3D { return vec.Vector3D{float32(p[0]), float32(p[1]), float32(p[2])} }

var refPath = []v3{{0, 0, 0}, {4, 0, 0}, {4, 3, 0}, {4, 3, 2}, {1, 7, 2}, {1, 7, 2}, {-3, 7, 5}}

func refPoints() []vec.Vector3D {
	out := make([]vec.Vector3D, len(refPath))
	for i, p := range refPath {
		out[i] = toVec(p)
	}
	return out
}

// pathAt returns the point and the unit tangent at arc length s of the reference polyline (zero-length segments skipped).
func pathAt(s float64) (v3, v3) {
	var run float64
	for i := 0; i+1 < len(refPath); i++ {
		a, b := refPath[i], refPath[i+1]
		l := b.sub(a).norm()
		if l == 0 {
			continue
		}
		if s <= run+l || i+2 == len(refPath) {
			t := (s - run) / l
			d := b.sub(a)
			return a.lerp(b, t), v3{d[0] / l, d[1] / l, d[2] / l}
		}
		run += l
	}
	return refPath[len(refPath)-1], v3{}
}

func pathLength() float64 {
	var s float64
	for i := 0; i+1 < len(refPath); i++ {
		s += refPath[i+1].sub(refPath[i]).norm()
	}
	return s
}

// The planner's length, and its position and tangent at arc lengths along the path (inside it, at both ends and past them),
// equal the reference polyline.
func TestPositionPlannerSamplesThePolyline(t *testing.T) {
	p, err := newPositionPlanner(refPoints())
	if err != nil {
		t.Fatal(err)
	}
	total := pathLength()
	if got := float64(p.Length()); math.Abs(got-total) > 1e-4 {
		t.Fatalf("length %v, reference %v", got, total)
	}
	for _, s := range []float64{0, 0.5, 3.999, 4, 4.001, 6, 7.5, 9, 10.5, 12.3, 14, total - 0.01, total} {
		want, wantT := pathAt(s)
		got := p.Sample(float32(s))
		for k := 0; k < 3; k++ {
			if math.Abs(float64(got.position[k])-want[k]) > 2e-4 {
				t.Fatalf("s=%v: position %v, reference %v", s, got.position, want)
			}
			if math.Abs(float64(got.tangent[k])-wantT[k]) > 2e-3 && math.Abs(s-math.Round(s)) > 0.01 {
				t.Fatalf("s=%v: tangent %v, reference %v", s, got.tangent, wantT)
			}
		}
	}
}

// Project returns the arc length of the nearest point of the polyline, for random query points around it.
func TestPositionPlannerProjectIsTheNearestArcLength(t *testing.T) {
	p, _ := newPositionPlanner(refPoints())
	total := pathLength()
	r := rand.New(rand.NewSource(43))
	for n := 0; n < 300; n++ {
		q := v3{r.Float64()*10 - 5, r.Float64()*12 - 2, r.Float64()*8 - 1}
		best, bestD := 0.0, math.MaxFloat64
		for s := 0.0; s <= total; s += total / 20000 {
			pt, _ := pathAt(s)
			if d := q.sub(pt).norm(); d < bestD {
				bestD, best = d, s
			}
		}
		got := float64(p.Project(toVec(q)))
		gp, _ := pathAt(got)
		if gd := q.sub(gp).norm(); gd > bestD+2e-3 {
			t.Fatalf("query %v: Project gave arc length %v at distance %v, the nearest is %v at distance %v", q, got, gd, best, bestD)
		}
	}
}

// Curvature is that of the circle through the path points a lookahead before, at and after the progress: on two segments
// meeting at a right angle with 2 m legs, the three points straddling the corner give 1/R of the circle through them.
func TestPositionPlannerCurvatureOfThreePoints(t *testing.T) {
	pts := []vec.Vector3D{{0, 0, 0}, {10, 0, 0}, {10, 10, 0}}
	p, _ := newPositionPlanner(pts)
	look := math.Max(20*0.01, 0.05) // the planner's step: 1% of the length, at least 0.05
	for _, s := range []float64{9, 10, 11} {
		a, _ := pathAt2(pts, s-look)
		b, _ := pathAt2(pts, s)
		c, _ := pathAt2(pts, s+look)
		ab, bc, ca := b.sub(a).norm(), c.sub(b).norm(), a.sub(c).norm()
		cross := b.sub(a)
		cc := c.sub(a)
		area := math.Abs(cross[0]*cc[1]-cross[1]*cc[0]) / 2
		want := 4 * area / (ab * bc * ca)
		if got := float64(p.Curvature(float32(s))); math.Abs(got-want) > 1e-3*math.Max(1, want) {
			t.Fatalf("s=%v: curvature %v, circle through the three points %v", s, got, want)
		}
	}
}

func pathAt2(pts []vec.Vector3D, s float64) (v3, v3) {
	var run float64
	for i := 0; i+1 < len(pts); i++ {
		a := v3{float64(pts[i][0]), float64(pts[i][1]), float64(pts[i][2])}
		b := v3{float64(pts[i+1][0]), float64(pts[i+1][1]), float64(pts[i+1][2])}
		l := b.sub(a).norm()
		if s <= run+l || i+2 == len(pts) {
			return a.lerp(b, (s-run)/l), v3{}
		}
		run += l
	}
	return v3{}, v3{}
}

// The orientation of a sample points the x axis along the tangent in the xy plane: yaw = atan2(ty, tx), a unit quaternion.
func TestOrientationFromTangentIsAYaw(t *testing.T) {
	for _, yaw := range []float64{0, 0.7, math.Pi / 2, 2.5, math.Pi - 0.01, -0.7, -2.9} {
		q := quaternionFromTangent(vec.Vector3D{float32(math.Cos(yaw)), float32(math.Sin(yaw)), 0})
		if n := math.Sqrt(float64(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3])); math.Abs(n-1) > 1e-5 {
			t.Fatalf("yaw %v: norm %v", yaw, n)
		}
		if got := float64(yawFromQuaternion(q)); math.Abs(got-yaw) > 1e-5 {
			t.Fatalf("yaw %v: recovered %v", yaw, got)
		}
	}
}
