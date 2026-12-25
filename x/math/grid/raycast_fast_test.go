package grid

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/fast"
	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// The fast ray cast takes its angles from x/math/fast's Lerp table (RayTrigSize entries) instead of math32. It is not bit for bit the exact
// cast, and these tests say exactly how it differs:
//
//   - A ray's cells are decided by integers: the Bresenham line from the start cell to the end cell, and the end cell is int(grid position +
//     direction * range in cells). Trig enters only through the direction, so a ray whose end cell is the same in both casts gives the same
//     distance, bit for bit (the distance is computed from the hit cell). Only a ray whose end point the table error moves across a cell edge
//     can differ, by up to the whole ray.
//   - The table error bounds how far the end point moves. That bound is tested for every ray, and the number of rays whose end cell moved,
//     and the number that changed the result, are pinned for fixed grids and 2,000 poses each.

// fastTrigErr is the table's worst error in sin and cos (Size1024 Lerp, x/math/fast README); a direction component is the sum of two products
// of table values, so it is within 4*fastTrigErr (plus float32 rounding).
const fastTrigErr = 4.8e-6

// fastPoses are pinPoses and seeded random ones up to 2,000 per grid.
func fastPoses(pg pinGrid) []vec.Vector {
	poses := pinPoses(pg)
	r := rand.New(rand.NewPCG(99, 1))
	w := float32(pinCells) * pinRes
	for len(poses) < 2000 {
		poses = append(poses, vec.Vector{pg.originX + r.Float32()*w, pg.originY + r.Float32()*w, (r.Float32() - 0.5) * 8})
	}
	return poses
}

// endCell is the Bresenham end cell rayCastHeading computes for ray i of rd from pose.
func endCell(rd *RayDirections, i int, pose vec.Vector, res, ox, oy, maxR float32) (x, y int, ex, ey float32) {
	cosH, sinH := rd.headingSinCos(pose[2])
	dirX := rd.cosAngles[i]*cosH - rd.sinAngles[i]*sinH
	dirY := rd.sinAngles[i]*cosH + rd.cosAngles[i]*sinH
	ex = (pose[0]-ox)/res + dirX*(maxR/res)
	ey = (pose[1]-oy)/res + dirY*(maxR/res)
	return int(ex), int(ey), ex, ey
}

func TestFastDirectionsAreTheTables(t *testing.T) {
	l := fast.NewLerp(RayTrigSize)
	angles := pinAngles()
	fastRD, exact := NewRayDirectionsFast(angles, l), NewRayDirections(angles)
	differ := 0
	for i, a := range angles {
		s, c := l.SinCos(a)
		if fastRD.sinAngles[i] != s || fastRD.cosAngles[i] != c {
			t.Errorf("angle %d (%v): direction %v,%v, the table gives %v,%v", i, a, fastRD.cosAngles[i], fastRD.sinAngles[i], c, s)
		}
		if exact.sinAngles[i] != math32.Sin(a) || exact.cosAngles[i] != math32.Cos(a) {
			t.Errorf("angle %d: NewRayDirections is no longer math32's", i)
		}
		if fastRD.sinAngles[i] != exact.sinAngles[i] {
			differ++
		}
		if d := math.Abs(float64(fastRD.sinAngles[i] - exact.sinAngles[i])); d > fastTrigErr {
			t.Errorf("angle %d: sin %g off the exact by %g, over the table's %g", i, fastRD.sinAngles[i], d, fastTrigErr)
		}
	}
	if differ == 0 {
		t.Error("the fast directions equal the exact ones everywhere: the test cannot tell the tables from math32")
	}
}

func TestFastHeadingIsTheTable(t *testing.T) {
	l := fast.NewLerp(RayTrigSize)
	fastRD, exact := NewRayDirectionsFast(vec.Vector{0}, l), NewRayDirections(vec.Vector{0})
	for _, h := range []float32{0, 0.3, -7.5, 100, 2*math.Pi - 0.01, 1e5} {
		s, c := l.SinCos(h)
		if gc, gs := fastRD.headingSinCos(h); gc != c || gs != s {
			t.Errorf("heading %v: %v,%v, the table gives %v,%v", h, gc, gs, c, s)
		}
		if gc, gs := exact.headingSinCos(h); gc != math32.Cos(h) || gs != math32.Sin(h) {
			t.Errorf("heading %v: the exact directions no longer use math32", h)
		}
	}
}

// wantFast: per grid, over 2,000 poses of the 40 angles of pinAngles (80,000 rays): the rays whose end cell moved (the same on every grid:
// it is decided by the pose and the angle, not the map), the rays whose distance changed (always among those: 0.005 % to 0.009 %), and the
// GetOccupancyReadings values that changed.
//
// The counts are per GOARCH, for the reason given with archGolden: the end cell is int(grid position + direction * range), and on amd64 the
// unfused direction puts the end point of 73 rays, not 66, on the other side of an edge from the table's.
var wantFast = map[string]map[string]struct{ moved, dist, occ int }{
	"arm64": {
		"empty":     {66, 0, 0},
		"room":      {66, 4, 5},
		"cluttered": {66, 7, 3},
	},
	"amd64": {
		"empty":     {73, 0, 0},
		"room":      {73, 4, 5},
		"cluttered": {73, 8, 3},
	},
}

func TestFastCastMatchesTheExactCastCells(t *testing.T) {
	wantFast := archGolden(t, wantFast)
	l := fast.NewLerp(RayTrigSize)
	angles := pinAngles()
	for _, name := range []string{"empty", "room", "cluttered"} {
		pg := pinMakeGrid(name)
		exact, fastRD := NewRayDirections(angles), NewRayDirectionsFast(angles, l)
		poses := fastPoses(pg)
		dstE, dstF := make(vec.Vector, len(angles)), make(vec.Vector, len(angles))
		rays, moved, dist, occ := 0, 0, 0, 0
		bound := float64(4 * fastTrigErr * pinRange / pinRes) // how far the end point moves, in cells
		for _, pose := range poses {
			RayCastAllOptimized(pose, exact, pg.cells, pinRes, pg.originX, pg.originY, pinRange, dstE)
			RayCastAllOptimized(pose, fastRD, pg.cells, pinRes, pg.originX, pg.originY, pinRange, dstF)
			occE := GetOccupancyReadings(pose, angles, pg.cells, pinRes, pg.originX, pg.originY, pinRange, exact)
			occF := GetOccupancyReadings(pose, angles, pg.cells, pinRes, pg.originX, pg.originY, pinRange, fastRD)
			for i := range angles {
				rays++
				xe, ye, fxe, fye := endCell(exact, i, pose, pinRes, pg.originX, pg.originY, pinRange)
				xf, yf, fxf, fyf := endCell(fastRD, i, pose, pinRes, pg.originX, pg.originY, pinRange)
				// the end point moves by no more than the table's error times the range in cells
				if d := math.Max(math.Abs(float64(fxe-fxf)), math.Abs(float64(fye-fyf))); d > bound {
					t.Fatalf("%s: pose %v ray %d: the end point moved %g cells, over the bound %g", name, pose, i, d, bound)
				}
				// one ray alone takes the same table heading as the scan
				if one := RayCastOptimized(pose, i, fastRD, pg.cells, pinRes, pg.originX, pg.originY, pinRange); math.Float32bits(one) != math.Float32bits(dstF[i]) {
					t.Fatalf("%s: pose %v ray %d: RayCastOptimized gives %v, the scan %v", name, pose, i, one, dstF[i])
				}
				endMoved := xe != xf || ye != yf
				if endMoved {
					moved++
				}
				if math.Float32bits(dstE[i]) != math.Float32bits(dstF[i]) {
					dist++
					if !endMoved {
						t.Fatalf("%s: pose %v ray %d: the same end cell (%d,%d) and the distances %v and %v", name, pose, i, xe, ye, dstE[i], dstF[i])
					}
				}
				if occE[i] != occF[i] {
					occ++
					// a reading differs only if the distance did, or the hit point lies on a cell edge (it is read at the point, not the cell)
					if math.Float32bits(dstE[i]) == math.Float32bits(dstF[i]) && !nearEdge(exact, i, pose, dstE[i], pg) {
						t.Fatalf("%s: pose %v ray %d: reading %v and %v at the same distance %v, and the hit point is not at a cell edge", name, pose, i, occE[i], occF[i], dstE[i])
					}
				}
			}
		}
		want := wantFast[name]
		if moved != want.moved || dist != want.dist || occ != want.occ {
			t.Errorf("%s: of %d rays %d moved their end cell, %d changed distance, %d changed reading; pinned %d, %d, %d", name, rays, moved, dist, occ, want.moved, want.dist, want.occ)
		}
	}
}

// nearEdge reports whether ray i's hit point, at distance d from pose, lies within 1e-3 of a cell edge in either coordinate.
func nearEdge(rd *RayDirections, i int, pose vec.Vector, d float32, pg pinGrid) bool {
	if d >= pinRange {
		return false
	}
	cosH, sinH := rd.headingSinCos(pose[2])
	dirX := rd.cosAngles[i]*cosH - rd.sinAngles[i]*sinH
	dirY := rd.sinAngles[i]*cosH + rd.cosAngles[i]*sinH
	for _, g := range []float32{(pose[0] + dirX*d - pg.originX) / pinRes, (pose[1] + dirY*d - pg.originY) / pinRes} {
		f := float64(g) - math.Floor(float64(g))
		if f < 1e-3 || f > 1-1e-3 {
			return true
		}
	}
	return false
}

// RayCastFast against RayCast: the same on the empty map, and on the others a ray differs only through a step that crosses a cell edge the
// other side. The counts are pinned; each differing distance is a multiple of the half-cell step.
func TestRayCastFastMatchesRayCast(t *testing.T) {
	l := fast.NewLerp(RayTrigSize)
	angles := pinAngles()
	want := archGolden(t, map[string]map[string]int{
		"arm64": {"empty": 0, "room": 8, "cluttered": 10},
		"amd64": {"empty": 0, "room": 8, "cluttered": 5},
	})
	for _, name := range []string{"empty", "room", "cluttered"} {
		pg := pinMakeGrid(name)
		diff := 0
		for _, pose := range fastPoses(pg) {
			for _, a := range angles {
				e := RayCast(pose, a, pg.cells, pinRes, pg.originX, pg.originY, pinRange)
				f := RayCastFast(l, pose, a, pg.cells, pinRes, pg.originX, pg.originY, pinRange)
				if e != f {
					diff++
					if k := float64(e-f) / (pinRes / 2); math.Abs(k-math.Round(k)) > 1e-3 && e != pinRange && f != pinRange {
						t.Errorf("%s: pose %v angle %v: %v and %v differ by %v half-cell steps", name, pose, a, e, f, k)
					}
				}
			}
		}
		if diff != want[name] {
			t.Errorf("%s: %d rays differ, pinned %d", name, diff, want[name])
		}
	}
	// a pose of fewer than three numbers, and one outside the map, return maxRange as RayCast does
	pg := pinMakeGrid("room")
	for _, pose := range []vec.Vector{{4, 4}, {-5, 4, 0}} {
		if d := RayCastFast(l, pose, 0, pg.cells, pinRes, 0, 0, pinRange); d != pinRange {
			t.Errorf("pose %v: %v, want maxRange", pose, d)
		}
	}
}

// the exact cast stays what the pins say (the pin tests run too): NewRayDirections must not take the table.
func TestExactDirectionsHaveNoTable(t *testing.T) {
	if NewRayDirections(pinAngles()).trig != nil {
		t.Fatal("NewRayDirections holds a table: the pinned exact cast changed")
	}
}

func TestFastCastAllocatesNothing(t *testing.T) {
	l := fast.NewLerp(RayTrigSize)
	pg := pinMakeGrid("cluttered")
	angles := pinAngles()
	rd := NewRayDirectionsFast(angles, l)
	pose := vec.Vector{pg.originX + 8, pg.originY + 8, 0.7}
	dst := make(vec.Vector, len(angles))
	for name, f := range map[string]func(){
		"RayCastOptimized": func() { pinSink = RayCastOptimized(pose, 3, rd, pg.cells, pinRes, pg.originX, pg.originY, pinRange) },
		"RayCastAllOptimized": func() {
			pinSink = RayCastAllOptimized(pose, rd, pg.cells, pinRes, pg.originX, pg.originY, pinRange, dst)[0]
		},
		"RayCastFast":          func() { pinSink = RayCastFast(l, pose, 0.4, pg.cells, pinRes, pg.originX, pg.originY, pinRange) },
		"NewRayDirectionsFast": nil,
	} {
		if f == nil {
			continue
		}
		if n := testing.AllocsPerRun(50, f); n != 0 {
			t.Errorf("%s allocates %v a call", name, n)
		}
	}
	// the scan's readings vector is the one allocation, the same as the exact cast's
	exactAllocs := testing.AllocsPerRun(50, func() {
		pinSink = GetOccupancyReadings(pose, angles, pg.cells, pinRes, pg.originX, pg.originY, pinRange, NewRayDirections(angles))[0]
	})
	fastRD := rd
	fastAllocs := testing.AllocsPerRun(50, func() {
		pinSink = GetOccupancyReadings(pose, angles, pg.cells, pinRes, pg.originX, pg.originY, pinRange, fastRD)[0]
	})
	if fastAllocs != 1 || exactAllocs <= fastAllocs {
		t.Errorf("GetOccupancyReadings allocates %v with fast directions (want 1: the readings), %v with new exact ones", fastAllocs, exactAllocs)
	}
}

// Benchmarks (host): one scan on the cluttered map, as benchScan, with the table trig.
func benchFastScan(b *testing.B, rays int, occ bool) {
	pg := pinMakeGrid("cluttered")
	angles := make(vec.Vector, rays)
	for i := range angles {
		angles[i] = float32(i) * 2 * float32(math.Pi) / float32(rays)
	}
	rd := NewRayDirectionsFast(angles, fast.NewLerp(RayTrigSize))
	pose := vec.Vector{pg.originX + 8, pg.originY + 8, 0.7}
	dst := make(vec.Vector, rays)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if occ {
			pinSink = GetOccupancyReadings(pose, angles, pg.cells, pinRes, pg.originX, pg.originY, pinRange, rd)[0]
		} else {
			pinSink = RayCastAllOptimized(pose, rd, pg.cells, pinRes, pg.originX, pg.originY, pinRange, dst)[0]
		}
	}
}

func BenchmarkRayCastAllOptimizedFast36(b *testing.B)   { benchFastScan(b, 36, false) }
func BenchmarkRayCastAllOptimizedFast360(b *testing.B)  { benchFastScan(b, 360, false) }
func BenchmarkGetOccupancyReadingsFast36(b *testing.B)  { benchFastScan(b, 36, true) }
func BenchmarkGetOccupancyReadingsFast360(b *testing.B) { benchFastScan(b, 360, true) }

// One ray of RayCast and of RayCastFast on the cluttered map, the angle changing every call so the trig is not hoisted.
func benchRay(b *testing.B, f func(pose vec.Vector, a float32, g mat.Matrix, ox, oy float32) float32) {
	pg := pinMakeGrid("cluttered")
	pose := vec.Vector{pg.originX + 8, pg.originY + 8, 0.7}
	b.ReportAllocs()
	b.ResetTimer()
	for i := range b.N {
		pinSink = f(pose, float32(i&1023)*0.00613, pg.cells, pg.originX, pg.originY)
	}
}

func BenchmarkRayCast(b *testing.B) {
	benchRay(b, func(p vec.Vector, a float32, g mat.Matrix, ox, oy float32) float32 {
		return RayCast(p, a, g, pinRes, ox, oy, pinRange)
	})
}

func BenchmarkRayCastFast(b *testing.B) {
	l := fast.NewLerp(RayTrigSize)
	benchRay(b, func(p vec.Vector, a float32, g mat.Matrix, ox, oy float32) float32 {
		return RayCastFast(l, p, a, g, pinRes, ox, oy, pinRange)
	})
}

// The trig of a scan alone: a heading's sine and cosine, from math32 and from the table.
func BenchmarkHeadingMath32(b *testing.B) {
	rd := NewRayDirections(vec.Vector{0})
	for i := range b.N {
		c, s := rd.headingSinCos(float32(i&1023) * 0.00613)
		pinSink = c + s
	}
}

func BenchmarkHeadingTable(b *testing.B) {
	rd := NewRayDirectionsFast(vec.Vector{0}, fast.NewLerp(RayTrigSize))
	for i := range b.N {
		c, s := rd.headingSinCos(float32(i&1023) * 0.00613)
		pinSink = c + s
	}
}
