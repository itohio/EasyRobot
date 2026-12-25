package grid

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// The pin: RayCastOptimized's output, bit for bit, over fixed grids, poses and
// ray angles. It exists so a change inside the function (hoisting the
// heading's sin/cos out of the ray loop, say) can be proven to change nothing:
// the golden values were recorded on the code before such a change.
//
// Each grid's outputs, in pose-major order, are packed as little-endian
// math.Float32bits words and hashed with SHA-256. A hash and not a table of
// values: three grids of 28 poses by 40 rays are 3,360 numbers, and a hash
// compares all of them bit for bit while a table would be thousands of lines
// a reviewer cannot check by eye. The number of rays that hit is pinned next
// to the hash, so the reader can see that the grid exercises hits; a mismatch
// reports both, and the golden values are updated only by a change that is
// meant to alter the output.
// The goldens are recorded per GOARCH. The ray's direction is rotated by the heading with float32 products and sums
// (a*b - c*d) and its sine and cosine come from math32: the arm64 compiler fuses each multiply and add into one
// rounding, the amd64 compiler (GOAMD64=v1, the default) does not, and math32's own sine and cosine polynomials are
// fused the same way, so the two give different bits for the same input (math32.Sin/Cos over 20,000 arguments hash to
// 692a1fe0 on arm64 and 996de1b1 on amd64). A ray whose end point lies near a cell edge then ends in the neighbouring
// cell. Neither is wrong, and the code cannot make them equal without a sine and cosine of its own, so each GOARCH pins
// its own output; an architecture with no recorded golden skips (as the dsp goldens do). Record a new one by running the
// test on that architecture and copying the values the failure prints.
func archGolden[T any](t *testing.T, byArch map[string]T) T {
	t.Helper()
	w, ok := byArch[runtime.GOARCH]
	if !ok {
		t.Skipf("no recorded golden for %s", runtime.GOARCH)
	}
	return w
}

// pinWant is a pinned count (of rays that hit, or of non-zero readings) and the hash of the outputs.
type pinWant struct {
	hits int
	sha  string
}

const (
	pinRes   = 0.25
	pinRange = 12
	pinCells = 64
)

type pinGrid struct {
	name       string
	cells      mat.Matrix
	originX    float32
	originY    float32
	wantHits   int
	wantSHA256 string
}

func pinMakeGrid(kind string) pinGrid {
	g := make(mat.Matrix, pinCells)
	for r := range g {
		g[r] = make([]float32, pinCells)
	}
	pg := pinGrid{name: kind, cells: g}
	switch kind {
	case "empty":
	case "room":
		for i := range pinCells {
			g[0][i], g[pinCells-1][i], g[i][0], g[i][pinCells-1] = 1, 1, 1, 1
		}
		for i := 10; i < 40; i++ { // an inner wall with a gap
			if i < 24 || i > 28 {
				g[i][32] = 1
			}
		}
		for i := 36; i < 52; i++ {
			g[44][i] = 1
		}
		g[20][12], g[21][12], g[20][13], g[21][13] = 1, 1, 1, 1 // a pillar
	case "cluttered":
		pg.originX, pg.originY = -8, -8
		r := rand.New(rand.NewPCG(7, 11))
		for y := range pinCells {
			for x := range pinCells {
				if r.Float32() < 0.12 {
					g[y][x] = 1
				}
			}
		}
		g[32][32] = 0.5 // exactly the threshold: not an obstacle
		g[32][33] = 0.51
	}
	return pg
}

// pinAngles: 36 angles every 10 degrees (0, 90, 180 and 270 are exactly on an
// axis as float32), then the four diagonals, which cross cell corners from a
// pose on a cell corner.
func pinAngles() vec.Vector {
	a := make(vec.Vector, 0, 40)
	for i := range 36 {
		a = append(a, float32(i)*float32(math.Pi)/18)
	}
	for _, k := range []float32{1, 3, 5, 7} {
		a = append(a, k*float32(math.Pi)/4)
	}
	return a
}

// pinPoses: 28 poses per grid: headings on the axes and at corners, a pose
// exactly on a cell corner, poses on an obstacle cell, on the map edge, outside
// the map, with a large and a negative heading, then seeded random ones.
func pinPoses(pg pinGrid) []vec.Vector {
	w := float32(pinCells) * pinRes
	ox, oy := pg.originX, pg.originY
	pi := float32(math.Pi)
	p := []vec.Vector{
		{ox + w/2, oy + w/2, 0},
		{ox + w/2, oy + w/2, pi / 2},
		{ox + w/2, oy + w/2, pi},
		{ox + w/2, oy + w/2, -pi / 2},
		{ox + w/2, oy + w/2, pi / 4},
		{ox + 3, oy + 3, 0.3},                  // on a cell corner (multiples of 0.25)
		{ox + 3.25, oy + 5.5, 2*pi - 0.01},     // on a cell corner
		{ox + 3, oy + 3, 100},                  // a large heading
		{ox + 3, oy + 3, -7.5},                 // a negative one
		{ox + 0.001, oy + 0.001, 0.7},          // first cell
		{ox + w - 0.001, oy + w - 0.001, -2.3}, // last cell
		{ox - 1, oy + 4, 0},                    // outside: west
		{ox + 4, oy + w + 1, 0},                // outside: north
		{ox + 8.1, oy + 5.1, 1.1},              // on the room's inner wall
		{ox + 3.1, oy + 5.1, 0.2},              // on the room's pillar
	}
	r := rand.New(rand.NewPCG(3, 5))
	for len(p) < 28 {
		p = append(p, vec.Vector{ox + r.Float32()*w, oy + r.Float32()*w, (r.Float32() - 0.5) * 8})
	}
	return p
}

func pinOutputs(pg pinGrid, rd *RayDirections, poses []vec.Vector) (out []float32, hits int) {
	for _, pose := range poses {
		for i := range rd.numRays {
			d := RayCastOptimized(pose, i, rd, pg.cells, pinRes, pg.originX, pg.originY, pinRange)
			if d < pinRange {
				hits++
			}
			out = append(out, d)
		}
	}
	return
}

func pinHash(out []float32) string {
	buf := make([]byte, 4*len(out))
	for i, v := range out {
		binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
	}
	s := sha256.Sum256(buf)
	return hex.EncodeToString(s[:])
}

func TestRayCastOptimizedPin(t *testing.T) {
	angles := pinAngles()
	rd := NewRayDirections(angles)
	if len(angles) < 36 {
		t.Fatal("need at least 36 angles")
	}
	// A pose of fewer than three numbers and a ray index outside the table
	// both return maxRange, whatever the map.
	room := pinMakeGrid("room")
	if d := RayCastOptimized(vec.Vector{4, 4}, 0, rd, room.cells, pinRes, 0, 0, pinRange); d != pinRange {
		t.Errorf("short pose: got %v, want maxRange", d)
	}
	for _, idx := range []int{-1, rd.numRays} {
		if d := RayCastOptimized(vec.Vector{4, 4, 0}, idx, rd, room.cells, pinRes, 0, 0, pinRange); d != pinRange {
			t.Errorf("ray index %d: got %v, want maxRange", idx, d)
		}
	}

	want := archGolden(t, map[string]map[string]pinWant{
		"arm64": {
			"empty":     {0, "dee4b4d7ea094595a0675e9c76ec7ce2e3703be5dbdf4276a55318aabb12d4bb"},
			"room":      {978, "ff121985888bbef33fe99c6ad8124ce195acc0d76b86f3c9356a7bb9fa983be1"},
			"cluttered": {919, "4784ef4a2f36cc39deb08d00434b352b57dcf64945bdad1da76eda3e14b7be72"},
		},
		"amd64": {
			"empty":     {0, "dee4b4d7ea094595a0675e9c76ec7ce2e3703be5dbdf4276a55318aabb12d4bb"},
			"room":      {978, "ff121985888bbef33fe99c6ad8124ce195acc0d76b86f3c9356a7bb9fa983be1"},
			"cluttered": {919, "d0c569a6a72d8d035d425688d0467837ca406237227d0a41724cf74f842c921c"},
		},
	})
	for _, name := range []string{"empty", "room", "cluttered"} {
		pg := pinMakeGrid(name)
		poses := pinPoses(pg)
		if len(poses) < 20 {
			t.Fatal("need at least 20 poses")
		}
		out, hits := pinOutputs(pg, rd, poses)
		w := want[name]
		if got := pinHash(out); got != w.sha || hits != w.hits {
			t.Errorf("%s: %d rays, %d hits, sha256 %s; want %d hits, sha256 %s", name, len(out), hits, got, w.hits, w.sha)
		}
	}
}

// TestRayCastOptimizedPinLong pins long rays. The result of a ray is a cell
// distance, so a one-ulp change in a direction component only shows when the
// ray's end cell moves, which on a short ray is rare. This test uses a 512 by
// 512 map at 0.1 m, a 40 m range (400 cells), 720 angles and 360 poses, 259,200
// rays over a map with 0.3 % obstacles, so that such a change shows up in some
// ray (one ulp in the heading's sine, its cosine or either rotated direction
// component each changes the hash). The hash is built as in the test above.
func TestRayCastOptimizedPinLong(t *testing.T) {
	const (
		n     = 512
		res   = 0.1
		maxR  = 40
		nAng  = 720
		nPose = 360
	)
	g := make(mat.Matrix, n)
	r := rand.New(rand.NewPCG(13, 17))
	for y := range g {
		g[y] = make([]float32, n)
		for x := range g[y] {
			if r.Float32() < 0.003 {
				g[y][x] = 1
			}
		}
	}
	angles := make(vec.Vector, nAng)
	for i := range angles {
		angles[i] = float32(i) * 2 * float32(math.Pi) / nAng
	}
	rd := NewRayDirections(angles)
	var out []float32
	hits := 0
	for range nPose {
		pose := vec.Vector{r.Float32() * n * res, r.Float32() * n * res, (r.Float32() - 0.5) * 12}
		for i := range nAng {
			d := RayCastOptimized(pose, i, rd, g, res, 0, 0, maxR)
			if d < maxR {
				hits++
			}
			out = append(out, d)
		}
	}
	want := archGolden(t, map[string]pinWant{
		"arm64": {110965, "1e63bff7d6aed04ab64e544b3b0304ee1048779e317fa46d458f64de6205a77d"},
		"amd64": {110963, "07c06ee02fbb24c67fe2c5c180f2fc0cbf5aa4161bf8ab110a2e4d22ad5203e7"},
	})
	if got := pinHash(out); got != want.sha || hits != want.hits {
		t.Errorf("long: %d rays, %d hits, sha256 %s; want %d hits, sha256 %s", len(out), hits, got, want.hits, want.sha)
	}
}

// The scan functions that call RayCastOptimized once per ray are pinned the
// same way: RayCastAllOptimized (distances) and GetOccupancyReadings
// (occupancy at each hit point, which recomputes the ray's direction from the
// heading). The slices they return are packed and hashed as above; the poses
// with fewer than three numbers return maxRange for every ray and zeros.

func pinScans(cells mat.Matrix, originX, originY, res, maxR float32, angles vec.Vector, poses []vec.Vector) (all, occ []float32) {
	rd := NewRayDirections(angles)
	dst := make(vec.Vector, len(angles))
	for _, pose := range poses {
		all = append(all, RayCastAllOptimized(pose, rd, cells, res, originX, originY, maxR, dst)...)
		occ = append(occ, GetOccupancyReadings(pose, angles, cells, res, originX, originY, maxR, rd)...)
	}
	return
}

func pinCount(out []float32, f func(float32) bool) int {
	n := 0
	for _, v := range out {
		if f(v) {
			n++
		}
	}
	return n
}

func TestScanPin(t *testing.T) {
	angles := pinAngles()
	type scanWant struct {
		allHits, occHits int
		allSHA, occSHA   string
	}
	want := archGolden(t, map[string]map[string]scanWant{
		"arm64": {
			"empty":     {0, 0, "adfdb418dfd6116b0cffe43a911b2dc44ee108a81830884956155b209b6d135f", "324306dcff6ea7bfcffdd7ae7a1976e06602cdd22757e728df114889ccee4dcc"},
			"room":      {978, 929, "eb21c4d628bde54125f6f96a1a4da071eb062cbedd749821a24111d33cc049a0", "2d617fbebed0a81c775e43f121521b4c844218cb839474e890372539a2e5662f"},
			"cluttered": {919, 704, "843f5fb53fa2d628194e9a3ef9d92301e231643446a99e36f7bf05f75aa24b16", "7c15829aa1e716265092e00c2815d8ff0816b74ece71053cd6a5e429f342c8f9"},
		},
		"amd64": {
			"empty":     {0, 0, "adfdb418dfd6116b0cffe43a911b2dc44ee108a81830884956155b209b6d135f", "324306dcff6ea7bfcffdd7ae7a1976e06602cdd22757e728df114889ccee4dcc"},
			"room":      {978, 929, "eb21c4d628bde54125f6f96a1a4da071eb062cbedd749821a24111d33cc049a0", "2d617fbebed0a81c775e43f121521b4c844218cb839474e890372539a2e5662f"},
			"cluttered": {919, 704, "ed308f832d667b4c7bbefb412d0e7fe027c8f8f4fdb805cdec6de0ea754613a2", "7c15829aa1e716265092e00c2815d8ff0816b74ece71053cd6a5e429f342c8f9"},
		},
	})
	for _, name := range []string{"empty", "room", "cluttered"} {
		pg := pinMakeGrid(name)
		poses := append(pinPoses(pg), vec.Vector{4, 4}) // a pose of two numbers
		all, occ := pinScans(pg.cells, pg.originX, pg.originY, pinRes, pinRange, angles, poses)
		ah := pinCount(all, func(v float32) bool { return v < pinRange })
		oh := pinCount(occ, func(v float32) bool { return v != 0 })
		w := want[name]
		if got := pinHash(all); got != w.allSHA || ah != w.allHits {
			t.Errorf("%s RayCastAllOptimized: %d values, %d hits, sha256 %s; want %d hits, sha256 %s", name, len(all), ah, got, w.allHits, w.allSHA)
		}
		if got := pinHash(occ); got != w.occSHA || oh != w.occHits {
			t.Errorf("%s GetOccupancyReadings: %d values, %d nonzero, sha256 %s; want %d nonzero, sha256 %s", name, len(occ), oh, got, w.occHits, w.occSHA)
		}
		// Without rayDirs, and with a destination that is too short, the
		// results are the same bits.
		var occNil, allShort []float32
		rd := NewRayDirections(angles)
		for _, pose := range poses {
			occNil = append(occNil, GetOccupancyReadings(pose, angles, pg.cells, pinRes, pg.originX, pg.originY, pinRange, nil)...)
			allShort = append(allShort, RayCastAllOptimized(pose, rd, pg.cells, pinRes, pg.originX, pg.originY, pinRange, nil)...)
		}
		if pinHash(occNil) != pinHash(occ) {
			t.Errorf("%s: GetOccupancyReadings with nil rayDirs differs from with rayDirs", name)
		}
		if pinHash(allShort) != pinHash(all) {
			t.Errorf("%s: RayCastAllOptimized with no destination differs from with one", name)
		}
	}
}

// TestScanPinLong: the same long map as TestRayCastOptimizedPinLong, which is
// where one ulp in a direction component moves a hit point's cell.
func TestScanPinLong(t *testing.T) {
	const (
		n     = 512
		res   = 0.1
		maxR  = 40
		nAng  = 720
		nPose = 120
	)
	g := make(mat.Matrix, n)
	r := rand.New(rand.NewPCG(13, 17))
	for y := range g {
		g[y] = make([]float32, n)
		for x := range g[y] {
			if r.Float32() < 0.003 {
				g[y][x] = 0.6 + r.Float32()*0.4 // graded occupancy, so a wrong cell shows as a wrong value
			}
		}
	}
	angles := make(vec.Vector, nAng)
	for i := range angles {
		angles[i] = float32(i) * 2 * float32(math.Pi) / nAng
	}
	poses := make([]vec.Vector, nPose)
	for i := range poses {
		poses[i] = vec.Vector{r.Float32() * n * res, r.Float32() * n * res, (r.Float32() - 0.5) * 12}
	}
	all, occ := pinScans(g, 0, 0, res, maxR, angles, poses)
	ah := pinCount(all, func(v float32) bool { return v < maxR })
	oh := pinCount(occ, func(v float32) bool { return v != 0 })
	want := archGolden(t, map[string]struct{ all, occ pinWant }{
		"arm64": {
			all: pinWant{37486, "70d1ded555f0ac7cc23639376a80220527a52bb02df1289c6350c5a210ee6e14"},
			occ: pinWant{28059, "cf9fc8c799af2c3ab32cdc42b20fb40b441d1bad1d64cea1ea0318662221a56c"},
		},
		"amd64": {
			all: pinWant{37486, "85471cd7cf0f523fba0f44d8fee15fc3e266ea6e3cee850b0bc96859daee0585"},
			occ: pinWant{28059, "1fb3d47aed52dbb4d19a1358903b5e13e00b41886f8a26255687c33e26cde1bf"},
		},
	})
	if got := pinHash(all); got != want.all.sha || ah != want.all.hits {
		t.Errorf("long RayCastAllOptimized: %d values, %d hits, sha256 %s; want %d hits, sha256 %s", len(all), ah, got, want.all.hits, want.all.sha)
	}
	if got := pinHash(occ); got != want.occ.sha || oh != want.occ.hits {
		t.Errorf("long GetOccupancyReadings: %d values, %d nonzero, sha256 %s; want %d nonzero, sha256 %s", len(occ), oh, got, want.occ.hits, want.occ.sha)
	}
}

var pinSink float32

// Benchmarks of the scan functions on the cluttered map: one scan of 36 and of
// 360 rays from a pose in the middle of the map.
func benchScan(b *testing.B, rays int, occ bool) {
	pg := pinMakeGrid("cluttered")
	angles := make(vec.Vector, rays)
	for i := range angles {
		angles[i] = float32(i) * 2 * float32(math.Pi) / float32(rays)
	}
	rd := NewRayDirections(angles)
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

func BenchmarkRayCastAllOptimized36(b *testing.B)   { benchScan(b, 36, false) }
func BenchmarkRayCastAllOptimized360(b *testing.B)  { benchScan(b, 360, false) }
func BenchmarkGetOccupancyReadings36(b *testing.B)  { benchScan(b, 36, true) }
func BenchmarkGetOccupancyReadings360(b *testing.B) { benchScan(b, 360, true) }

// GetOccupancyReadings with directions for fewer rays than angles: the extra
// rays hit nothing and read 0, as RayCastOptimized returns maxRange for them.
func TestGetOccupancyReadingsShortDirections(t *testing.T) {
	pg := pinMakeGrid("room")
	angles := pinAngles()
	rd := NewRayDirections(angles[:10])
	pose := vec.Vector{8, 8, 0.4}
	got := GetOccupancyReadings(pose, angles, pg.cells, pinRes, 0, 0, pinRange, rd)
	full := GetOccupancyReadings(pose, angles, pg.cells, pinRes, 0, 0, pinRange, NewRayDirections(angles))
	for i := range got {
		if i < 10 && math.Float32bits(got[i]) != math.Float32bits(full[i]) {
			t.Errorf("ray %d: %v, want %v", i, got[i], full[i])
		}
		if i >= 10 && got[i] != 0 {
			t.Errorf("ray %d has no direction but reads %v", i, got[i])
		}
	}
}
