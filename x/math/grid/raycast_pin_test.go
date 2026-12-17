package grid

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"math/rand/v2"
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

	want := map[string]struct {
		hits int
		sha  string
	}{
		"empty":     {0, "dee4b4d7ea094595a0675e9c76ec7ce2e3703be5dbdf4276a55318aabb12d4bb"},
		"room":      {978, "ff121985888bbef33fe99c6ad8124ce195acc0d76b86f3c9356a7bb9fa983be1"},
		"cluttered": {919, "4784ef4a2f36cc39deb08d00434b352b57dcf64945bdad1da76eda3e14b7be72"},
	}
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
	const wantHits = 110965
	const wantSHA = "1e63bff7d6aed04ab64e544b3b0304ee1048779e317fa46d458f64de6205a77d"
	if got := pinHash(out); got != wantSHA || hits != wantHits {
		t.Errorf("long: %d rays, %d hits, sha256 %s; want %d hits, sha256 %s", len(out), hits, got, wantHits, wantSHA)
	}
}
