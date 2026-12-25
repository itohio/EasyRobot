package slam

import (
	"bufio"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"strings"
	"testing"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// The golden file pins the log-odds grid InverseSensorModel and
// InverseSensorModelAll leave behind, cell by cell, so that the ray loop can be
// split into steps without changing a bit of it. Regenerate it only for an
// intended change of behaviour: go test -run TestInverseSensorModelGolden -update.
var updateGolden = flag.Bool("update", false, "rewrite testdata/mapping_golden.txt")

const goldenPath = "testdata/mapping_golden.txt"

// goldenTolerance applies on an architecture that has no golden file of its own.
// math32.Sin and Cos are pure Go, and the arm64 compiler fuses a*b+c where
// amd64 does not, so a cell can differ in the last bits. A wrong cell is off by
// at least 0.8 (one log-odds step is log(0.7/0.3)).
const goldenTolerance = 1e-3

// goldenFile is the golden file of this architecture, and whether the grid must
// match it bit for bit. A ray that ends within a rounding error of a cell edge
// (the axis-aligned rays of a 360-beam scan from a cell corner) ends in the cell
// on one side of the edge on one architecture and in the one on the other side
// on another, because the end cell is int(position + sin*length) of values that
// differ in their last bits: that is a whole cell, 0.8 or more, which no
// tolerance can absorb, so amd64 has its own file (written with
// GOARCH=amd64 go test -run TestInverseSensorModelGolden -update) and arm64 keeps
// the original. Another architecture is compared with the arm64 file and the
// tolerance.
func goldenFile() (path string, exact bool) {
	if runtime.GOARCH == "arm64" {
		return goldenPath, true
	}
	own := "testdata/mapping_golden_" + runtime.GOARCH + ".txt"
	if _, err := os.Stat(own); err == nil || *updateGolden {
		return own, true
	}
	return goldenPath, false
}

const (
	goldenRows = 24
	goldenCols = 32
	goldenRes  = float32(0.25)
	goldenMaxR = float32(3)
)

type goldenCase struct {
	name string
	run  func() mat.Matrix
}

func goldenProbMap(fill float32) mat.Matrix {
	m := mat.New(goldenRows, goldenCols)
	for i := range m {
		for j := range m[i] {
			m[i][j] = fill
		}
	}
	return m
}

// goldenRand returns a seeded generator; the golden file depends on the
// sequence, which is fixed for a given seed since Go 1.
func goldenRand(seed int64) *rand.Rand { return rand.New(rand.NewSource(seed)) }

func goldenCases() []goldenCase {
	oneBeam := func(pose vec.Vector, angle, meas float32, lo mat.Matrix) mat.Matrix {
		out := InverseSensorModel(goldenProbMap(0.5), pose, angle, meas, goldenRes, 0, 0, goldenMaxR, lo)
		if out == nil {
			// A pose that is outside the map or too short returns the nil log-odds map it was given.
			return mat.New(goldenRows, goldenCols)
		}
		return out
	}
	scan := func(pose vec.Vector, nBeams int, seed int64, measure func(r *rand.Rand, i int) float32) mat.Matrix {
		r := goldenRand(seed)
		angles := make(vec.Vector, nBeams)
		meas := make(vec.Vector, nBeams)
		for i := range angles {
			angles[i] = 2 * math32.Pi * float32(i) / float32(nBeams)
			meas[i] = measure(r, i)
		}
		grid := goldenProbMap(0.5)
		return InverseSensorModelAll(grid, pose, angles, meas, goldenRes, 0, 0, goldenMaxR, nil)
	}
	centre := vec.Vector{4, 3, 0}
	return []goldenCase{
		{"one beam, hit on a whole cell count", func() mat.Matrix {
			// 8 cells at 0.25 m: the hit cell is reached at exactly distanceGrid 8.
			return oneBeam(centre, 0, 2, nil)
		}},
		{"one beam, hit between cells (no occupied mark)", func() mat.Matrix {
			return oneBeam(centre, 0, 1.9, nil)
		}},
		{"one beam, hit at the top of the window", func() mat.Matrix {
			// 1.9875 m is 7.95 cells: cell 8 is inside [7.95, 8.0] by the width of defaultBeta.
			return oneBeam(centre, 0, 1.9875, nil)
		}},
		{"one beam, hit inside the window", func() mat.Matrix {
			return oneBeam(centre, 0, 1.99, nil)
		}},
		{"one beam, 45 degrees with heading", func() mat.Matrix {
			return oneBeam(vec.Vector{3.1, 2.2, 0.5}, 0.25, 1.5, nil)
		}},
		{"one beam straight up and down the columns", func() mat.Matrix {
			lo := oneBeam(centre, math32.Pi/2, 1.5, nil)
			return oneBeam(centre, -math32.Pi/2, 1.5, lo)
		}},
		{"max range, no hit (measurement beyond range)", func() mat.Matrix {
			return oneBeam(centre, 0.3, 50, nil)
		}},
		{"max range, measurement equal to range", func() mat.Matrix {
			return oneBeam(centre, 0.3, goldenMaxR, nil)
		}},
		{"zero measurement", func() mat.Matrix {
			return oneBeam(centre, 0.3, 0, nil)
		}},
		{"beam leaves the map on the right edge", func() mat.Matrix {
			return oneBeam(vec.Vector{7, 3, 0}, 0, 3, nil)
		}},
		{"beam leaves the map on the top and left edges", func() mat.Matrix {
			lo := oneBeam(vec.Vector{0.6, 0.6, 0}, math32.Pi*0.75, 3, nil)
			return oneBeam(vec.Vector{0.6, 0.6, 0}, math32.Pi, 3, lo)
		}},
		{"pose on a cell boundary", func() mat.Matrix {
			// gridX and gridY are whole numbers: the start cell is the cell above and right of the corner.
			lo := oneBeam(vec.Vector{4, 3, 0}, 0, 1.5, nil)
			lo = oneBeam(vec.Vector{4, 3, 0}, math32.Pi, 1.5, lo)
			lo = oneBeam(vec.Vector{4, 3, 0}, math32.Pi/2, 1.5, lo)
			return oneBeam(vec.Vector{4, 3, 0}, -math32.Pi/2, 1.5, lo)
		}},
		{"pose on the last cell", func() mat.Matrix {
			return oneBeam(vec.Vector{7.9, 5.9, 0}, math32.Pi, 2, nil)
		}},
		{"pose outside the map", func() mat.Matrix {
			lo := oneBeam(vec.Vector{-0.3, 3, 0}, 0, 2, nil)
			lo = oneBeam(vec.Vector{4, 6, 0}, 0, 2, lo)
			return oneBeam(vec.Vector{8, 3, 0}, 0, 2, lo)
		}},
		{"pose just outside the map truncates into cell 0", func() mat.Matrix {
			// int(-0.4) is 0, so the bounds check lets x in (-res, 0) through; pinned as it is.
			return oneBeam(vec.Vector{-0.1, 3, 0}, 0, 2, nil)
		}},
		{"short pose is ignored", func() mat.Matrix {
			return oneBeam(vec.Vector{4, 3}, 0, 2, nil)
		}},
		{"free cells saturate at the clamp", func() mat.Matrix {
			var lo mat.Matrix
			for i := 0; i < 40; i++ {
				lo = oneBeam(centre, 0, goldenMaxR, lo)
			}
			return lo
		}},
		{"hit cell saturates at the clamp", func() mat.Matrix {
			var lo mat.Matrix
			for i := 0; i < 40; i++ {
				lo = oneBeam(centre, 0, 2, lo)
			}
			return lo
		}},
		{"supplied log-odds map near the clamp", func() mat.Matrix {
			lo := mat.New(goldenRows, goldenCols)
			for i := range lo {
				for j := range lo[i] {
					if (i+j)%2 == 0 {
						lo[i][j] = 9.9
					} else {
						lo[i][j] = -9.9
					}
				}
			}
			lo = oneBeam(centre, 0, 2, lo)
			return oneBeam(centre, 0.5, goldenMaxR, lo)
		}},
		{"supplied log-odds map beyond the clamp", func() mat.Matrix {
			// Cells the beam touches are pulled back to +-10 from either side.
			lo := mat.New(goldenRows, goldenCols)
			for i := range lo {
				for j := range lo[i] {
					lo[i][j] = -12
					if i%2 == 0 {
						lo[i][j] = 12
					}
				}
			}
			lo = oneBeam(centre, 0, 2, lo)
			lo = oneBeam(centre, math32.Pi/2, 1.5, lo)
			return oneBeam(vec.Vector{4.5, 3, 0}, math32.Pi/2, 1.25, lo) // fresh column, hit on an odd row: from -12
		}},
		{"initial map probabilities are clipped", func() mat.Matrix {
			m := goldenProbMap(0)
			for j := 0; j < goldenCols; j++ {
				m[3][j] = 1
				m[4][j] = 0.995
				m[5][j] = 0.004
				m[6][j] = 0.2
				m[7][j] = 0.8
			}
			return InverseSensorModel(m, centre, 0, 1, goldenRes, 0, 0, goldenMaxR, nil)
		}},
		{"log-odds map of the wrong size is replaced", func() mat.Matrix {
			return oneBeam(centre, 0, 2, mat.New(3, 3))
		}},
		{"map origin offset", func() mat.Matrix {
			return InverseSensorModel(goldenProbMap(0.5), vec.Vector{-1, -2, 0.7}, 0.1, 2, goldenRes, -4, -5, goldenMaxR, nil)
		}},
		{"full 360 scan, seeded ranges with misses", func() mat.Matrix {
			return scan(centre, 360, 1, func(r *rand.Rand, i int) float32 {
				if r.Intn(5) == 0 {
					return goldenMaxR + 1 // no hit
				}
				return 0.2 + r.Float32()*(goldenMaxR-0.2)
			})
		}},
		{"full 360 scan, ranges on whole cell counts", func() mat.Matrix {
			return scan(vec.Vector{4, 3, 0.3}, 360, 2, func(r *rand.Rand, i int) float32 {
				return goldenRes * float32(1+r.Intn(12))
			})
		}},
		{"18-beam scan from near a corner", func() mat.Matrix {
			return scan(vec.Vector{0.3, 0.3, 1}, 18, 3, func(r *rand.Rand, i int) float32 {
				return r.Float32() * 2 * goldenMaxR
			})
		}},
		{"all-miss scan", func() mat.Matrix {
			return scan(centre, 36, 4, func(r *rand.Rand, i int) float32 { return 100 })
		}},
		{"scan with mismatched ray and measurement counts is ignored", func() mat.Matrix {
			grid := goldenProbMap(0.5)
			lo := InverseSensorModelAll(grid, centre, vec.Vector{0, 1}, vec.Vector{1}, goldenRes, 0, 0, goldenMaxR, nil)
			if lo != nil {
				panic("mismatched scan returned a log-odds map")
			}
			return mat.New(goldenRows, goldenCols) // nothing was built; all zero
		}},
		{"scan writes the occupancy grid back", func() mat.Matrix {
			grid := goldenProbMap(0.5)
			InverseSensorModelAll(grid, centre, vec.Vector{0, 0.5, 1}, vec.Vector{2, 1.5, 3.5}, goldenRes, 0, 0, goldenMaxR, nil)
			return grid
		}},
	}
}

func writeGolden(t *testing.T, cases []goldenCase) {
	t.Helper()
	var b strings.Builder
	for _, c := range cases {
		m := c.run()
		fmt.Fprintf(&b, "case %s\n%d %d\n", c.name, len(m), len(m[0]))
		for _, row := range m {
			for j, v := range row {
				if j > 0 {
					b.WriteByte(' ')
				}
				fmt.Fprintf(&b, "%08x", math32.Float32bits(v))
			}
			b.WriteByte('\n')
		}
	}
	path, _ := goldenFile()
	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

func readGolden(t *testing.T) map[string]mat.Matrix {
	t.Helper()
	path, _ := goldenFile()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	out := map[string]mat.Matrix{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		name, ok := strings.CutPrefix(sc.Text(), "case ")
		if !ok {
			t.Fatalf("golden file: want a case line, got %q", sc.Text())
		}
		var rows, cols int
		sc.Scan()
		if _, err := fmt.Sscanf(sc.Text(), "%d %d", &rows, &cols); err != nil {
			t.Fatal(err)
		}
		m := mat.New(rows, cols)
		for i := 0; i < rows; i++ {
			sc.Scan()
			for j, w := range strings.Fields(sc.Text()) {
				var bits uint32
				if _, err := fmt.Sscanf(w, "%x", &bits); err != nil {
					t.Fatal(err)
				}
				m[i][j] = math32.Float32frombits(bits)
			}
		}
		out[name] = m
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestInverseSensorModelGolden(t *testing.T) {
	cases := goldenCases()
	if *updateGolden {
		writeGolden(t, cases)
		return
	}
	want := readGolden(t)
	if len(want) != len(cases) {
		t.Fatalf("golden file has %d cases, the test has %d", len(want), len(cases))
	}
	_, exact := goldenFile()
	for _, c := range cases {
		c := c
		t.Run(c.name, func(t *testing.T) {
			w, ok := want[c.name]
			if !ok {
				t.Fatalf("no golden case %q", c.name)
			}
			got := c.run()
			if len(got) != len(w) || len(got[0]) != len(w[0]) {
				t.Fatalf("grid is %dx%d, golden %dx%d", len(got), len(got[0]), len(w), len(w[0]))
			}
			bad := 0
			for i := range w {
				for j := range w[i] {
					g, x := got[i][j], w[i][j]
					same := math32.Float32bits(g) == math32.Float32bits(x)
					if !exact {
						same = math32.Abs(g-x) <= goldenTolerance
					}
					if !same {
						if bad < 5 {
							t.Errorf("cell [%d][%d] = %v (%08x), golden %v (%08x)", i, j, g, math32.Float32bits(g), x, math32.Float32bits(x))
						}
						bad++
					}
				}
			}
			if bad > 0 {
				t.Errorf("%d cells differ", bad)
			}
		})
	}
}

// An ignored beam gives back exactly what it was given: nil stays nil (no map
// is built for a pose that is not on the map) and a supplied map is untouched.
func TestInverseSensorModelIgnoredBeamReturnsInput(t *testing.T) {
	grid := goldenProbMap(0.5)
	for name, pose := range map[string]vec.Vector{
		"short":        {4, 3},
		"x past right": {8, 3, 0},
		"x past left":  {-0.3, 3, 0},
		"y past top":   {4, 6, 0},
		"y past below": {4, -0.3, 0},
	} {
		if got := InverseSensorModel(grid, pose, 0, 2, goldenRes, 0, 0, goldenMaxR, nil); got != nil {
			t.Errorf("%s pose: got a log-odds map for a nil one", name)
		}
		lo := mat.New(goldenRows, goldenCols)
		lo[1][1] = 3
		got := InverseSensorModel(grid, pose, 0, 2, goldenRes, 0, 0, goldenMaxR, lo)
		if &got[0] != &lo[0] || got[1][1] != 3 {
			t.Errorf("%s pose: the supplied map was not returned untouched", name)
		}
	}
}

// TestGoldenCasesDoSomething keeps the golden cases honest: each case that is
// meant to change cells must change some, so an all-zero golden cannot pass.
func TestGoldenCasesDoSomething(t *testing.T) {
	quiet := map[string]bool{
		"pose outside the map":  true,
		"short pose is ignored": true,
		"scan with mismatched ray and measurement counts is ignored": true,
	}
	for _, c := range goldenCases() {
		m := c.run()
		changed := false
		for i := range m {
			for j := range m[i] {
				if m[i][j] != 0 {
					changed = true
				}
			}
		}
		if quiet[c.name] == changed {
			t.Errorf("%s: changed=%v, want %v", c.name, changed, !quiet[c.name])
		}
	}
}

// BenchmarkInverseSensorModelAll is a full 360-beam scan on a 24x32 grid.
func BenchmarkInverseSensorModelAll(b *testing.B) {
	r := goldenRand(1)
	angles := make(vec.Vector, 360)
	meas := make(vec.Vector, 360)
	for i := range angles {
		angles[i] = 2 * math32.Pi * float32(i) / 360
		meas[i] = 0.2 + r.Float32()*(goldenMaxR-0.2)
	}
	grid := goldenProbMap(0.5)
	lo := InverseSensorModelAll(grid, vec.Vector{4, 3, 0}, angles, meas, goldenRes, 0, 0, goldenMaxR, nil)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		InverseSensorModelAll(grid, vec.Vector{4, 3, 0}, angles, meas, goldenRes, 0, 0, goldenMaxR, lo)
	}
}
