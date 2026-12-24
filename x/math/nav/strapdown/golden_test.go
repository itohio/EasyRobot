package strapdown

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"testing"
)

// The golden pins what Nav.Update does, step by step, so a refactor of its
// internals can be shown to change nothing.
//
// Each scenario is a seeded IMU stream (noise from lcg, attitude from the
// badge's Mahony filter, as the other tests do) driven through a Nav. After
// every Update the Nav's discrete state is recorded and compared exactly:
// every bool field and the two sample counters (learned, bN). Its floats are
// compared within a relative tolerance: the public outputs (P, V, A, Bias,
// PB, VB, F, Q) every goldenPubEvery samples and every float field every
// goldenAllEvery samples. The golden was recorded on darwin/arm64, where Go
// fuses multiply-adds; other architectures round differently and may flip a
// threshold, so the test runs only on arm64.
//
// Regenerate with STRAPDOWN_GOLDEN=write go test -run TestGolden (it rewrites
// testdata/golden.txt from the current code, so only do it for a deliberate
// change of behaviour).

const (
	goldenFile     = "testdata/golden.txt"
	goldenPubEvery = 20
	goldenAllEvery = 200
	// goldenTol is the relative tolerance (with goldenAbs as a floor) for
	// floats: float32 carries 1.2e-7, a few thousand samples of state build
	// that to about 1e-5.
	goldenTol = 1e-4
	goldenAbs = 1e-6
)

// snapshot flattens n into its bools and counters (disc), every float (all),
// and the indices of the public outputs within all (pub). Reflection reads
// the fields in declaration order, so a field added to Nav changes the
// layout and the golden must be regenerated on purpose.
func snapshot(n *Nav) (disc []int64, all []float32, pub []int) {
	var walk func(v reflect.Value, name string, top bool)
	walk = func(v reflect.Value, name string, top bool) {
		switch v.Kind() {
		case reflect.Bool:
			b := int64(0)
			if v.Bool() {
				b = 1
			}
			disc = append(disc, b)
		case reflect.Float32:
			if name == "learned" || name == "bN" {
				disc = append(disc, int64(v.Float()))
				return
			}
			switch name {
			case "P", "V", "A", "Bias", "PB", "VB", "F", "Q":
				pub = append(pub, len(all))
			}
			all = append(all, float32(v.Float()))
		case reflect.Array:
			for i := range v.Len() {
				walk(v.Index(i), name, false)
			}
		case reflect.Struct:
			for i := range v.NumField() {
				f := v.Type().Field(i)
				if top && f.Name == "cfg" {
					continue
				}
				nm := f.Name
				if !top {
					nm = name
				}
				walk(v.Field(i), nm, false)
			}
		}
	}
	walk(reflect.ValueOf(n).Elem(), "", true)
	return disc, all, pub
}

// goldenRun is what one scenario records.
type goldenRun struct {
	steps int
	disc  []string          // per step, run-length encoded by the writer
	pub   map[int][]float32 // step -> public floats
	all   map[int][]float32 // step -> every float

	inputs []sample // what was fed, for the benchmark
}

// sample is one Update's inputs.
type sample struct {
	q    [4]float32
	f, w [3]float32
}

func (g *goldenRun) record(n *Nav) {
	disc, all, pub := snapshot(n)
	var sb strings.Builder
	for i, d := range disc {
		if i > 0 {
			sb.WriteByte(' ')
		}
		sb.WriteString(strconv.FormatInt(d, 10))
	}
	g.disc = append(g.disc, sb.String())
	if g.steps%goldenPubEvery == 0 {
		p := make([]float32, len(pub))
		for i, ix := range pub {
			p[i] = all[ix]
		}
		g.pub[g.steps] = p
	}
	if g.steps%goldenAllEvery == 0 {
		g.all[g.steps] = all
	}
	g.steps++
}

// driver is a noisy badge (the tests' `noisy` model) whose every sample is
// recorded.
type driver struct {
	*noisy
	g *goldenRun
}

func newDriver(t testing.TB, c Config, o tiltNoise, seed lcg) *driver {
	n, err := New(c)
	if err != nil {
		t.Fatal(err)
	}
	r := &noisy{n: n, f: newMahony(2, 0.5), o: o,
		gb: [3]float64{o.gyroBias, -o.gyroBias / 2, o.gyroBias * 0.75}, q: axisAngle([3]float64{1, 0, 0}, math.Pi/2), rnd: seed}
	return &driver{noisy: r, g: &goldenRun{pub: map[int][]float32{}, all: map[int][]float32{}}}
}

// step is noisy.step with the Nav recorded after the sample.
func (d *driver) step(w, a [3]float64) {
	r := d.noisy
	r.i++
	if wn := math.Sqrt(w[0]*w[0] + w[1]*w[1] + w[2]*w[2]); wn > 0 {
		r.q = r.q.mul(axisAngle(w, wn/rate))
	}
	fs := sensorForce(r.q, a)
	for k := range 3 {
		fs[k] += r.o.ab[k] + r.o.accelSD*gauss(&r.rnd)
		r.in[1][k] = float32(w[k] + r.gb[k] + r.o.gyroSD*gauss(&r.rnd))
	}
	r.in[0] = v32(fs)
	_ = r.f.Update(1/rate, r.in[0], r.in[1])
	d.g.inputs = append(d.g.inputs, sample{r.f.Attitude(), r.in[0], r.in[1]})
	r.n.Update(1/rate, r.f.Attitude(), r.in[0], r.in[1])
	d.g.record(&r.n)
}

func (d *driver) hold(T float64) {
	for range int(T * rate) {
		d.step([3]float64{}, [3]float64{})
	}
}

// turnAbout rotates the badge about the sensor axis ax by ang over T (a
// smooth minimum-jerk turn).
func (d *driver) turnAbout(ax [3]float64, ang, T float64) {
	prev := 0.0
	n := math.Sqrt(ax[0]*ax[0] + ax[1]*ax[1] + ax[2]*ax[2])
	for i := 1; i <= int(T*rate); i++ {
		x, _ := minJerk(float64(i) / (T * rate))
		r := (ang*x - prev) * rate / n
		d.step([3]float64{ax[0] * r, ax[1] * r, ax[2] * r}, [3]float64{})
		prev = ang * x
	}
}

// stroke moves the badge d m along the world axis dir over T.
func (d *driver) moveAlong(dir [3]float64, dist, T float64) {
	for i := range int(T * rate) {
		_, _, a := stroke(float64(i)/rate, T, dist)
		d.step([3]float64{}, [3]float64{dir[0] * a, dir[1] * a, dir[2] * a})
	}
}

// spin turns at a constant body rate w for T.
func (d *driver) spin(w [3]float64, T float64) {
	for range int(T * rate) {
		d.step(w, [3]float64{})
	}
}

// push accelerates at the constant world acceleration a for T.
func (d *driver) push(a [3]float64, T float64) {
	for range int(T * rate) {
		d.step([3]float64{}, a)
	}
}

var (
	mpu = tiltNoise{accelSD: 0.03, gyroSD: 0.002, gyroBias: 0.005, ab: [3]float64{0.09, -0.07, 0.05}}
	// bigOffsets is an uncalibrated MPU6050's offsets.
	bigOffsets = tiltNoise{accelSD: 0.03, gyroSD: 0.002, gyroBias: 0.02, ab: [3]float64{0.32, -0.48, 0.40}}
	vecUp      = [3]float64{0, 0, 1}
	alongX     = [3]float64{1, 0, 0}
	screenZ    = [3]float64{0, 0, 1}
)

type goldenScenario struct {
	name string
	run  func(t testing.TB) *goldenRun
}

func goldenScenarios() []goldenScenario {
	return []goldenScenario{
		{"still", func(t testing.TB) *goldenRun {
			d := newDriver(t, DefaultConfig(), mpu, 11)
			d.hold(12)
			return d.g
		}},
		{"rotation", func(t testing.TB) *goldenRun {
			// tilts and constant rotation in place: nothing translates
			d := newDriver(t, DefaultConfig(), mpu, 12)
			d.hold(6)
			d.turnAbout(screenZ, math.Pi/2, 0.5)
			d.hold(3)
			d.turnAbout(screenZ, -math.Pi/2, 0.5)
			d.hold(2)
			d.turnAbout([3]float64{1, 0, 0}, 0.7, 1)
			d.hold(2)
			d.spin([3]float64{0.3, 0.2, 1.5}, 2.5)
			d.hold(3)
			d.turnAbout([3]float64{0, 1, 0}, 0.35, 0.3)
			d.hold(3)
			return d.g
		}},
		{"move_and_back", func(t testing.TB) *goldenRun {
			d := newDriver(t, DefaultConfig(), mpu, 13)
			d.hold(8)
			d.moveAlong(vecUp, 0.1, 1)
			d.hold(3)
			d.moveAlong(vecUp, -0.1, 1)
			d.hold(3)
			d.moveAlong(alongX, 0.05, 2)
			d.hold(3)
			d.moveAlong(alongX, -0.03, 2) // a gentle stroke, near StillSpeed
			d.hold(4)
			return d.g
		}},
		{"turn_then_stroke", func(t testing.TB) *goldenRun {
			d := newDriver(t, DefaultConfig(), bigOffsets, 14)
			d.hold(8)
			d.turnAbout(screenZ, 0.785, 0.5)
			d.moveAlong(vecUp, 0.1, 1) // right after the turn
			d.hold(4)
			d.turnAbout(screenZ, 1.2, 0.8)
			d.hold(2)
			d.turnAbout(screenZ, -1.2, 0.8)
			d.hold(1.5)
			d.moveAlong(alongX, 0.03, 1.5) // gentle, after a turn back
			d.hold(4)
			return d.g
		}},
		{"stroke_while_turning", func(t testing.TB) *goldenRun {
			d := newDriver(t, DefaultConfig(), mpu, 15)
			d.hold(8)
			for i := range 40 { // 0.5 rad/s wobble, strokes in the middle of it
				d.step([3]float64{0.5 * math.Sin(float64(i)/6), 0, 0}, [3]float64{})
			}
			d.moveAlong(vecUp, 0.08, 1)
			d.hold(3)
			d.spin([3]float64{0.8, 0, 0}, 0.4)
			d.moveAlong([3]float64{0, 1, 0}, 0.1, 1)
			d.spin([3]float64{-0.8, 0, 0}, 0.4)
			d.hold(4)
			return d.g
		}},
		{"long_run", func(t testing.TB) *goldenRun {
			// strokes without a pause, a long slow glide, then a long rest
			d := newDriver(t, DefaultConfig(), mpu, 16)
			d.hold(8)
			for range 6 {
				d.moveAlong(vecUp, 0.1, 0.5)
				d.moveAlong(vecUp, -0.1, 0.5)
			}
			d.hold(0.5)
			d.moveAlong(vecUp, 0.02, 6)
			d.hold(3)
			d.moveAlong(alongX, 0.04, 5)
			d.hold(12)
			return d.g
		}},
		{"stale_bias", func(t testing.TB) *goldenRun {
			// a strong acceleration held steady is a stale bias, not a hand;
			// then a step in the offsets at rest
			d := newDriver(t, DefaultConfig(), mpu, 17)
			d.hold(6)
			d.push([3]float64{0, 0, 0.6}, 2)
			d.hold(4)
			d.o.ab[1] += 0.4
			d.hold(3)
			d.push([3]float64{0.5, 0, 0}, 1.5)
			d.hold(4)
			return d.g
		}},
		{"damping", func(t testing.TB) *goldenRun {
			c := DefaultConfig()
			c.Damping = 0.5
			d := newDriver(t, c, mpu, 18)
			d.hold(8)
			d.moveAlong(vecUp, 0.15, 1.2)
			d.hold(3)
			d.moveAlong(alongX, 0.1, 2)
			d.hold(4)
			return d.g
		}},
		{"external_attitude", func(t testing.TB) *goldenRun {
			c := DefaultConfig()
			c.ExternalAttitude = true
			d := newDriver(t, c, mpu, 19)
			d.hold(8)
			d.turnAbout(screenZ, 0.8, 0.6)
			d.moveAlong(vecUp, 0.1, 1)
			d.hold(3)
			d.moveAlong(alongX, 0.06, 1.5)
			d.hold(4)
			return d.g
		}},
		{"seeded", func(t testing.TB) *goldenRun {
			d := newDriver(t, DefaultConfig(), mpu, 20)
			d.n.Seed([3]float32{0.005, -0.0025, 0.00375})
			d.hold(6)
			d.moveAlong(vecUp, 0.1, 1)
			d.hold(3)
			d.turnAbout(screenZ, 1, 0.5)
			d.hold(3)
			return d.g
		}},
		{"reset_and_bad_samples", func(t testing.TB) *goldenRun {
			d := newDriver(t, DefaultConfig(), mpu, 21)
			d.hold(6)
			d.moveAlong(vecUp, 0.1, 1)
			nan := float32(math.NaN())
			d.n.Update(0, d.f.Attitude(), d.in[0], d.in[1])
			d.g.record(&d.n)
			d.n.Update(0.01, d.f.Attitude(), [3]float32{nan, 0, 0}, d.in[1])
			d.g.record(&d.n)
			d.hold(1)
			d.n.Reset()
			d.g.record(&d.n)
			d.hold(3)
			d.moveAlong(vecUp, 0.05, 0.7)
			d.hold(3)
			d.spin([3]float64{40, 0, 0}, 0.2) // far past any gyro's range
			d.hold(4)
			return d.g
		}},
		{"on_the_thresholds", goldenThresholds},
	}
}

// goldenThresholds drives an ideal sensor at dt = 1/64 s with a Config whose
// times are whole numbers of samples (StillTime 0.25 s is 16, AvgTime 0.5 s
// is 32), so a timer reaches its threshold exactly, and a gyro exactly at
// StillGyro makes spin² equal StillGyro². The comparisons `<` and `>=` that
// decide rest then sit on their boundaries; a random stream never touches
// one.
func goldenThresholds(t testing.TB) *goldenRun {
	c := Config{G: StandardGravity, StillGyro: 0.125, StillAccel: 0.25, StillSpeed: 0.0625, StillTime: 0.25, MaxGlide: 2.5, AvgTime: 0.5}
	n := newNav(t, c)
	g := &goldenRun{pub: map[int][]float32{}, all: map[int][]float32{}}
	const dt = 1.0 / 64
	q := quat{1, 0, 0, 0}
	f := v32(sensorForce(q, [3]float64{}))
	feed := func(steps int, w [3]float32, extra [3]float32) {
		for range steps {
			ff := [3]float32{f[0] + extra[0], f[1] + extra[1], f[2] + extra[2]}
			n.Update(dt, q.f32(), ff, w)
			g.record(&n)
		}
	}
	feed(64*3, [3]float32{}, [3]float32{})          // first rest: 16 + 32 samples to calibrate
	feed(40, [3]float32{0.125, 0, 0}, [3]float32{}) // the gyro exactly at StillGyro: motion
	feed(64*2, [3]float32{}, [3]float32{})          // rest again
	feed(30, [3]float32{}, [3]float32{0.25, 0, 0})  // acceleration exactly StillAccel for 30 samples
	feed(64*3, [3]float32{}, [3]float32{})
	feed(16, [3]float32{0.0625, 0.0625, 0}, [3]float32{}) // under the gyro threshold
	feed(64*3, [3]float32{}, [3]float32{})
	return g
}

func formatFloats(v []float32) string {
	var sb strings.Builder
	for i, x := range v {
		if i > 0 {
			sb.WriteByte(' ')
		}
		sb.WriteString(strconv.FormatUint(uint64(math.Float32bits(x)), 16))
	}
	return sb.String()
}

func parseFloats(s string) ([]float32, error) {
	f := strings.Fields(s)
	out := make([]float32, len(f))
	for i, x := range f {
		u, err := strconv.ParseUint(x, 16, 32)
		if err != nil {
			return nil, err
		}
		out[i] = math.Float32frombits(uint32(u))
	}
	return out, nil
}

// writeGolden writes the runs, the discrete state run-length encoded.
func writeGolden(path string, names []string, runs []*goldenRun) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	fmt.Fprintf(w, "# strapdown golden, recorded on %s/%s; see golden_test.go\n", runtime.GOOS, runtime.GOARCH)
	for i, g := range runs {
		fmt.Fprintf(w, "scenario %s %d\n", names[i], g.steps)
		for s := 0; s < g.steps; {
			e := s
			for e < g.steps && g.disc[e] == g.disc[s] {
				e++
			}
			fmt.Fprintf(w, "d %d %s\n", e-s, g.disc[s])
			s = e
		}
		for s := 0; s < g.steps; s += goldenPubEvery {
			fmt.Fprintf(w, "p %d %s\n", s, formatFloats(g.pub[s]))
		}
		for s := 0; s < g.steps; s += goldenAllEvery {
			fmt.Fprintf(w, "a %d %s\n", s, formatFloats(g.all[s]))
		}
	}
	return w.Flush()
}

// readGolden parses the file into runs keyed by scenario name.
func readGolden(path string) (map[string]*goldenRun, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	out := map[string]*goldenRun{}
	var cur *goldenRun
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		line := sc.Text()
		if line == "" || line[0] == '#' {
			continue
		}
		kind, rest, _ := strings.Cut(line, " ")
		switch kind {
		case "scenario":
			f := strings.Fields(rest)
			steps, _ := strconv.Atoi(f[1])
			cur = &goldenRun{steps: steps, pub: map[int][]float32{}, all: map[int][]float32{}}
			out[f[0]] = cur
		case "d":
			cnt, state, _ := strings.Cut(rest, " ")
			k, _ := strconv.Atoi(cnt)
			for range k {
				cur.disc = append(cur.disc, state)
			}
		case "p", "a":
			stepS, vals, _ := strings.Cut(rest, " ")
			step, _ := strconv.Atoi(stepS)
			v, err := parseFloats(vals)
			if err != nil {
				return nil, err
			}
			if kind == "p" {
				cur.pub[step] = v
			} else {
				cur.all[step] = v
			}
		}
	}
	return out, sc.Err()
}

func closeEnough(a, b float32) bool {
	x, y := float64(a), float64(b)
	if math.IsNaN(x) || math.IsNaN(y) {
		return math.IsNaN(x) && math.IsNaN(y)
	}
	if x == y {
		return true
	}
	return math.Abs(x-y) <= goldenTol*math.Max(math.Abs(x), math.Abs(y))+goldenAbs
}

func TestGolden(t *testing.T) {
	scenarios := goldenScenarios()
	if os.Getenv("STRAPDOWN_GOLDEN") == "write" {
		var names []string
		var runs []*goldenRun
		for _, s := range scenarios {
			names = append(names, s.name)
			runs = append(runs, s.run(t))
		}
		if err := writeGolden(goldenFile, names, runs); err != nil {
			t.Fatal(err)
		}
		t.Logf("wrote %s", goldenFile)
		return
	}
	if runtime.GOARCH != "arm64" {
		t.Skip("the golden was recorded on arm64, where Go fuses multiply-adds; other architectures round differently")
	}
	want, err := readGolden(goldenFile)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range scenarios {
		t.Run(s.name, func(t *testing.T) {
			w, ok := want[s.name]
			if !ok {
				t.Fatalf("no golden for %q", s.name)
			}
			g := s.run(t)
			if g.steps != w.steps {
				t.Fatalf("%d samples, golden has %d", g.steps, w.steps)
			}
			for i := range g.steps {
				if g.disc[i] != w.disc[i] {
					t.Fatalf("sample %d: discrete state %q, golden %q (bools in field order, then learned and bN)", i, g.disc[i], w.disc[i])
				}
			}
			cmp := func(kind string, got, want map[int][]float32) {
				for step, wv := range want {
					gv := got[step]
					if len(gv) != len(wv) {
						t.Fatalf("%s at sample %d: %d floats, golden %d", kind, step, len(gv), len(wv))
					}
					for k := range wv {
						if !closeEnough(gv[k], wv[k]) {
							t.Errorf("%s at sample %d, float %d: %g, golden %g", kind, step, k, gv[k], wv[k])
							return
						}
					}
				}
			}
			cmp("outputs", g.pub, w.pub)
			cmp("state", g.all, w.all)
		})
	}
}

// BenchmarkUpdateStream replays the move-and-back stream of the golden (a
// first rest, strokes, rests, turns: every branch of update), a fresh Nav
// for each pass; the cost is per sample.
func BenchmarkUpdateStream(b *testing.B) {
	var in []sample
	for _, s := range goldenScenarios() {
		if s.name == "move_and_back" || s.name == "turn_then_stroke" {
			in = append(in, s.run(b).inputs...)
		}
	}
	n, _ := New(DefaultConfig())
	b.ReportAllocs()
	b.ResetTimer()
	for i := range b.N {
		if i%len(in) == 0 {
			n, _ = New(DefaultConfig())
		}
		s := in[i%len(in)]
		n.Update(1/rate, s.q, s.f, s.w)
	}
}
