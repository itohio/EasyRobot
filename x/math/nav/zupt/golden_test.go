package zupt

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"flag"
	"fmt"
	"hash"
	"math"
	"os"
	"runtime"
	"sort"
	"strings"
	"testing"
)

var updateGolden = flag.Bool("update-golden", false, "rewrite this architecture's lines of testdata/golden.txt from this run")

// blockLen is how many samples one hash of a scenario covers.
const blockLen = 100

// tape records what a Filter shows after each sample (its velocity, position, rest verdict, and whether the sample
// was refused), bit for bit, as one hash per blockLen samples; the last hash covers the remainder.
type tape struct {
	h      hash.Hash
	n      int
	blocks []string
}

func (p *tape) step(z *Filter, err error) {
	if p.h == nil {
		p.h = sha256.New()
	}
	var buf [26]byte
	v, pos := z.Velocity(), z.Position()
	for i := range 3 {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v[i]))
		binary.LittleEndian.PutUint32(buf[12+i*4:], math.Float32bits(pos[i]))
	}
	if z.Resting() {
		buf[24] = 1
	}
	if err != nil {
		buf[25] = 1
	}
	p.h.Write(buf[:])
	if p.n++; p.n%blockLen == 0 {
		p.flush()
	}
}

func (p *tape) flush() {
	p.blocks = append(p.blocks, fmt.Sprintf("%x", p.h.Sum(nil))[:12])
	p.h.Reset()
}

// done returns the hashes of the whole run.
func (p *tape) done() []string {
	if p.n%blockLen != 0 {
		p.flush()
	}
	return p.blocks
}

// drive feeds a Filter samples of a body, and records after each.
type drive struct {
	t    *testing.T
	z    *Filter
	h    *hand
	step float32 // the dt of each sample given to the Filter
	tape tape
}

func newDrive(t *testing.T, seed uint64, calibrated bool) *drive {
	t.Helper()
	return &drive{t: t, z: &newRig(t, calibrated).z, step: dt,
		h: newHand(seed, 0.016, 0.0006, 0.031, 0.016, [3]float64{0.01, -0.006, 0.008})}
}

// feed gives the Filter the hand's sample with world acceleration wa, plus the extra rate and force noise.
func (d *drive) feed(wa [3]float64, extraGyro [3]float32, extraAcc [3]float32) {
	acc, gyro := d.h.sample(wa)
	for i := range 3 {
		acc[i] += extraAcc[i]
		gyro[i] += extraGyro[i]
	}
	d.tape.step(d.z, d.z.Update(d.step, acc, gyro))
}

func (d *drive) still(secs float64) {
	for range int(secs * rate) {
		d.feed([3]float64{}, [3]float32{}, [3]float32{})
	}
}

// strokeAlong is a stroke of dist metres in secs seconds along world x, from the start of the call.
func (d *drive) strokeAlong(dist, secs float64) {
	for i := range int(secs*rate) + 1 {
		d.feed(stroke(float64(i)*dt, dist, secs), [3]float32{}, [3]float32{})
	}
}

// goldenScenarios are the seeded IMU streams the Filter's output is pinned on.
var goldenScenarios = []struct {
	name string
	run  func(d *drive)
}{
	{"still, gravity calibrated", func(d *drive) { d.still(30) }},
	{"walking: stance and swing phases", func(d *drive) {
		d.still(4)
		for range 12 {
			d.strokeAlong(0.08, 0.5)
			d.still(0.6)
		}
	}},
	{"walking, gravity not calibrated", func(d *drive) {
		d.still(4)
		for range 10 {
			d.strokeAlong(0.08, 0.5)
			d.still(0.6)
		}
	}},
	{"a yaw turn", func(d *drive) {
		d.still(6)
		for range int(1.5 * rate) {
			d.feed([3]float64{}, [3]float32{0, 0, 0.8}, [3]float32{})
		}
		d.still(6)
	}},
	{"noise bursts in a rest", func(d *drive) {
		rng := newHand(99, 0, 0, 0, 0, [3]float64{}).rng
		burst := func(secs float64) {
			for range int(secs * rate) {
				d.feed([3]float64{}, [3]float32{float32(rng.NormFloat64() * 0.2), float32(rng.NormFloat64() * 0.2), float32(rng.NormFloat64() * 0.2)},
					[3]float32{float32(rng.NormFloat64() * 0.8), float32(rng.NormFloat64() * 0.8), float32(rng.NormFloat64() * 0.8)})
			}
		}
		d.still(8)
		burst(0.4)
		d.still(6)
		burst(0.2)
		d.still(4)
	}},
	{"a glide: speed kept through a coast", func(d *drive) {
		d.still(8)
		for i := range int(3.1 * rate) {
			a := 0.0
			switch ts := float64(i) * dt; {
			case ts < 0.3:
				a = 1
			case ts > 2.8:
				a = -1
			}
			d.feed([3]float64{a, 0, 0}, [3]float32{}, [3]float32{})
		}
		d.still(4)
	}},
	{"a gentle stroke, seen late by the window test", func(d *drive) {
		d.still(8)
		d.strokeAlong(0.03, 2)
		d.still(6)
	}},
	{"a stroke with dt of 1/90 s: a window of an odd number of samples", func(d *drive) {
		d.step = 1.0 / 90
		d.still(8)
		d.strokeAlong(0.05, 0.7)
		d.still(5)
	}},
	{"a Reset in the middle of the stream", func(d *drive) {
		d.still(6)
		d.strokeAlong(0.05, 0.7)
		d.still(1)
		d.z.Reset()
		d.still(5)
		d.strokeAlong(0.05, 0.7)
		d.still(4)
	}},
}

const goldenPath = "testdata/golden.txt"

// readGolden returns the golden file's lines: "arch scenario-index hash hash ...".
func readGolden(t *testing.T) map[string][]string {
	t.Helper()
	f, err := os.Open(goldenPath)
	if err != nil {
		if *updateGolden && os.IsNotExist(err) {
			return map[string][]string{}
		}
		t.Fatal(err)
	}
	defer f.Close()
	out := map[string][]string{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 3 {
			continue
		}
		out[fields[0]+" "+fields[1]] = fields[2:]
	}
	return out
}

func writeGolden(t *testing.T, g map[string][]string) {
	t.Helper()
	keys := make([]string, 0, len(g))
	for k := range g {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	for _, k := range keys {
		fmt.Fprintf(&b, "%s %s\n", k, strings.Join(g[k], " "))
	}
	if err := os.WriteFile(goldenPath, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

// What a Filter shows (velocity, position, whether it rests) after each sample of each scenario is the same bit for
// bit as when the file was written, on this architecture (the float32 results differ between arm64, which fuses a
// multiply and an add, and amd64, which does not).
func TestOutputIsPinnedBitForBit(t *testing.T) {
	golden := readGolden(t)
	for i, sc := range goldenScenarios {
		t.Run(sc.name, func(t *testing.T) {
			d := newDrive(t, uint64(11+i), !strings.Contains(sc.name, "not calibrated"))
			sc.run(d)
			got := d.tape.done()
			key := fmt.Sprintf("%s %d", runtime.GOARCH, i)
			if *updateGolden {
				golden[key] = got
				return
			}
			want, ok := golden[key]
			if !ok {
				t.Fatalf("no golden line %q in %s: run with -update-golden on this architecture", key, goldenPath)
			}
			for b := range got {
				if b >= len(want) || got[b] != want[b] {
					t.Fatalf("samples %d..%d differ from the golden (block %d); got %v blocks, want %v", b*blockLen, (b+1)*blockLen-1, b, len(got), len(want))
				}
			}
			if len(got) != len(want) {
				t.Fatalf("%d blocks, want %d", len(got), len(want))
			}
		})
	}
	if *updateGolden {
		writeGolden(t, golden)
	}
}
