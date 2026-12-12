package noise

import (
	"os"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// The stereo dust is the accepted sound of the pedal image E4 (lofi-pedal 48e6719: "i love dust now"). It is a contract: the golden hashes in
// testdata/e4-golden are what E4's own code made, and these tests hold StereoDust to them bit for bit, and to noise.Dust's own l+r sample for
// sample.

const (
	goldBlocks  = 45000 // 60 s at 750 blocks a second
	goldRate    = 48046.875
	goldDustCap = 420426
	fnvBasis    = 14695981039346656037
)

func fnvw(h uint64, v int32) uint64 { return (h ^ uint64(uint32(v))) * 1099511628211 }

// goldDust is one dust row of golden.tsv.
type goldDust struct {
	name                 string
	seed                 uint32
	params               EventParams
	tone                 int
	stereo, sum, mainSum uint64
}

var paramRE = regexp.MustCompile(`MeanQ:(\d+) Care:(\d+) Scale:(\d+) Width:(\d+) Cluster:(\d+) Win:(\d+)\} tone (\d+)`)

func goldRows(t *testing.T) []goldDust {
	t.Helper()
	raw, err := os.ReadFile("testdata/e4-golden/golden.tsv")
	if err != nil {
		t.Fatal(err)
	}
	var rows []goldDust
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n")[1:] {
		f := strings.Split(line, "\t")
		if f[0] != "dust" {
			continue
		}
		m := paramRE.FindStringSubmatch(f[5])
		if m == nil {
			t.Fatalf("params %q", f[5])
		}
		n := func(i int) int32 { v, _ := strconv.Atoi(m[i]); return int32(v) }
		u := func(s string) uint64 {
			v, err := strconv.ParseUint(s, 10, 64)
			if err != nil {
				t.Fatal(err)
			}
			return v
		}
		seed, _ := strconv.Atoi(f[2])
		rows = append(rows, goldDust{name: f[1], seed: uint32(seed),
			params: EventParams{MeanQ: uint32(n(1)), Care: n(2), Scale: n(3), Width: n(4), Cluster: n(5), Win: n(6)}, tone: int(n(7)),
			stereo: u(f[6]), sum: u(f[8]), mainSum: u(f[11])})
	}
	if len(rows) != 12 {
		t.Fatalf("%d dust rows in golden.tsv, want 12", len(rows))
	}
	return rows
}

func newStereoFor(g goldDust) *StereoDust {
	d := NewStereoDust(g.seed, goldRate)
	d.SetCap(goldDustCap)
	d.Apply(g.params)
	d.SetBrightness(g.tone)
	return d
}

func plainFor(g goldDust) *Dust {
	d := NewDust(goldRate, g.seed, 25, 2, 0.15)
	d.SetCap(goldDustCap)
	d.Apply(g.params)
	d.SetBrightness(g.tone)
	return d
}

// The 12 dust runs of E4, bit for bit: the hash of L and R, the hash of L+R, and L+R against the unmodified noise.Dust, frame by frame.
func TestStereoDustIsE4sDustBitForBit(t *testing.T) {
	for _, g := range goldRows(t) {
		s, x := newStereoFor(g), plainFor(g)
		hs, hsum, hx := uint64(fnvBasis), uint64(fnvBasis), uint64(fnvBasis)
		l, r, xl, xr := make([]int32, 64), make([]int32, 64), make([]int32, 64), make([]int32, 64)
		mism := 0
		for b := 0; b < goldBlocks; b++ {
			clear(l)
			clear(r)
			clear(xl)
			clear(xr)
			s.Process(l, r)
			x.Process(xl, xr)
			for i := range l {
				hs = fnvw(fnvw(hs, l[i]), r[i])
				hsum = fnvw(hsum, l[i]+r[i])
				hx = fnvw(hx, xl[i]+xr[i])
				if l[i]+r[i] != xl[i]+xr[i] {
					mism++
				}
			}
		}
		if hs != g.stereo {
			t.Errorf("%s seed %d: L,R hash %d, E4's %d", g.name, g.seed, hs, g.stereo)
		}
		if hsum != g.sum || hx != g.mainSum || mism != 0 {
			t.Errorf("%s seed %d: L+R hash %d (E4 %d), noise.Dust l+r hash %d (golden %d), %d frames where L+R != l+r", g.name, g.seed, hsum, g.sum, hx, g.mainSum, mism)
		}
	}
}

// settings the equality and the ear tests run at.
var stereoSettings = []struct {
	name   string
	params EventParams
	tone   int
}{
	{"defaults", EventParams{MeanQ: 5342, Care: 3, Scale: 180, Width: 16384, Cluster: 3, Win: 1921}, 10},
	{"rate10-cluster10", EventParams{MeanQ: 1281, Care: 3, Scale: 180, Width: 16384, Cluster: 10, Win: 1921}, 10},
	{"width0", EventParams{MeanQ: 5342, Care: 3, Scale: 180, Width: 0, Cluster: 3, Win: 1921}, 10},
	{"width10-dull", EventParams{MeanQ: 5342, Care: 3, Scale: 180, Width: 32768, Cluster: 3, Win: 1921}, 2},
}

func stereoPair(seed uint32, p EventParams, tone int) (*StereoDust, *Dust) {
	s := NewStereoDust(seed, goldRate)
	s.SetCap(goldDustCap)
	s.Apply(p)
	s.SetBrightness(tone)
	x := NewDust(goldRate, seed, 25, 2, 0.15)
	x.SetCap(goldDustCap)
	x.Apply(p)
	x.SetBrightness(tone)
	return s, x
}

// L+R is noise.Dust's l+r in 64-frame blocks and in odd lengths, over 60 s, 3 seeds, 4 settings; the particle counts agree.
func TestStereoDustMonoEqualsDust(t *testing.T) {
	for _, sc := range stereoSettings {
		for _, seed := range []uint32{2, 77, 90210} {
			s, x := stereoPair(seed, sc.params, sc.tone)
			xl, xr, el, er := make([]int32, 128), make([]int32, 128), make([]int32, 128), make([]int32, 128)
			frames, particles := 0, 0
			for b := 0; frames < 2882812; b++ {
				n := 64
				if b%7 == 3 {
					n = 1 + b*13%128 // odd lengths too
				}
				clear(xl[:n])
				clear(xr[:n])
				clear(el[:n])
				clear(er[:n])
				ev := x.Events()
				x.Process(xl[:n], xr[:n])
				s.Process(el[:n], er[:n])
				particles += int(x.Events() - ev)
				for i := range n {
					if el[i]+er[i] != xl[i]+xr[i] {
						t.Fatalf("%s seed %d: frame %d: L+R = %d, noise.Dust's l+r = %d", sc.name, seed, frames+i, el[i]+er[i], xl[i]+xr[i])
					}
				}
				frames += n
			}
			if particles < 100 {
				t.Errorf("%s seed %d: only %d particles in 60 s: the test says nothing", sc.name, seed, particles)
			}
			if x.Events() != s.Events() {
				t.Errorf("%s seed %d: %d particles, noise.Dust %d", sc.name, seed, s.Events(), x.Events())
			}
		}
	}
}

// The ears differ per particle: at the defaults, in at least 90 % of the particles the louder ear's peak is more than 20 % above the other's
// (98-99 % in E4), and at width 0 almost none.
func TestStereoDustPerParticle(t *testing.T) {
	share := func(p EventParams, seed uint32) (n, apart int) {
		s, _ := stereoPair(seed, p, 10)
		l, r := make([]int32, 64), make([]int32, 64)
		var pl, pr int32
		in, quiet := false, 0
		flush := func() {
			if in {
				n++
				if hi, lo := max(pl, pr), min(pl, pr); hi > 0 && float64(hi-lo)/float64(hi) > 0.2 {
					apart++
				}
			}
			pl, pr, in = 0, 0, false
		}
		for b := 0; b < 2882812/64; b++ {
			clear(l)
			clear(r)
			s.Process(l, r)
			for i := range l {
				if abs32(l[i]) > 300 || abs32(r[i]) > 300 { // -88 dBFS: a particle is sounding
					in, quiet = true, 0
					pl, pr = max(pl, abs32(l[i])), max(pr, abs32(r[i]))
				} else if in {
					if quiet++; quiet > 240 { // 5 ms of quiet ends a particle
						flush()
					}
				}
			}
		}
		flush()
		return
	}
	for _, seed := range []uint32{5, 6, 7} {
		n, apart := share(stereoSettings[0].params, seed)
		t.Logf("seed %d: %d particles, %d with the ears' peaks > 20 %% apart (%.0f %%)", seed, n, apart, 100*float64(apart)/float64(n))
		if n < 400 || float64(apart) < 0.9*float64(n) {
			t.Errorf("seed %d: %d of %d particles differ between the ears, want at least 90 %%", seed, apart, n)
		}
	}
	if n, apart := share(stereoSettings[2].params, 5); n < 400 || apart > n/20 {
		t.Errorf("width 0: %d of %d particles differ between the ears, want almost none", apart, n)
	}
}

// Neither ear passes the cap, in the busiest setting at full width, and the cap does hold some samples; L+R stays the sum.
func TestStereoDustEarsStayUnderTheCap(t *testing.T) {
	p := EventParams{MeanQ: 1281, Care: 3, Scale: 180, Width: 32768, Cluster: 10, Win: 1921}
	s, x := stereoPair(3, p, 10)
	l, r, xl, xr := make([]int32, 64), make([]int32, 64), make([]int32, 64), make([]int32, 64)
	held := 0
	for b := 0; b < goldBlocks; b++ {
		clear(l)
		clear(r)
		clear(xl)
		clear(xr)
		s.Process(l, r)
		x.Process(xl, xr)
		for i := range l {
			if abs32(l[i]) > goldDustCap || abs32(r[i]) > goldDustCap {
				t.Fatalf("an ear is past the cap: %d, %d", l[i], r[i])
			}
			if abs32(l[i]) == goldDustCap || abs32(r[i]) == goldDustCap {
				held++
			}
			if l[i]+r[i] != xl[i]+xr[i] {
				t.Fatal("L+R is not the sum")
			}
		}
	}
	if held == 0 {
		t.Error("no sample was held at the cap: the test says nothing")
	}
}

// The warp takes brightness steps off and gives them back: SetBrightMod(2) then (0) leaves L+R at noise.Dust's.
func TestStereoDustBrightModIsReversible(t *testing.T) {
	s, x := stereoPair(9, stereoSettings[0].params, 10)
	s.SetBrightMod(2)
	s.SetBrightMod(0)
	xl, xr, el, er := make([]int32, 64), make([]int32, 64), make([]int32, 64), make([]int32, 64)
	for b := 0; b < 2882812/3/64; b++ {
		clear(xl)
		clear(xr)
		clear(el)
		clear(er)
		x.Process(xl, xr)
		s.Process(el, er)
		for i := range el {
			if el[i]+er[i] != xl[i]+xr[i] {
				t.Fatalf("block %d frame %d: L+R %d, noise.Dust %d", b, i, el[i]+er[i], xl[i]+xr[i])
			}
		}
	}
}

// Process allocates nothing.
func TestStereoDustAllocatesNothing(t *testing.T) {
	s, _ := stereoPair(4, stereoSettings[1].params, 10)
	l, r := make([]int32, 64), make([]int32, 64)
	if n := testing.AllocsPerRun(200, func() { clear(l); clear(r); s.Process(l, r) }); n != 0 {
		t.Errorf("Process allocated %v times", n)
	}
}
