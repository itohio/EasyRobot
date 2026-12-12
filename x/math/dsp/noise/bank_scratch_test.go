package noise

import (
	"math"
	"math/cmplx"
	"os"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// The bank scratch is the accepted sound of the pedal image E4 (lofi-pedal 48e6719). The golden hashes in testdata/e4-golden are what E4's own
// code made; these tests hold BankScratch to them bit for bit, and to the per-turn behaviour the spec states.

const goldScratchCap = 2107123

var scratchParamRE = regexp.MustCompile(`Scale:(\d+) Width:(\d+) Period:(\d+) Revs:(\d+) Count:(\d+) Decay:(\d+) Vary:(\d+)`)

type goldScratch struct {
	name   string
	seed   uint32
	params ScratchParams
	hash   uint64
	hits   uint64
}

func goldScratchRows(t *testing.T) []goldScratch {
	t.Helper()
	raw, err := os.ReadFile("testdata/e4-golden/golden.tsv")
	if err != nil {
		t.Fatal(err)
	}
	var rows []goldScratch
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n")[1:] {
		f := strings.Split(line, "\t")
		if f[0] != "scratch" {
			continue
		}
		m := scratchParamRE.FindStringSubmatch(f[5])
		if m == nil {
			t.Fatalf("params %q", f[5])
		}
		n := func(i int) int32 { v, _ := strconv.Atoi(m[i]); return int32(v) }
		seed, _ := strconv.Atoi(f[2])
		h, err := strconv.ParseUint(f[6], 10, 64)
		if err != nil {
			t.Fatal(err)
		}
		hits, _ := strconv.Atoi(f[7])
		rows = append(rows, goldScratch{name: f[1], seed: uint32(seed), hash: h, hits: uint64(hits),
			params: ScratchParams{Scale: n(1), Width: n(2), Period: n(3), Revs: n(4), Count: n(5), Decay: n(6), Vary: n(7)}})
	}
	if len(rows) != 12 {
		t.Fatalf("%d scratch rows in golden.tsv, want 12", len(rows))
	}
	return rows
}

func newBankFor(seed uint32, p ScratchParams) *BankScratch {
	s := NewBankScratch(seed)
	s.SetCap(goldScratchCap)
	s.Apply(p)
	return s
}

// The 12 scratch runs of E4, bit for bit: 60 s of 64-frame blocks, FNV-1a over l then r, and the number of hits.
func TestBankScratchIsE4sScratchBitForBit(t *testing.T) {
	for _, g := range goldScratchRows(t) {
		s := newBankFor(g.seed, g.params)
		h := uint64(fnvBasis)
		l, r := make([]int32, 64), make([]int32, 64)
		for b := 0; b < goldBlocks; b++ {
			clear(l)
			clear(r)
			s.Process(l, r)
			for i := range l {
				h = fnvw(fnvw(h, l[i]), r[i])
			}
		}
		if h != g.hash || s.Cost.Starts != g.hits {
			t.Errorf("%s seed %d: hash %d (%d hits), E4's %d (%d hits)", g.name, g.seed, h, s.Cost.Starts, g.hash, g.hits)
		}
	}
}

// --- the per-turn behaviour (the pedal's rs_scratch_test.go, on ScratchParams directly) ---

const bankPort = 48046.875

// bankParams are the pedal's compiled settings at a Depth Vary and Width step (0 to 10) with 256 revolutions: the whole run is one scratch.
func bankParams(vary, width int32) ScratchParams {
	return ScratchParams{Scale: 7208, Width: width * 3277, Period: 86484, Revs: 256, Count: 1, Vary: vary * 3277}
}

func bankRun(seed uint32, p ScratchParams, revs int) (l, r []int32, sc *BankScratch, period int) {
	sc = NewBankScratch(seed)
	sc.Apply(p)
	period = int(p.Period)
	n := (revs*period/64 + 1) * 64
	l, r = make([]int32, n), make([]int32, n)
	for i := 0; i < n; i += 64 {
		sc.Process(l[i:i+64], r[i:i+64])
	}
	return
}

// peaks returns the index of the largest |l|+|r| of each revolution (a window of one period from the start).
func bankPeaks(l, r []int32, period, revs int) []int {
	var out []int
	for k := 0; k < revs; k++ {
		best, bi := int32(0), -1
		for i := k * period; i < (k+1)*period && i < len(l); i++ {
			if v := abs32(l[i]) + abs32(r[i]); v > best {
				best, bi = v, i
			}
		}
		if bi >= 0 {
			out = append(out, bi)
		}
	}
	return out
}

func pearson(a, b []float64) float64 {
	var ma, mb float64
	for i := range a {
		ma += a[i]
		mb += b[i]
	}
	ma /= float64(len(a))
	mb /= float64(len(b))
	var sab, saa, sbb float64
	for i := range a {
		sab += (a[i] - ma) * (b[i] - mb)
		saa += (a[i] - ma) * (a[i] - ma)
		sbb += (b[i] - mb) * (b[i] - mb)
	}
	return sab / math.Sqrt(saa*sbb)
}

func fftc(x []complex128) []complex128 {
	n := len(x)
	if n == 1 {
		return x
	}
	ev, od := make([]complex128, n/2), make([]complex128, n/2)
	for i := 0; i < n/2; i++ {
		ev[i], od[i] = x[2*i], x[2*i+1]
	}
	ev, od = fftc(ev), fftc(od)
	out := make([]complex128, n)
	for k := 0; k < n/2; k++ {
		t := cmplx.Rect(1, -2*math.Pi*float64(k)/float64(n)) * od[k]
		out[k], out[k+n/2] = ev[k]+t, ev[k]-t
	}
	return out
}

// centroidHz is the spectral centroid of x (Hann window, zero padded to 8192) at the port's rate.
func centroidHz(x []float64) float64 {
	n := 8192
	buf := make([]complex128, n)
	for i, v := range x {
		w := 0.5 - 0.5*math.Cos(2*math.Pi*(float64(i)+0.5)/float64(len(x)))
		buf[i] = complex(v*w, 0)
	}
	sp := fftc(buf)
	var num, den float64
	for k := 1; k < n/2; k++ {
		p := real(sp[k])*real(sp[k]) + imag(sp[k])*imag(sp[k])
		num += p * float64(k) * bankPort / float64(n)
		den += p
	}
	return num / den
}

func bankMono(v int) []float64 {
	n := int(rsBankLen[v])
	x := make([]float64, n)
	for i := range x {
		x[i] = 0.5 * (float64(rsBankData[2*(int(rsBankOff[v])+i)]) + float64(rsBankData[2*(int(rsBankOff[v])+i)+1]))
	}
	return x
}

// A scratch is hit once per revolution at the rpm for Revs revolutions with no fade at the defaults: over 100 revolutions the same variant is
// played each turn, a period apart within the hit-time wobble (+-0.3 ms each end), each hit has the shape of the last (corr >= 0.90) and the level
// of the first and last 20 differ by under 1 dB.
func TestBankScratchRepeatsEachRevolution(t *testing.T) {
	for _, vary := range []int32{0, 10} {
		p := bankParams(vary, 3)
		p.Revs = 128 // the default Length
		const revs = 100
		l, r, sc, period := bankRun(7, p, revs)
		if sc.Cost.Starts < revs-1 || sc.Cost.Starts > revs+1 {
			t.Errorf("vary %d: %d hits in %d revolutions", vary, sc.Cost.Starts, revs)
		}
		pk := bankPeaks(l, r, period, revs)
		if len(pk) < revs-2 {
			t.Fatalf("vary %d: only %d revolutions have a hit", vary, len(pk))
		}
		worst := 1.0
		var lvl []float64
		for k := 2; k < len(pk)-1; k++ { // the first and the last window may hold a partial hit
			if d := pk[k] - pk[k-1] - period; d < -2*int(bankJit)-1 || d > 2*int(bankJit)+1 {
				t.Errorf("vary %d: revolution %d is %d samples off the period", vary, k, d)
			}
			a, b := make([]float64, 1500), make([]float64, 1500)
			for i := range a {
				a[i] = float64(l[pk[k-1]-100+i] + r[pk[k-1]-100+i])
				b[i] = float64(l[pk[k]-100+i] + r[pk[k]-100+i])
			}
			worst = math.Min(worst, pearson(a, b))
			lvl = append(lvl, 20*math.Log10(float64(abs32(l[pk[k]])+abs32(r[pk[k]])+1)))
		}
		first, last := 0.0, 0.0
		for i := 0; i < 20; i++ {
			first += lvl[i] / 20
			last += lvl[len(lvl)-1-i] / 20
		}
		t.Logf("vary %d variant %d: %d hits; worst successive-hit corr %.4f; level first/last 20: %.1f / %.1f dB", vary, sc.sl[0].v, sc.Cost.Starts, worst, first, last)
		if worst < 0.9 {
			t.Errorf("vary %d: successive hits correlate only %.3f", vary, worst)
		}
		if math.Abs(first-last) > 1 {
			t.Errorf("vary %d: the level moved %.1f dB over the run", vary, last-first)
		}
	}
}

// All variants are reachable and Vary limits them: at 0 only the two middle ones, at 10 all eight.
func TestBankVaryChoosesVariants(t *testing.T) {
	seen := func(vary int32) (m [rsBankVariants]bool) {
		for seed := uint32(1); seed <= 400; seed++ {
			p := bankParams(vary, 3)
			p.Revs = 128
			sc := NewBankScratch(seed)
			sc.Apply(p)
			m[sc.sl[0].v] = true
		}
		return
	}
	for v, ok := range seen(0) {
		if want := v == 3 || v == 4; ok != want {
			t.Errorf("Vary 0: variant %d seen %v", v, ok)
		}
	}
	for v, ok := range seen(10) {
		if !ok {
			t.Errorf("Vary 10: variant %d never chosen", v)
		}
	}
}

// What plays is the recording: for each variant (a seed that draws it) the spectral centroid of the first hit, mono, is that of the bank's window
// within 25 % (the gain matrix and the wobble change the level and the balance, not the spectrum).
func TestBankPlayedCentroid(t *testing.T) {
	done := map[int32]bool{}
	for seed := uint32(1); seed <= 200 && len(done) < rsBankVariants; seed++ {
		p := bankParams(10, 0) // width 0: the mono sum
		probe := NewBankScratch(seed)
		probe.Apply(p)
		v := probe.sl[0].v
		if done[v] {
			continue
		}
		done[v] = true
		l, r, _, period := bankRun(seed, p, 2)
		pk := bankPeaks(l, r, period, 2)
		if len(pk) == 0 {
			t.Fatalf("variant %d: no hit", v)
		}
		w := make([]float64, rsBankLen[v])
		p0 := pk[0] - 100 // the stored window starts 2 ms (96 frames) before the onset; the peak is near the onset
		for i := range w {
			if p0+i >= 0 && p0+i < len(l) {
				w[i] = float64(l[p0+i]) // width 0: l == r
			}
		}
		got, want := centroidHz(w), centroidHz(bankMono(int(v)))
		t.Logf("variant %d: played centroid %.0f Hz, bank %.0f Hz", v, got, want)
		if math.Abs(got-want) > 0.25*want {
			t.Errorf("variant %d: played centroid %.0f Hz, the bank's %.0f Hz", v, got, want)
		}
	}
	if len(done) < rsBankVariants {
		t.Errorf("only %d variants drawn", len(done))
	}
}

// Width 0 is the recording's mono sum on both channels; width 10 keeps the recorded difference (a stereo variant differs between L and R).
func TestBankWidth(t *testing.T) {
	for seed := uint32(1); seed <= 100; seed++ {
		probe := NewBankScratch(seed)
		probe.Apply(bankParams(10, 0))
		if probe.sl[0].v != 7 { // stuck0: lr corr 0.56 in the bank
			continue
		}
		l, r, _, _ := bankRun(seed, bankParams(10, 0), 2)
		for i := range l {
			if l[i] != r[i] {
				t.Fatalf("width 0: L != R at %d", i)
			}
		}
		l, r, _, _ = bankRun(seed, bankParams(10, 10), 2)
		diff := 0
		for i := range l {
			if l[i] != r[i] {
				diff++
			}
		}
		if diff < 500 {
			t.Errorf("width 10: L and R differ at only %d samples", diff)
		}
		return
	}
	t.Fatal("no seed drew variant 7")
}

// The seed decides the sound.
func TestBankScratchDeterministic(t *testing.T) {
	grab := func(seed uint32) (h uint64) {
		p := bankParams(0, 3)
		p.Revs = 128
		sc := NewBankScratch(seed)
		sc.Apply(p)
		l, r := make([]int32, 64), make([]int32, 64)
		for b := 0; b < 6000; b++ {
			clear(l)
			clear(r)
			sc.Process(l, r)
			for i := range l {
				h = h*1099511628211 + uint64(uint32(l[i])) + 31*uint64(uint32(r[i]))
			}
		}
		return
	}
	if grab(3) != grab(3) {
		t.Error("the same seed gave two different renders")
	}
	if grab(3) == grab(4) {
		t.Error("two seeds gave the same render")
	}
}

// Turning Vary while a scratch is on the record changes what plays at once (its next hit), not after its Length (up to 256 revolutions): a
// scratch born under Vary 0 (variants 3 or 4) is redrawn when the control goes to 10, so all eight variants turn up across seeds.
func TestBankVaryAppliesToScratchesOnTheRecord(t *testing.T) {
	var seen [rsBankVariants]bool
	for seed := uint32(1); seed <= 400; seed++ {
		p := bankParams(0, 3)
		p.Revs = 128
		sc := NewBankScratch(seed)
		sc.Apply(p)
		if v := sc.sl[0].v; v != 3 && v != 4 {
			t.Fatalf("Vary 0 gave variant %d", v)
		}
		l, r := make([]int32, 64), make([]int32, 64)
		for b := 0; b < 50; b++ {
			sc.Process(l, r)
		}
		p.Vary = 10 * 3277
		sc.Apply(p)
		seen[sc.sl[0].v] = true
	}
	for v, ok := range seen {
		if !ok {
			t.Errorf("variant %d never drawn after Vary went to 10", v)
		}
	}
}

// The warp's hook: the next hit comes period x (1 + pmod / 2^20) +-1 sample after the last one, for pmod 0, +5040 and -5040 (and +-14 samples of
// the hit wobble each end, so the gap is checked on the scheduled time, which is what the wobble is added to).
func TestBankSetPeriodModMovesThePeriod(t *testing.T) {
	for _, pm := range []int32{0, 5040, -5040} {
		p := bankParams(0, 3)
		sc := NewBankScratch(5)
		sc.Apply(p)
		sc.SetPeriodMod(pm)
		l, r := make([]int32, 64), make([]int32, 64)
		var times []int64
		last := sc.sl[0].k
		for b := 0; len(times) < 6; b++ {
			clear(l)
			clear(r)
			sc.Process(l, r)
			if sc.sl[0].k != last {
				last = sc.sl[0].k
				times = append(times, int64(b))
			}
		}
		want := float64(p.Period) * (1 + float64(pm)/(1<<20))
		got := float64(times[5]-times[1]) * 64 / 4 // blocks between hits 1 and 5 (4 gaps), in samples
		if math.Abs(got-want) > 64+1 {
			t.Errorf("pmod %d: gaps average %.0f samples, want %.0f +-64 (block resolution)", pm, got, want)
		}
		// exact: the scheduled time of the next hit moves by period x pmod / 2^20 (+-1)
		sc2 := NewBankScratch(5)
		sc2.Apply(p)
		sc2.SetPeriodMod(pm)
		q := &sc2.sl[0]
		before := q.until
		sc2.step(q)
		if d := q.until - before; math.Abs(float64(d)-want) > 1 {
			t.Errorf("pmod %d: step moves the schedule by %d, want %.1f +-1", pm, d, want)
		}
	}
}

// Process adds to l and r and allocates nothing.
func TestBankScratchAllocatesNothing(t *testing.T) {
	s := newBankFor(1, ScratchParams{Scale: 7208, Width: 32768, Period: 86484, Revs: 32, Count: 4, Vary: 32768})
	l, r := make([]int32, 64), make([]int32, 64)
	if n := testing.AllocsPerRun(2000, func() { clear(l); clear(r); s.Process(l, r) }); n != 0 {
		t.Errorf("Process allocated %v times", n)
	}
	for i := range l {
		l[i], r[i] = 777, -777
	}
	s.Process(l, r)
	if l[0] == 0 && r[0] == 0 {
		t.Log("(the block was between hits)")
	}
}

// The cost, from the ops model (19 a sounding frame plus 4 for the clamp, 40 a voice): one hit that fills a 64-frame block, and four scratches.
func TestBankScratchCostModel(t *testing.T) {
	if got, want := uint64(64)*(bankOpsRun+bankOpsActive)+bankOpsVoice, uint64(1512); got != want {
		t.Errorf("a hit filling a block: %d ops, the spec says %d", got, want)
	}
	if got, want := 4*(uint64(64)*(bankOpsRun+bankOpsActive)+bankOpsVoice), uint64(6048); got != want {
		t.Errorf("four overlapping hits: %d ops, the spec says %d", got, want)
	}
}

// rsDB is round(10^(-i/40) x 32768).
func TestBankScratchDBTable(t *testing.T) {
	for i, v := range rsDB {
		if want := int32(math.Round(math.Pow(10, -float64(i)/40) * (1 << 15))); v != want {
			t.Errorf("rsDB[%d] = %d, want %d", i, v, want)
		}
	}
}

// Revs is capped at MaxBankRevs (256: the pedal's longest Length), whatever the caller passes.
func TestBankScratchRevsCap(t *testing.T) {
	s := NewBankScratch(1)
	s.Apply(ScratchParams{Scale: 7208, Period: 86484, Revs: 100000, Count: 1})
	if s.revs != MaxBankRevs || MaxBankRevs != 256 {
		t.Errorf("Revs 100000 gives %d, want %d (256)", s.revs, MaxBankRevs)
	}
	s.Apply(ScratchParams{Scale: 7208, Period: 86484, Revs: 0, Count: 1})
	if s.revs != 1 {
		t.Errorf("Revs 0 gives %d, want 1", s.revs)
	}
}

// The cost the ops model counts over 60 s of the golden settings (the figures of the report): dearest block and the mean of the blocks that sound.
func TestBankScratchCostReport(t *testing.T) {
	for _, g := range goldScratchRows(t) {
		if g.seed != 77 {
			continue
		}
		s := newBankFor(g.seed, g.params)
		l, r := make([]int32, 64), make([]int32, 64)
		for b := 0; b < goldBlocks; b++ {
			clear(l)
			clear(r)
			s.Process(l, r)
		}
		c := s.Cost
		t.Logf("%-32s %3d hits, %5d of %d blocks sound, mean %5.0f ops a sounding block, dearest %d ops, all blocks mean %.1f", g.name, c.Starts, c.ActiveBlocks, c.Blocks,
			float64(c.BlockOps)/float64(max(c.ActiveBlocks, 1)), c.BlockOpsMax, float64(c.BlockOps)/float64(c.Blocks))
		if c.BlockOpsMax > 6048 {
			t.Errorf("%s: a block of %d ops is over the four-voice bound 6048", g.name, c.BlockOpsMax)
		}
	}
}

// BenchmarkBankScratchBlock is the host time of one 64-frame block with four scratches, each hit starting as soon as the last ends (the worst case).
func BenchmarkBankScratchBlock(b *testing.B) {
	s := newBankFor(1, ScratchParams{Scale: 7208, Width: 32768, Period: 86484, Revs: 32, Count: 4, Vary: 32768})
	l, r := make([]int32, 64), make([]int32, 64)
	for i := 0; i < b.N; i++ {
		for j := range s.sl {
			if q := &s.sl[j]; q.left == 0 {
				q.until = 0
			}
		}
		clear(l)
		clear(r)
		s.Process(l, r)
	}
}
