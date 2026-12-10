package devices

import (
	"math/rand/v2"
	"testing"
)

const bookWords = 128

// fakeDMA stands in for the port: completion n fills the receive half n&1 with the block's number and finishes it in the book.
type fakeDMA struct {
	k  i2sBook
	rx [2][bookWords]uint32
	tx [2][I2SMaxBlockFrames * 2]uint32
	n  uint32 // blocks finished so far
}

func newFakeDMA() *fakeDMA {
	f := &fakeDMA{}
	f.k.restart(bookWords)
	return f
}

func (f *fakeDMA) finish(busy bool) (rearm bool) {
	for i := range f.rx[f.n&1] {
		f.rx[f.n&1][i] = f.n + 1 // never zero, so a block that was not written is visible
	}
	f.n++
	return f.k.complete(busy)
}

// Whatever the schedule of completions and takes (the audio core on time, one block late, many blocks late), the block taken is the DMA
// half it was received into, carries its own number (never a stale one), numbers only go up, and a late core is moved to the newest finished block.
func TestEveryBlockTakenIsTheOneTheDMAFinishedInThatHalf(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for run := 0; run < 200; run++ {
		f := newFakeDMA()
		var last uint32
		first := true
		for step := 0; step < 400; step++ {
			for i := rng.IntN(4); i >= 0; i-- { // 0 to 4 blocks finish before the core looks (usually 1)
				f.finish(false)
			}
			if f.n == f.k.taken {
				continue
			}
			half := f.k.take(f.n, &f.tx)
			seq := f.k.seq
			if half != seq&1 {
				t.Fatalf("run %d: block %d taken from half %d, it was received into half %d", run, seq, half, seq&1)
			}
			if got := f.rx[half][0]; got != seq+1 {
				t.Fatalf("run %d: half %d holds block %d, took block %d (a stale or unwritten block)", run, half, got-1, seq)
			}
			if !first && seq <= last {
				t.Fatalf("run %d: block numbers went from %d to %d", run, last, seq)
			}
			if f.n-seq > 2 {
				t.Fatalf("run %d: took block %d with %d finished: not the newest or the one before", run, seq, f.n)
			}
			if bookWords%2 != 0 {
				t.Fatal("blocks must be an even number of words")
			}
			last, first = seq, false
		}
	}
}

// A late core drops whole blocks, counts each drop and one resync, and clears the transmit twins it skipped: the carry restarts.
func TestALateCoreDropsWholeBlocksCountsThemAndClearsTheTwins(t *testing.T) {
	f := newFakeDMA()
	for b := range f.tx {
		for i := range f.tx[b][:bookWords] {
			f.tx[b][i] = 0xAAAA0000 + uint32(b)
		}
	}
	f.k.rxCarry = [2]uint32{1, 2}
	for range 4 { // blocks 0..3 finish, the core is still on block 0
		f.finish(false)
	}
	half := f.k.take(f.n, &f.tx)
	if f.k.seq != 3 || half != 1 {
		t.Fatalf("took block %d from half %d, want the newest (3, half 1)", f.k.seq, half)
	}
	if f.k.drops != 3 || f.k.resyncs != 1 || f.k.overruns != 3 {
		t.Errorf("drops %d resyncs %d overruns %d, want 3, 1, 3", f.k.drops, f.k.resyncs, f.k.overruns)
	}
	if f.k.rxCarry != [2]uint32{} {
		t.Error("the carry survived a drop")
	}
	// the dropped blocks 0, 1, 2: twins 0, 1, 0 are cleared; the newest block's twin (half 1) was cleared by block 1's drop as well, so the
	// caller fills it: what must never remain is the old pattern the DMA would replay
	for b := range f.tx[:] {
		for _, w := range f.tx[b][:bookWords] {
			if w == 0xAAAA0000+uint32(b) {
				t.Fatalf("twin %d still holds the stale pattern", b)
			}
		}
	}
}

// A refused re-arm is a fault: counted, the re-arm is skipped, and the next take drops what is in flight (twins cleared, resync, drop) and
// still returns the newest finished block, in its own half. Restart then clears everything.
func TestARunningChannelIsNeverRearmedAndTheNextTakeDropsWhatIsInFlight(t *testing.T) {
	f := newFakeDMA()
	for b := range f.tx {
		for i := range f.tx[b][:bookWords] {
			f.tx[b][i] = 0xBBBB0000
		}
	}
	if !f.finish(false) {
		t.Fatal("an idle channel must be re-armed")
	}
	half := f.k.take(f.n, &f.tx)
	if half != 0 || f.k.busyHits != 0 || f.k.drops != 0 {
		t.Fatalf("a healthy block: half %d busy %d drops %d", half, f.k.busyHits, f.k.drops)
	}
	if f.finish(true) {
		t.Fatal("a running channel must not be re-armed")
	}
	if f.k.busyHits != 1 || f.k.done != 2 {
		t.Fatalf("busy hits %d, done %d: the fault is counted and the block still counts", f.k.busyHits, f.k.done)
	}
	half = f.k.take(f.n, &f.tx)
	if f.k.seq != 1 || half != 1 {
		t.Fatalf("took block %d from half %d, want block 1 from half 1", f.k.seq, half)
	}
	if f.k.drops != 1 || f.k.resyncs != 1 {
		t.Errorf("drops %d resyncs %d, want 1 and 1", f.k.drops, f.k.resyncs)
	}
	for b := range f.tx[:] {
		for _, w := range f.tx[b][:bookWords] {
			if w != 0 {
				t.Fatalf("twin %d not silent after the fault", b)
			}
		}
	}
	// handled once: the next healthy block does not drop again
	f.finish(false)
	f.k.take(f.n, &f.tx)
	if f.k.drops != 1 || f.k.resyncs != 1 {
		t.Errorf("the fault was handled twice: drops %d resyncs %d", f.k.drops, f.k.resyncs)
	}
	// restart: block 0 again, all counts zero
	f.k.restart(bookWords)
	if f.k != (i2sBook{words: bookWords}) {
		t.Errorf("restart left state behind: %+v", f.k)
	}
	f.n = 0
	f.finish(false)
	if half := f.k.take(f.n, &f.tx); half != 0 || f.k.seq != 0 || f.rx[0][0] != 1 {
		t.Errorf("after restart the first block is %d from half %d, want block 0 from half 0", f.k.seq, half)
	}
}

// The chip's port claim: one port value holds it; Stop (i2sRelease) frees it so a new port, or the same one again, can take it.
func TestI2SClaim(t *testing.T) {
	var inUse, a, b bool
	if !i2sAcquire(&inUse, &a) || !inUse || !a {
		t.Fatal("a free chip: the first port must get the claim")
	}
	if !i2sAcquire(&inUse, &a) {
		t.Error("the holder asking again (Configure then Start) must still hold it")
	}
	if i2sAcquire(&inUse, &b) || b {
		t.Fatal("a second port value must not get a claim that is held")
	}
	i2sRelease(&inUse, &b) // a stale or never-owning port's Stop: it must not free the owner's claim
	if !inUse || !a {
		t.Fatal("a port that does not hold the claim freed it")
	}
	i2sRelease(&inUse, &a) // Stop
	if inUse || a {
		t.Fatal("Stop did not give the claim back")
	}
	i2sRelease(&inUse, &a) // a second Stop is harmless
	if !i2sAcquire(&inUse, &b) || !b || !inUse {
		t.Fatal("a new port after Stop must get the claim")
	}
	if i2sAcquire(&inUse, &a) {
		t.Fatal("the stopped port must not take a claim another port holds (its Configure or Start fails)")
	}
	i2sRelease(&inUse, &b)
	if !i2sAcquire(&inUse, &a) || !a {
		t.Fatal("the same port value must be able to Configure/Start again after Stop")
	}
}

// The offset is consumed minus produced words: the FIFO levels cancel, so any fill of the FIFOs in step gives I2STXLead. The old measure (DMA
// progress alone, pt - pr) read I2STXLead + txLevel + rxLevel, which flipped between 5 and 6 with the levels and counted odd blocks at rest.
func TestI2SProgressOffset(t *testing.T) {
	for _, c := range []struct{ txLevel, rxLevel int32 }{{4, 0}, {3, 0}, {4, 1}, {3, 1}, {2, 0}, {0, 0}} {
		for _, pr := range []int32{0, 3, 17, 100} {
			// in step: the machine has taken I2STXLead more words than it pushed; the DMA fed the transmit FIFO txLevel ahead of that and
			// has not yet drained rxLevel of the pushed words
			pushed := pr + c.rxLevel
			taken := pushed + I2STXLead
			s := i2sProgress{pt0: taken + c.txLevel, pr0: pr, pt1: taken + c.txLevel, pr1: pr, txLevel: c.txLevel, rxLevel: c.rxLevel}
			if !s.stable() {
				t.Fatalf("%+v not stable", s)
			}
			if got := s.offset(); got != I2STXLead {
				t.Errorf("levels %+v pr %d: offset %d, want %d", c, pr, got, I2STXLead)
			}
			if I2SSkewOdd(s.offset()) {
				t.Errorf("levels %+v pr %d: in-step offset is odd skew", c, pr)
			}
		}
	}
	// one word of real skew shows, and it is odd
	s := i2sProgress{pt0: 20, pt1: 20, pr0: 10, pr1: 10, txLevel: 4, rxLevel: 0}
	if s.offset() != 6 || !I2SSkewOdd(s.offset()) || I2SSkew(s.offset()) != 5 {
		t.Errorf("offset %d skew %d", s.offset(), I2SSkew(s.offset()))
	}
	// two words skew is even (the frames stay whole, but the transmit is shifted by a frame)
	s.pt0, s.pt1 = 21, 21
	if I2SSkewOdd(s.offset()) || I2SSkew(s.offset()) != 6 {
		t.Errorf("offset %d skew %d", s.offset(), I2SSkew(s.offset()))
	}
}

// A word that crosses between the reads makes the sample unstable (retried), in either direction.
func TestI2SProgressStable(t *testing.T) {
	base := i2sProgress{pt0: 9, pt1: 9, pr0: 4, pr1: 4, txLevel: 4, rxLevel: 1}
	if !base.stable() {
		t.Fatal("equal reads must be stable")
	}
	s := base
	s.pt1++
	if s.stable() {
		t.Error("a transmit word between the reads is unstable")
	}
	s = base
	s.pr1++
	if s.stable() {
		t.Error("a receive word between the reads is unstable")
	}
	// the false offset such a sample would give: the level read before the DMA moved a word, the progress after
	s = base
	s.pt0, s.pt1 = 10, 10 // the DMA wrote one more word into the FIFO after the level was read
	if s.offset() == base.offset() {
		t.Error("test setup: the stale level must change the offset")
	}
}

// Odd skew counts once per run of i2sOddRun blocks in a row; one or two odd blocks never count, an in-step block ends a run.
func TestI2SSkewRun(t *testing.T) {
	run := uint32(0)
	counted := 0
	feed := func(odd bool) {
		var c bool
		run, c = i2sSkewRun(run, odd)
		if c {
			counted++
		}
	}
	// one bad sample, in step, two bad, in step: nothing counts
	for _, odd := range []bool{true, false, true, true, false, true, false, false} {
		feed(odd)
	}
	if counted != 0 || run != 0 {
		t.Fatalf("counted %d run %d after isolated odd samples, want 0 and 0", counted, run)
	}
	// three in a row count once, and a longer run still counts once
	for range 10 {
		feed(true)
	}
	if counted != 1 || run != i2sOddRun {
		t.Fatalf("counted %d run %d after a run of 10, want 1 and %d", counted, run, i2sOddRun)
	}
	// it is over when a block is in step; the next run counts again
	feed(false)
	feed(true)
	feed(true)
	if counted != 1 {
		t.Fatalf("two odd blocks after a clean one counted (%d)", counted)
	}
	feed(true)
	if counted != 2 {
		t.Fatalf("counted %d, want 2 after the second run", counted)
	}
	// the run the third odd block completes is the one that counts
	if r, c := i2sSkewRun(2, true); r != i2sOddRun || !c {
		t.Errorf("i2sSkewRun(2, odd) = %d, %v", r, c)
	}
	if r, c := i2sSkewRun(i2sOddRun, true); r != i2sOddRun || c {
		t.Errorf("i2sSkewRun(%d, odd) = %d, %v: a long run counts once", i2sOddRun, r, c)
	}
}

// The window extremes: restarted only by a moved request counter, folded by the audio core; counters are not part of it.
func TestI2SExtremesWindow(t *testing.T) {
	e := i2sExtremesRestart()
	if int32(e.offMin) != 0x7FFFFFFF || int32(e.offMax) != -0x80000000 || e.lateMax != 0 {
		t.Fatalf("empty window %+v", e)
	}
	e = e.late(7).offset(1)
	if e.lateMax != 7 || int32(e.offMin) != 1 || int32(e.offMax) != 1 {
		t.Fatalf("first sample must set both extremes: %+v", e)
	}
	e = e.late(3).late(9).offset(-2).offset(5).offset(1)
	if e.lateMax != 9 || int32(e.offMin) != -2 || int32(e.offMax) != 5 {
		t.Fatalf("extremes %+v, want late 9, off -2..5", e)
	}

	// the request protocol: nothing moves, nothing restarts; any number of requests between two blocks make one restart
	var req, seen uint32
	if next, restart := i2sNewWindow(req, seen); restart || next != 0 {
		t.Fatal("no request, no restart")
	}
	req += 3 // three NewWindow calls before the audio core looks
	next, restart := i2sNewWindow(req, seen)
	if !restart || next != 3 {
		t.Fatalf("three requests: restart %v seen %d, want one restart and seen 3", restart, next)
	}
	seen = next
	if _, restart := i2sNewWindow(req, seen); restart {
		t.Fatal("a request must restart once")
	}
	req, seen = ^uint32(0), ^uint32(0)
	req++ // the counter wraps
	if _, restart := i2sNewWindow(req, seen); !restart {
		t.Fatal("a wrapped counter is still a request")
	}
}
