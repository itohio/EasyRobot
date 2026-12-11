package i2s

import (
	"errors"
	"math/rand/v2"
	"testing"
)

const bookWords = 128

// fakeDMA stands in for the port: completion n fills the receive half n&1 with the block's number and finishes it in the book.
type fakeDMA struct {
	k  book
	rx [2][bookWords]uint32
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

// take and release as the port does them: the book decides, the caller reads the completion count.
func (f *fakeDMA) take(t *testing.T) uint32 {
	t.Helper()
	seq, err := f.k.take(f.n)
	if err != nil {
		t.Fatal(err)
	}
	return seq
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
			seq := f.take(t)
			half := seq & 1
			if got := f.rx[half][0]; got != seq+1 {
				t.Fatalf("run %d: half %d holds block %d, took block %d (a stale or unwritten block)", run, half, got-1, seq)
			}
			if !first && seq <= last {
				t.Fatalf("run %d: block numbers went from %d to %d", run, last, seq)
			}
			if f.n-seq != 1 {
				t.Fatalf("run %d: took block %d with %d finished: not the newest", run, seq, f.n)
			}
			if _, err := f.k.release(seq, f.n, false); err != nil {
				t.Fatalf("run %d: %v", run, err)
			}
			last, first = seq, false
		}
	}
}

// A late core skips whole blocks, counts each, and one resync. The book has no buffer to write to: a half the DMA may be reading is never
// the CPU's to clear.
func TestALateCoreSkipsWholeBlocksAndCountsThem(t *testing.T) {
	f := newFakeDMA()
	for range 4 { // blocks 0..3 finish, the core is still on block 0
		f.finish(false)
	}
	seq := f.take(t)
	if seq != 3 || seq&1 != 1 {
		t.Fatalf("took block %d (half %d), want the newest (3, half 1)", seq, seq&1)
	}
	if f.k.drops != 3 || f.k.resyncs != 1 || f.k.skips != 3 {
		t.Errorf("drops %d resyncs %d skips %d, want 3, 1, 3", f.k.drops, f.k.resyncs, f.k.skips)
	}
	// on time again: nothing more is counted
	if _, err := f.k.release(seq, f.n, false); err != nil {
		t.Fatal(err)
	}
	f.finish(false)
	f.take(t)
	if f.k.drops != 3 || f.k.resyncs != 1 {
		t.Errorf("an on-time block counted: drops %d resyncs %d", f.k.drops, f.k.resyncs)
	}
}

// The counters wrap like uint32 and the book keeps working across the wrap.
func TestTakeAcrossTheCounterWrap(t *testing.T) {
	f := newFakeDMA()
	f.n, f.k.done, f.k.taken = ^uint32(0)-1, ^uint32(0)-1, ^uint32(0)-1
	for range 5 {
		f.finish(false)
	}
	seq := f.take(t)
	if seq != f.n-1 || f.k.skips != 4 {
		t.Fatalf("took block %d with %d finished, skips %d, want the newest and 4", seq, f.n, f.k.skips)
	}
}

// A refused re-arm is a fault: counted, the re-arm is skipped, and the next take skips what is in flight (one drop, one resync) and still
// returns the newest finished block, in its own half. Restart then clears everything.
func TestARunningChannelIsNeverRearmedAndTheNextTakeSkipsWhatIsInFlight(t *testing.T) {
	f := newFakeDMA()
	if !f.finish(false) {
		t.Fatal("an idle channel must be re-armed")
	}
	seq := f.take(t)
	if seq != 0 || f.k.busyHits != 0 || f.k.drops != 0 {
		t.Fatalf("a healthy block: seq %d busy %d drops %d", seq, f.k.busyHits, f.k.drops)
	}
	f.k.release(seq, f.n, false)
	if f.finish(true) {
		t.Fatal("a running channel must not be re-armed")
	}
	if f.k.busyHits != 1 || f.n != 2 {
		t.Fatalf("busy hits %d, done %d: the fault is counted and the block still counts", f.k.busyHits, f.n)
	}
	seq = f.take(t)
	if seq != 1 {
		t.Fatalf("took block %d, want block 1", seq)
	}
	if f.k.drops != 1 || f.k.resyncs != 1 {
		t.Errorf("drops %d resyncs %d, want 1 and 1", f.k.drops, f.k.resyncs)
	}
	// handled once: the next healthy block does not drop again
	f.k.release(seq, f.n, false)
	f.finish(false)
	f.take(t)
	if f.k.drops != 1 || f.k.resyncs != 1 {
		t.Errorf("the fault was handled twice: drops %d resyncs %d", f.k.drops, f.k.resyncs)
	}
	// restart: block 0 again, all counts zero, nothing held
	f.k.restart(bookWords)
	if f.k != (book{words: bookWords}) {
		t.Errorf("restart left state behind: %+v", f.k)
	}
	f.n = 0
	f.finish(false)
	if seq := f.take(t); seq != 0 || f.rx[0][0] != 1 {
		t.Errorf("after restart the first block is %d, want block 0", seq)
	}
}

// A half is never out twice, and a half that is not out cannot be released.
func TestAHalfIsNeverOutTwiceAndReleasingAHalfNotHeldIsAnError(t *testing.T) {
	f := newFakeDMA()
	f.finish(false)
	f.finish(false)
	if _, err := f.k.release(0, f.n, false); !errors.Is(err, ErrNotHeld) {
		t.Fatalf("release before any take: %v, want ErrNotHeld", err)
	}
	seq := f.take(t)
	if _, err := f.k.take(f.n); !errors.Is(err, ErrBlockHeld) {
		t.Fatalf("second take while held: %v, want ErrBlockHeld", err)
	}
	if f.k.taken != seq+1 {
		t.Errorf("a refused take moved the sequence: taken %d", f.k.taken)
	}
	if _, err := f.k.release(seq+1, f.n, false); !errors.Is(err, ErrNotHeld) {
		t.Fatalf("release of another block: %v, want ErrNotHeld", err)
	}
	if !f.k.held {
		t.Fatal("a refused release gave the block back")
	}
	if _, err := f.k.release(seq, f.n, false); err != nil {
		t.Fatalf("release: %v", err)
	}
	if _, err := f.k.release(seq, f.n, false); !errors.Is(err, ErrNotHeld) {
		t.Fatalf("second release: %v, want ErrNotHeld", err)
	}
	// an old copy of a block cannot release the current one
	f.finish(false)
	cur := f.take(t)
	if _, err := f.k.release(seq, f.n, false); cur == seq || !errors.Is(err, ErrNotHeld) {
		t.Fatalf("release with the old block %d while %d is out: %v", seq, cur, err)
	}
}

// A block released after the DMA had started on it again is counted: the receive half was overwritten, or the transmit half read before it
// was written.
func TestALateReleaseIsCounted(t *testing.T) {
	f := newFakeDMA()
	f.finish(false)
	seq := f.take(t)
	if late, err := f.k.release(seq, f.n, false); err != nil || late || f.k.late != 0 {
		t.Fatalf("on time: late %v err %v count %d", late, err, f.k.late)
	}
	f.finish(false)
	seq = f.take(t)
	f.finish(false) // the next block finished while the caller held this one: its receive half is the other, but ours is next
	if late, err := f.k.release(seq, f.n, false); err != nil || !late || f.k.late != 1 {
		t.Fatalf("a block finished while held: late %v err %v count %d", late, err, f.k.late)
	}
	f.finish(false)
	seq = f.take(t)
	if late, err := f.k.release(seq, f.n, true); err != nil || !late || f.k.late != 2 {
		t.Fatalf("transmit channel running: late %v err %v count %d", late, err, f.k.late)
	}
	if f.k.held {
		t.Fatal("a late release must still give the block back")
	}
}

// The offset is consumed minus produced words: the FIFO levels cancel, so any fill of the FIFOs in step gives the port's lead, for every
// pair of formats.
func TestProgressOffset(t *testing.T) {
	for _, formats := range [][2]Format{{Philips, Philips}, {LeftJustified, Philips}, {Philips, LeftJustified}, {LeftJustified, LeftJustified}} {
		lead := txLead(formats[0], formats[1])
		for _, c := range []struct{ txLevel, rxLevel int32 }{{4, 0}, {3, 0}, {4, 1}, {3, 1}, {2, 0}, {0, 0}} {
			for _, pr := range []int32{0, 3, 17, 100} {
				// in step: the machine has taken lead more words than it pushed; the DMA fed the transmit FIFO txLevel ahead of that and
				// has not yet drained rxLevel of the pushed words
				pushed := pr + c.rxLevel
				taken := pushed + lead
				s := i2sProgress{pt0: taken + c.txLevel, pr0: pr, pt1: taken + c.txLevel, pr1: pr, txLevel: c.txLevel, rxLevel: c.rxLevel}
				if !s.stable() {
					t.Fatalf("%+v not stable", s)
				}
				if got := s.offset(); got != lead {
					t.Errorf("formats %v levels %+v pr %d: offset %d, want %d", formats, c, pr, got, lead)
				}
				if skewOdd(s.offset(), lead) {
					t.Errorf("formats %v levels %+v pr %d: in-step offset is odd skew", formats, c, pr)
				}
			}
		}
	}
	// one word of real skew shows, and it is odd
	s := i2sProgress{pt0: 20, pt1: 20, pr0: 10, pr1: 10, txLevel: 4, rxLevel: 0}
	if s.offset() != 6 || !skewOdd(s.offset(), 1) {
		t.Errorf("offset %d: want odd skew against lead 1", s.offset())
	}
	// two words skew is even (the frames stay whole, but the transmit is shifted by a frame)
	s.pt0, s.pt1 = 21, 21
	if skewOdd(s.offset(), 1) {
		t.Errorf("offset %d: two words of skew are even", s.offset())
	}
}

func TestTXLeadParity(t *testing.T) {
	for _, c := range []struct {
		rx, tx Format
		lead   int32
	}{{Philips, Philips, 1}, {LeftJustified, Philips, 0}, {Philips, LeftJustified, 0}, {LeftJustified, LeftJustified, -1}} {
		if got := txLead(c.rx, c.tx); got != c.lead {
			t.Errorf("rx %v tx %v: lead %d, want %d", c.rx, c.tx, got, c.lead)
		}
	}
	for off, odd := range map[int32]bool{1: false, 2: true, 0: true, 129: false, -1: false, 124: true} {
		if got := skewOdd(off, 1); got != odd {
			t.Errorf("offset %d: odd = %v, want %v", off, got, odd)
		}
	}
}

// A word that crosses between the reads makes the sample unstable (retried), in either direction.
func TestProgressStable(t *testing.T) {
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
func TestSkewRun(t *testing.T) {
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
func TestExtremesWindow(t *testing.T) {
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
