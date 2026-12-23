package rx5808

import (
	"errors"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

// event is one Set on a fake line.
type event struct {
	line byte // 'D' data, 'C' clock, 'L' and 'M' the two latches
	high bool
}

// recorder collects the events of every line of one fake bus, in call order.
type recorder struct {
	mu     sync.Mutex
	events []event
	failAt int  // fail the n-th Set (1-based); 0 never
	yield  bool // let other goroutines run between edges
}

type fakeLine struct {
	name byte
	rec  *recorder
}

var errLine = errors.New("line failed")

func (l fakeLine) Set(high bool) error {
	l.rec.mu.Lock()
	if l.rec.failAt > 0 && len(l.rec.events)+1 == l.rec.failAt {
		l.rec.mu.Unlock()
		return errLine
	}
	l.rec.events = append(l.rec.events, event{l.name, high})
	l.rec.mu.Unlock()
	if l.rec.yield {
		runtime.Gosched()
	}
	return nil
}

func newFakeBus(rec *recorder) (shared *BitBus, first, second Bus) {
	shared = NewBitBang(fakeLine{'D', rec}, fakeLine{'C', rec})
	return shared, shared.Device(fakeLine{'L', rec}), shared.Device(fakeLine{'M', rec})
}

// expectedPins renders the edge sequence of one frame for an LSB-first bit string: latch low, then per bit
// data, clock high, clock low, then latch high.
func expectedPins(latch byte, bits string) string {
	var b strings.Builder
	b.WriteString(string(latch) + "0 ")
	for _, c := range bits {
		b.WriteString("D" + string(c) + " C1 C0 ")
	}
	b.WriteString(string(latch) + "1")
	return b.String()
}

func render(events []event) string {
	parts := make([]string, len(events))
	for i, e := range events {
		v := byte('0')
		if e.high {
			v = '1'
		}
		parts[i] = string(e.line) + string(v)
	}
	return strings.Join(parts, " ")
}

func TestBitBangFrameEdgesAndBitOrder(t *testing.T) {
	rec := &recorder{}
	_, first, second := newFakeBus(rec)

	// The 5658 MHz frame, 0x503B1: address 0001 (LSB first: 1000), write bit 1, register 0x281D LSB first in 20 bits.
	const bits = "1000" + "1" + "10111000000101000000"
	if err := first.ShiftOut(0x503B1, 25); err != nil {
		t.Fatal(err)
	}
	if got, want := render(rec.events), expectedPins('L', bits); got != want {
		t.Fatalf("edges:\n got %s\nwant %s", got, want)
	}

	rec.events = rec.events[:0]
	if err := second.ShiftOut(0b101, 3); err != nil {
		t.Fatal(err)
	}
	if got, want := render(rec.events), expectedPins('M', "101"); got != want {
		t.Fatalf("second receiver's edges:\n got %s\nwant %s", got, want)
	}
}

func TestBitBangRefusesBadLengths(t *testing.T) {
	rec := &recorder{}
	_, first, _ := newFakeBus(rec)
	for _, n := range []int{0, -1, 33} {
		if err := first.ShiftOut(1, n); err == nil {
			t.Errorf("%d bits accepted", n)
		}
	}
	if len(rec.events) != 0 {
		t.Fatalf("a refused frame moved lines: %s", render(rec.events))
	}
}

func TestBitBangDoesNotLatchAfterAFailedEdge(t *testing.T) {
	rec := &recorder{failAt: 5}
	_, first, _ := newFakeBus(rec)
	if err := first.ShiftOut(0x503B1, 25); !errors.Is(err, errLine) {
		t.Fatalf("err = %v, want the line's error", err)
	}
	if last := rec.events[len(rec.events)-1]; last.line == 'L' && last.high {
		t.Fatal("frame latched after a failed edge")
	}
}

// Two receivers share DATA and CLK: their frames must not interleave, whatever the scheduler does between edges.
func TestSharedBusFramesDoNotInterleave(t *testing.T) {
	rec := &recorder{yield: true}
	_, first, second := newFakeBus(rec)
	const frames = 20
	var wg sync.WaitGroup
	for _, dev := range []Bus{first, second} {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range frames {
				if err := dev.ShiftOut(0x503B1, 25); err != nil {
					t.Error(err)
					return
				}
			}
		}()
	}
	wg.Wait()
	// 1 latch-low + 25*3 clock edges + 1 latch-high per frame; a frame is its own latch's low .. high.
	const perFrame = 1 + 25*3 + 1
	if len(rec.events) != 2*frames*perFrame {
		t.Fatalf("%d events, want %d", len(rec.events), 2*frames*perFrame)
	}
	for i := 0; i < len(rec.events); i += perFrame {
		latch := rec.events[i].line
		if (latch != 'L' && latch != 'M') || rec.events[i].high {
			t.Fatalf("event %d = %v, want a latch going low", i, rec.events[i])
		}
		end := rec.events[i+perFrame-1]
		if end.line != latch || !end.high {
			t.Fatalf("frame at %d: ends with %v, want its latch going high (frames interleaved)", i, end)
		}
		for _, e := range rec.events[i+1 : i+perFrame-1] {
			if e.line == 'L' || e.line == 'M' {
				t.Fatalf("frame at %d: latch %c touched mid-frame (frames interleaved)", i, e.line)
			}
		}
	}
}

func TestBitBangHalfPeriod(t *testing.T) {
	rec := &recorder{}
	shared, first, _ := newFakeBus(rec)
	shared.HalfPeriod = 20 * time.Microsecond
	start := time.Now()
	if err := first.ShiftOut(0x503B1, 25); err != nil {
		t.Fatal(err)
	}
	// 77 edges, each at least a half period after the one before it.
	if el := time.Since(start); el < 76*shared.HalfPeriod {
		t.Fatalf("frame took %v, want >= %v", el, 76*shared.HalfPeriod)
	}
}

func TestBitBangShiftOutAllocatesNothing(t *testing.T) {
	rec := &recorder{events: make([]event, 0, 4096)}
	_, first, _ := newFakeBus(rec)
	if n := testing.AllocsPerRun(20, func() {
		rec.events = rec.events[:0]
		first.ShiftOut(0x503B1, 25)
	}); n != 0 {
		t.Fatalf("bit-bang ShiftOut: %v allocs", n)
	}
}

// A bus made by NewBitBang paces its edges by default: the value fpv-arena ran, not "no wait", so a first
// board run on a fast MCU does not clock the chip faster than it can follow.
func TestNewBitBangPacesEdgesByDefault(t *testing.T) {
	rec := &recorder{}
	shared, first, _ := newFakeBus(rec)
	if shared.HalfPeriod != DefaultHalfPeriod || DefaultHalfPeriod != time.Microsecond {
		t.Fatalf("HalfPeriod = %v, DefaultHalfPeriod = %v, want both 1µs", shared.HalfPeriod, DefaultHalfPeriod)
	}
	start := time.Now()
	if err := first.ShiftOut(0x503B1, 25); err != nil {
		t.Fatal(err)
	}
	if el := time.Since(start); el < 76*DefaultHalfPeriod {
		t.Fatalf("a default frame took %v, want >= %v (77 edges, one half period apart)", el, 76*DefaultHalfPeriod)
	}
}

// Zero stays an explicit opt-out: no wait, and the bus does not even read the clock.
func TestBitBangZeroHalfPeriodIsNoWait(t *testing.T) {
	rec := &recorder{}
	shared, first, _ := newFakeBus(rec)
	shared.HalfPeriod = 0
	if err := first.ShiftOut(0x503B1, 25); err != nil {
		t.Fatal(err)
	}
	if !shared.last.IsZero() {
		t.Fatal("a zero HalfPeriod still stamped the clock")
	}
}
