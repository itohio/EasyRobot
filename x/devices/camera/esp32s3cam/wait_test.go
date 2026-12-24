package esp32s3cam

import (
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices/esp32s3/gdma"
)

// pollRX is an RXChannel that only answers Status, from a script.
type pollRX struct {
	RXChannel
	script []gdma.Status
	polls  int
}

func (p *pollRX) Status() gdma.Status { s := p.script[p.polls]; p.polls++; return s }

// Capture's final wait must give the scheduler a turn between polls: on TinyGo's cooperative scheduler a loop that never yields stops every other
// goroutine for the frame time (two frame periods, or the whole timeout on a missing VSYNC).
func TestWaitDMAYieldsBetweenPolls(t *testing.T) {
	rx := &pollRX{script: []gdma.Status{0, 0, 0, 1 << 1}} // three polls that find nothing, then the end of the frame
	yields := 0
	got := waitDMA(rx, func() { yields++ }, func() time.Time { return time.Unix(0, 0) }, time.Unix(1, 0))
	if !got.EOF() || rx.polls != 4 {
		t.Fatalf("returned %#x after %d polls, want EOF after 4", uint32(got), rx.polls)
	}
	if yields != 3 {
		t.Fatalf("yielded %d times, want 3 (once after each poll that found nothing)", yields)
	}
}

func TestWaitDMAStopsAtTheDeadlineWithoutPollingAgain(t *testing.T) {
	rx := &pollRX{script: make([]gdma.Status, 8)}
	yields, ticks := 0, 0
	clock := func() time.Time { ticks++; return time.Unix(int64(ticks), 0) } // each look at the clock is one second later
	got := waitDMA(rx, func() { yields++ }, clock, time.Unix(3, 0))          // looks at 1 s and 2 s: two rounds, then the deadline
	if got != 0 || rx.polls != 2 || yields != 2 {
		t.Fatalf("returned %#x after %d polls and %d yields, want 0 after 2 and 2", uint32(got), rx.polls, yields)
	}
	fresh := &pollRX{script: make([]gdma.Status, 1)}
	if w := waitDMA(fresh, func() {}, func() time.Time { return time.Unix(5, 0) }, time.Unix(3, 0)); w != 0 || fresh.polls != 0 {
		t.Fatalf("expired at once: returned %#x after %d polls, want 0 and none", uint32(w), fresh.polls)
	}
}

// pinScript is a VSYNC pin that reads low for lows reads and high after.
type pinScript struct{ lows, reads int }

func (p *pinScript) Get() bool { p.reads++; return p.reads > p.lows }

func TestWaitLevelYieldsWhileTheLevelIsNotThereAndOnlyThen(t *testing.T) {
	p, yields := &pinScript{lows: 5}, 0
	if !waitLevel(p, true, func() { yields++ }, func() time.Time { return time.Unix(0, 0) }, time.Unix(1, 0)) {
		t.Fatal("the level came, waitLevel said it did not")
	}
	if yields != 5 {
		t.Fatalf("%d yields for 5 polls that found the wrong level, want 5 (one between two polls, none once the level is there)", yields)
	}
	if p, yields := (&pinScript{}), 0; !waitLevel(p, true, func() { yields++ }, func() time.Time { return time.Unix(0, 0) }, time.Unix(1, 0)) || yields != 0 {
		t.Fatalf("a level already there: %d yields, want 0", yields)
	}
}

func TestWaitLevelWithNoYieldIsTight(t *testing.T) {
	p := &pinScript{lows: 3}
	if !waitLevel(p, true, nil, func() time.Time { return time.Unix(0, 0) }, time.Unix(1, 0)) || p.reads != 4 {
		t.Fatalf("a nil yield: reads %d, want 4 and the level found", p.reads)
	}
}

func TestWaitLevelGivesUpAtTheDeadline(t *testing.T) {
	p, yields := &pinScript{lows: 1 << 30}, 0
	secs := int64(0)
	clock := func() time.Time { secs++; return time.Unix(secs, 0) }
	if waitLevel(p, true, func() { yields++ }, clock, time.Unix(3, 0)) {
		t.Fatal("no level ever came but waitLevel said it did")
	}
	if yields == 0 || yields > 3 {
		t.Fatalf("%d yields before the deadline, want 1 to 3", yields)
	}
}
