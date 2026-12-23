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
