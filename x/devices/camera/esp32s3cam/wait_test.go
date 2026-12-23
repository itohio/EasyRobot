package esp32s3cam

import "testing"

// Capture's final wait must give the scheduler a turn between polls: on TinyGo's cooperative scheduler a loop that never yields stops every other
// goroutine for the frame time (two frame periods, or the whole timeout on a missing VSYNC).
func TestWaitDMAYieldsBetweenPolls(t *testing.T) {
	statuses := []uint32{0, 0, 0, dmaSucEOF} // three polls that find nothing, then the end of the frame
	polls, yields := 0, 0
	got := waitDMA(
		func() uint32 { s := statuses[polls]; polls++; return s },
		func() { yields++ },
		func() bool { return false },
	)
	if got != dmaSucEOF || polls != 4 {
		t.Fatalf("returned %#x after %d polls, want %#x after 4", got, polls, uint32(dmaSucEOF))
	}
	if yields != 3 {
		t.Fatalf("yielded %d times, want 3 (once after each poll that found nothing)", yields)
	}
}

func TestWaitDMAStopsAtTheDeadlineWithoutPollingAgain(t *testing.T) {
	polls, yields, checks := 0, 0, 0
	got := waitDMA(
		func() uint32 { polls++; return 0 },
		func() { yields++ },
		func() bool { checks++; return checks > 2 }, // two rounds, then the deadline
	)
	if got != 0 || polls != 2 || yields != 2 {
		t.Fatalf("returned %#x after %d polls and %d yields, want 0 after 2 and 2", got, polls, yields)
	}
	if w := waitDMA(func() uint32 { t.Fatal("polled after the deadline"); return 0 }, func() {}, func() bool { return true }); w != 0 {
		t.Fatalf("expired at once returned %#x", w)
	}
}
