package encoder

import (
	"sync/atomic"
	"testing"
	"time"
)

// 500 of 1000 counts in at least 60 ms is at most 500 rpm (0.5 rev / 0.06 s * 60). The reading used to stay 0 for 100
// seconds, because a time in microseconds was compared with the update interval as if it were nanoseconds.
func TestRPMUpdatesAfterTheInterval(t *testing.T) {
	d := New(nil, nil, Config{CountsPerRevolution: 1000, UpdateInterval: 20 * time.Millisecond})
	d.Reset()
	atomic.AddInt64(&d.position, 500)
	time.Sleep(60 * time.Millisecond)
	if rpm := d.RPM(); rpm <= 0 || rpm > 500.5 {
		t.Errorf("RPM = %v after 500 counts in >= 60 ms, want a value in (0, 500]", rpm)
	}
}
