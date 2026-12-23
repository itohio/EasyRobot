package tx

import "time"

// systemClock is the default Clock: the wall clock and real timers.
type systemClock struct{}

func (systemClock) Now() time.Time { return time.Now() }

func (systemClock) NewTimer(d time.Duration) Timer {
	return &systemTimer{t: time.NewTimer(d)}
}

type systemTimer struct{ t *time.Timer }

func (s *systemTimer) C() <-chan time.Time { return s.t.C }

// Reset re-arms the timer; a value from an earlier expiry that nobody
// received is discarded first, so it cannot fire early.
func (s *systemTimer) Reset(d time.Duration) {
	if !s.t.Stop() {
		select {
		case <-s.t.C:
		default:
		}
	}
	s.t.Reset(d)
}

func (s *systemTimer) Stop() { s.t.Stop() }
