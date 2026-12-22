package k210dvp

import (
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices/camera"
)

// fakeEngine is a DVP whose conversion ends after busy polls, or never
// (stuck). It logs every call.
type fakeEngine struct {
	log   []string
	busy  int
	stuck bool
}

func (f *fakeEngine) clearArmed()      { f.log = append(f.log, "armed=0") }
func (f *fakeEngine) disableStartIRQ() { f.log = append(f.log, "irq off") }
func (f *fakeEngine) converting() bool {
	f.log = append(f.log, "poll")
	if f.stuck {
		return true
	}
	if f.busy > 0 {
		f.busy--
		return true
	}
	return false
}

func (f *fakeEngine) count(s string) (n int) {
	for _, l := range f.log {
		if l == s {
			n++
		}
	}
	return
}

// The handler must stop starting conversions before the interrupt is
// switched off: an interrupt that fires between the two, with the handler
// still armed, starts a conversion into a buffer that was just given back.
func TestAbandonClearsArmedBeforeIRQOff(t *testing.T) {
	f := &fakeEngine{}
	abandonCapture(f, settleTimeout)
	if !slices.Equal(f.log[:2], []string{"armed=0", "irq off"}) {
		t.Fatalf("calls %v: armed must be cleared first, then the interrupt switched off", f.log)
	}
}

// A conversion in flight keeps writing the buffer, so abandoning waits for it
// (and never disarms again once it is polling).
func TestAbandonWaitsForConversionInFlight(t *testing.T) {
	for range 50 {
		busy := rand.IntN(200) + 1
		f := &fakeEngine{busy: busy}
		if !abandonCapture(f, time.Minute) {
			t.Fatalf("busy %d: reported not idle", busy)
		}
		if f.busy != 0 || f.count("poll") != busy+1 {
			t.Fatalf("busy %d: returned with %d polls left after %d polls", busy, f.busy, f.count("poll"))
		}
		if f.count("armed=0") != 1 || f.count("irq off") != 1 || f.log[len(f.log)-1] != "poll" {
			t.Fatalf("busy %d: calls %v", busy, f.log[:3])
		}
	}
}

func TestAbandonIdleReturnsAtOnce(t *testing.T) {
	f := &fakeEngine{}
	if !abandonCapture(f, time.Minute) {
		t.Fatal("an idle DVP reported not idle")
	}
	if want := []string{"armed=0", "irq off", "poll"}; !slices.Equal(f.log, want) {
		t.Fatalf("calls %v, want %v", f.log, want)
	}
}

// A sensor that stopped mid-frame never ends the conversion: abandoning must
// say so, and within about the timeout.
func TestAbandonStalledSensorIsBounded(t *testing.T) {
	f := &fakeEngine{stuck: true}
	t0 := time.Now()
	idle := abandonCapture(f, 30*time.Millisecond)
	d := time.Since(t0)
	if idle {
		t.Fatal("a conversion that never finishes reported idle")
	}
	if d < 30*time.Millisecond || d > 2*time.Second {
		t.Fatalf("returned after %v, want about 30ms", d)
	}
}

func TestReadyToArm(t *testing.T) {
	f := &fakeEngine{}
	if err := readyToArm(f); err != nil || f.count("armed=0")+f.count("irq off") != 0 {
		t.Fatalf("idle DVP: err %v, calls %v", err, f.log)
	}
	f = &fakeEngine{busy: 3}
	if err := readyToArm(f); err != nil || f.busy != 0 {
		t.Fatalf("conversion finishing within the timeout: err %v, %d polls left", err, f.busy)
	}
	f = &fakeEngine{stuck: true}
	t0 := time.Now()
	if err := readyToArm(f); err != camera.ErrTimeout {
		t.Fatalf("stalled conversion: err %v, want ErrTimeout", err)
	}
	if d := time.Since(t0); d < settleTimeout || d > 2*time.Second {
		t.Fatalf("gave up after %v, want about %v", d, settleTimeout)
	}
}
