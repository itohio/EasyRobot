package k210dvp

import (
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices/camera"
)

// fakeEngine is a DVP whose conversion ends after busy polls, or never
// (stuck: the sensor has stopped). It logs every call. resume lets the
// sensor finish the frame; a conversion that finishes with the outputs on
// writes its buffer (dmaWrites).
type fakeEngine struct {
	log       []string
	busy      int
	stuck     bool
	off       bool // outputs are off
	dmaWrites int
}

// resume is the sensor sending the rest of the frame: the conversion ends.
func (f *fakeEngine) resume() {
	if !f.off && (f.stuck || f.busy > 0) {
		f.dmaWrites++
	}
	f.stuck, f.busy = false, 0
}

func (f *fakeEngine) setOutputs(on bool) {
	f.off = !on
	if on {
		f.log = append(f.log, "outputs on")
	} else {
		f.log = append(f.log, "outputs off")
	}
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
	if !slices.Equal(f.log[:3], []string{"armed=0", "irq off", "outputs off"}) {
		t.Fatalf("calls %v: armed must be cleared first, then the interrupt switched off, then the outputs", f.log)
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
		if f.count("armed=0") != 1 || f.count("irq off") != 1 || f.count("outputs off") != 1 || f.log[len(f.log)-1] != "poll" {
			t.Fatalf("busy %d: calls %v", busy, f.log[:4])
		}
	}
}

func TestAbandonIdleReturnsAtOnce(t *testing.T) {
	f := &fakeEngine{}
	if !abandonCapture(f, time.Minute) {
		t.Fatal("an idle DVP reported not idle")
	}
	if want := []string{"armed=0", "irq off", "outputs off", "poll"}; !slices.Equal(f.log, want) {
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

// The guarantee: once abandonCapture has returned, the DVP never writes the
// buffer, even if the sensor was stalled mid-frame and resumes later.
func TestAbandonedStalledConversionNeverWritesTheBuffer(t *testing.T) {
	f := &fakeEngine{stuck: true}
	if abandonCapture(f, 20*time.Millisecond) {
		t.Fatal("a stalled conversion reported idle")
	}
	f.resume()
	if f.dmaWrites != 0 {
		t.Fatalf("the conversion that resumed after the abandon wrote its buffer %d time(s)", f.dmaWrites)
	}
}

// The outputs stay off until the conversion has been seen to end, and come
// back on only then: arming earlier would let the stale frame write again.
func TestReadyToArmKeepsOutputsOffUntilTheConversionEnded(t *testing.T) {
	f := &fakeEngine{stuck: true}
	abandonCapture(f, 20*time.Millisecond)
	if err := readyToArm(f); err != camera.ErrTimeout || !f.off {
		t.Fatalf("stalled: err %v, outputs off %v; want ErrTimeout with the outputs still off", err, f.off)
	}
	f.resume()
	if err := readyToArm(f); err != nil || f.off {
		t.Fatalf("after the conversion ended: err %v, outputs off %v; want nil with the outputs on", err, f.off)
	}
	// a new conversion now writes
	f.busy = 1
	f.resume()
	if f.dmaWrites != 1 {
		t.Fatalf("the next frame wrote %d times, want 1", f.dmaWrites)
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
