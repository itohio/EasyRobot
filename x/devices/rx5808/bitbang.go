package rx5808

import (
	"fmt"
	"sync"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
)

// DefaultHalfPeriod is the HalfPeriod a bus from NewBitBang starts with: the value the fpv-arena rig ran against
// real receivers. Set HalfPeriod to 0 for no wait, or to another value to change the clock.
const DefaultHalfPeriod = time.Microsecond

// BitBus is a DATA and CLK pair of GPIO lines shared by several receivers. Each receiver adds its own latch
// line with Device. One frame at a time goes out on the shared lines: a frame of one receiver is never
// interleaved with a frame of another.
type BitBus struct {
	// HalfPeriod is the least time between two edges on DATA and CLK. NewBitBang sets DefaultHalfPeriod (1 µs).
	// Zero is an explicit opt-out that adds no wait: use it only when the line driver is slower than the chip's
	// clock limit already (on a Raspberry Pi each Set is a system call). Set it before the first frame.
	HalfPeriod time.Duration

	data, clk Line

	mu   sync.Mutex
	last time.Time
}

// NewBitBang returns a bus over the shared DATA and CLK lines, paced at DefaultHalfPeriod. It touches no line.
func NewBitBang(data, clk Line) *BitBus {
	return &BitBus{HalfPeriod: DefaultHalfPeriod, data: data, clk: clk}
}

// Device returns the Bus of the receiver whose latch is le.
func (b *BitBus) Device(le Line) Bus { return bitDevice{bus: b, le: le} }

type bitDevice struct {
	bus *BitBus
	le  Line
}

// ShiftOut clocks the low bits of word out LSB first: latch low; per bit DATA = the bit, CLK high (the chip
// samples on the rising edge), CLK low; then latch high. A line error stops the frame at once and leaves the
// latch low, so the chip does not take a partial frame as a setting. The bits already clocked in stay in the
// chip's 25-bit shift register; the next full frame shifts 25 new bits through it, so the next full frame is
// what recovers the window.
func (d bitDevice) ShiftOut(word uint32, bits int) error {
	if bits < 1 || bits > 32 {
		return fmt.Errorf("rx5808: %d bits, want 1 to 32: %w", bits, devices.ErrInvalidSize)
	}
	b := d.bus
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.set(d.le, false); err != nil {
		return err
	}
	for i := range bits {
		if err := b.set(b.data, word>>uint(i)&1 != 0); err != nil {
			return err
		}
		if err := b.set(b.clk, true); err != nil {
			return err
		}
		if err := b.set(b.clk, false); err != nil {
			return err
		}
	}
	return b.set(d.le, true)
}

// set drives one line, keeping at least HalfPeriod between edges. It spins instead of sleeping: a sleep costs
// far more than the half period of a bus this fast. The caller holds b.mu.
func (b *BitBus) set(l Line, high bool) error {
	if b.HalfPeriod > 0 {
		for time.Since(b.last) < b.HalfPeriod {
		}
	}
	err := l.Set(high)
	if b.HalfPeriod > 0 {
		b.last = time.Now()
	}
	return err
}
