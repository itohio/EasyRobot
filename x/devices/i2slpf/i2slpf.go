// Package i2slpf is the glue of the I2S low-pass test (drivers/i2slpf): the cutoff steps, the low-pass for the audio core, and the scope
// ring the audio core feeds and the display core reads. The filter is EasyRobot's (x/math/filter/iir): Bank designs every step with
// iir.NewButterworthLowPass once, on the core that may use float and allocate, and turns each design into integers (iir.DesignQ30); the
// audio core runs them with iir.Q30, which uses no float and allocates nothing (a float32 section costs about 2700 cycles a sample on the
// RP2040, which has no FPU, more than a block's time allows).
package i2slpf

import (
	"math"
	_ "unsafe" // TinyGo honours //go:section only in a package that imports unsafe

	"github.com/itohio/EasyRobot/x/devices/encoder"
	"github.com/itohio/EasyRobot/x/math/filter/iir"
)

const (
	// BlockFrames is the I2S block the audio core takes, frames; a block is 2*BlockFrames words, left and right interleaved.
	BlockFrames = 64
	// Steps is the number of cutoffs, a power of two (Filter.set masks the step with Steps-1; the assertion below fails to compile otherwise): step 0 is MinHz, the last step MaxHz, log-spaced between.
	Steps = 64
	// MinHz and MaxHz bound the cutoff.
	MinHz = 100
	MaxHz = 20000
)

// Filter.set masks the step with Steps-1, so Steps must be a power of two. This indexes a one-element array with Steps&(Steps-1): constant 0
// when Steps is a power of two, and "index out of bounds" at compile time otherwise.
var _ = [1]struct{}{}[Steps&(Steps-1)]

// Cutoff returns the cutoff of step in Hz, in whole Hz: MinHz * (MaxHz/MinHz)^(step/(Steps-1)).
func Cutoff(step int) int {
	step = min(max(step, 0), Steps-1)
	return int(math.Round(MinHz * math.Pow(float64(MaxHz)/MinHz, float64(step)/(Steps-1))))
}

// Bank holds the integer coefficients of every step, built once.
type Bank struct {
	q [Steps]iir.Q30Coeffs
}

// NewBank designs every step for the frame rate fs (the port's SampleRate(): what the clock really makes, not the 48 kHz asked) with
// iir.NewButterworthLowPass and converts it with iir.DesignQ30. It uses float and allocates: call it before the audio core starts.
func NewBank(fs float64) *Bank {
	k := new(Bank)
	for i := range k.q {
		b, a := iir.NewButterworthLowPass(2, float32(Cutoff(i)), float32(fs)).GetCoeffs()
		k.q[i] = iir.DesignQ30(b, a)
	}
	return k
}

// Filter is the stereo low-pass of the audio core: two iir.Q30 sections, one per channel, that run on every block, filter in or out
// (out, they follow the signal), so that switching it in has no start-up transient and the audio core's cost is the same either way.
type Filter struct {
	bank *Bank
	ch   [2]iir.Q30
	step int
}

// NewFilter returns a filter at the highest cutoff. It allocates, and panics on a nil bank: this runs at start-up, on the core that can
// report it, so that a filter never reaches the audio core without coefficients.
func NewFilter(bank *Bank) *Filter {
	if bank == nil {
		panic("i2slpf: NewFilter: nil bank")
	}
	f := &Filter{bank: bank}
	f.set(Steps - 1)
	return f
}

// set runs on the audio core, from Block, on every change of step (a turn of the knob, every 100 ms of a sweep), so it is RAM-resident like
// Block and its whole path is: no call at all, and no panic call either. The step is masked into range (Steps is a power of two), because
// an indexing failure would call runtime.lookupPanic.
//
// The nil test is not error handling: f and f.bank are never nil here (Block has already used f, and NewFilter refuses a nil bank), so it
// never fires. It is there only because the compiler's own nil check on a dereference is a call to runtime.nilPanic, in flash, and a check
// the compiler can see has been made first is not emitted. Without it set would have a call in it. scripts/check-ramfuncs.sh lists the calls
// of the RAM functions.
//
//go:section .ramfuncs
//go:noinline
func (f *Filter) set(step int) {
	if f == nil || f.bank == nil { // see above: it never fires, it keeps the compiler's nilPanic call out
		return
	}
	q := &f.bank.q[step&(Steps-1)]
	f.ch[0].Set(*q)
	f.ch[1].Set(*q)
	f.step = step & (Steps - 1)
}

// The knob. Its pins are as the board wires them, A on GP6 and B on GP7; its clockwise turn leads with B (lofi-pedal internal/input/
// encoder.go:6-8), the opposite of the device's standard convention, so the device is configured to count that way and the application
// keeps no sign of its own: a detent is EncoderCountsPerDetent counts, and clockwise is positive.
const EncoderCountsPerDetent = 4

// EncoderConfig is the configuration of x/devices/encoder for this board's knob: Reverse, so that clockwise counts up.
func EncoderConfig() encoder.Config { return encoder.Config{Reverse: true} }

// Block takes the words received (24-bit samples in the top 24 bits of each word, left and right interleaved) and fills tx with the
// words to send: filtered at step when on, the received words unchanged when off. A change of step applies to this block as a whole.
// It does not allocate and is RAM-resident on the RP2040 with the iir code it calls, so the audio core fetches nothing from flash while it
// runs (the soft-float-free integer path is what makes that possible).
//
//go:section .ramfuncs
//go:noinline
func (f *Filter) Block(step int, on bool, rx, tx []uint32) {
	if f == nil { // explicit, so the compiler adds no nil-check panic call (a call into flash)
		return
	}
	if step != f.step {
		f.set(min(max(step, 0), Steps-1)) // clamped here, so a step past the end holds the last step; set masks, it never wraps one in
	}
	for i := uint(0); i+1 < uint(len(rx)) && i+1 < uint(len(tx)); i += 2 { // unsigned, the tests are the bounds tests: no panic call
		xl, xr := int32(rx[i])>>8, int32(rx[i+1])>>8
		if on {
			tx[i], tx[i+1] = uint32(f.ch[0].Process(xl))<<8, uint32(f.ch[1].Process(xr))<<8
		} else {
			f.ch[0].Follow(xl)
			f.ch[1].Follow(xr)
			tx[i], tx[i+1] = rx[i], rx[i+1]
		}
	}
}

// The scope: the audio core keeps every Decimate-th left sample of what it sends in a ring, the display core takes a copy and finds a
// rising zero crossing to start the trace at, so the trace stands still.
const (
	// Decimate is the frames between scope samples: 12 kHz, a 128-pixel trace is 10.7 ms.
	Decimate = 4
	// RingSize is the scope ring's length (a power of two), samples of 16 bits.
	RingSize = 1024
	// Width is the trace's length in samples, one per display column.
	Width = 128
	// Snapshot is the samples the display core copies: the newest ones; the trigger is searched in the older part, which the audio core
	// cannot overwrite while the copy is taken (RingSize-Snapshot samples = 21 ms ahead of it).
	Snapshot = 768
)

// Scope is the ring. One core calls Feed, the other Copy; neither blocks the other.
type Scope struct {
	ring [RingSize]int16
	n    counter // the samples written, ever
}

// Feed takes a block of sent words (interleaved) and keeps every Decimate-th left sample, 16 bits. BlockFrames is a multiple of
// Decimate, so the phase is the same every block. It runs on the audio core, so it is RAM-resident and calls nothing in flash.
//
//go:section .ramfuncs
//go:noinline
func (s *Scope) Feed(tx []uint32) {
	if s == nil { // explicit, so the compiler adds no nil-check panic call (a call into flash)
		return
	}
	n := s.n.Load()
	for i := uint(0); i < uint(len(tx)); i += 2 * Decimate { // unsigned, the test is the bounds test: no panic call
		s.ring[n%RingSize] = int16(int32(tx[i]) >> 16)
		n++
	}
	s.n.Store(n) // after the samples: a reader sees only complete ones
}

// Copy copies the newest Snapshot samples, oldest first, into dst and returns how many samples the scope holds (fewer than Snapshot
// right after the start).
func (s *Scope) Copy(dst *[Snapshot]int16) int {
	n := s.n.Load()
	have := min(int(n), Snapshot)
	for i := 0; i < have; i++ {
		dst[Snapshot-have+i] = s.ring[(n-uint32(have)+uint32(i))%RingSize]
	}
	return have
}

// Trigger returns the start of a trace of width samples in snap: the first rising zero crossing (the mean of the four samples before it
// is negative, of the four from it on positive) in the older part of snap, so that a whole trace follows it. ok is false when there is
// none (silence, a constant, or a signal slower than the window); the trace then starts at the middle of the older part.
func Trigger(snap []int16, width int) (start int, ok bool) {
	last := len(snap) - width
	for i := 4; i < last && i+4 <= len(snap); i++ {
		if snap[i-1] < 0 && snap[i] >= 0 {
			var before, after int
			for k := 1; k <= 4; k++ {
				before += int(snap[i-k])
				after += int(snap[i+k-1])
			}
			if before < 0 && after > 0 {
				return i, true
			}
		}
	}
	return max(last/2, 0), false
}

// Gain returns the power of two (1, 2, ... 64) that scales the trace's peak to at most full height, and so the trace is not tiny for a
// quiet input: peak is the trace's largest |sample|.
func Gain(peak int) int {
	g := 1
	for g < 64 && peak*g*2 <= 32767 {
		g *= 2
	}
	return g
}

// SweepNext is one tick of the serial 'sweep': the step after step going up or down the 64 steps, turning at each end.
func SweepNext(step int, up bool) (next int, nextUp bool) {
	if up {
		step++
	} else {
		step--
	}
	if step >= Steps-1 {
		return Steps - 1, false
	}
	if step <= 0 {
		return 0, true
	}
	return step, up
}

// Command is a parsed serial line: Step is the new cutoff step or -1; Filter, Sweep and Display are 1 (on), 0 (off) or -1 (unchanged).
type Command struct{ Step, Filter, Sweep, Display int }

func is(b []byte, s string) bool {
	if len(b) != len(s) {
		return false
	}
	for i := range b {
		if b[i] != s[i] {
			return false
		}
	}
	return true
}

// ParseCommand reads one line without its newline: "sweep" or "sweep on", "sweep off", "filter on", "filter off", "display on", "display
// off", "step N" (N in 0..Steps-1). It does not allocate. ok is false for any other line.
func ParseCommand(b []byte) (c Command, ok bool) {
	c = Command{-1, -1, -1, -1}
	switch {
	case is(b, "sweep"), is(b, "sweep on"):
		c.Sweep = 1
	case is(b, "sweep off"):
		c.Sweep = 0
	case is(b, "filter on"):
		c.Filter = 1
	case is(b, "filter off"):
		c.Filter = 0
	case is(b, "display on"):
		c.Display = 1
	case is(b, "display off"):
		c.Display = 0
	case len(b) > 5 && len(b) <= 7 && is(b[:5], "step "):
		v := 0
		for _, ch := range b[5:] {
			if ch < '0' || ch > '9' {
				return Command{-1, -1, -1, -1}, false
			}
			v = v*10 + int(ch-'0')
		}
		if v >= Steps {
			return Command{-1, -1, -1, -1}, false
		}
		c.Step = v
	default:
		return Command{-1, -1, -1, -1}, false
	}
	return c, true
}
