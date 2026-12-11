// Package i2slpf is the glue of the I2S low-pass test (drivers/i2slpf): the cutoff steps, the low-pass made of EasyRobot's IIR filter
// (x/math/filter/iir) for the audio core, and the scope ring the audio core feeds and the display core reads. The filter is not
// rewritten here: Bank builds every step's coefficients with iir.NewButterworthLowPass, once, on the core that may allocate; the audio
// core only calls iir.Process and iir.SetCoeffs, which do not allocate.
package i2slpf

import (
	"math"
	"sync/atomic"

	"github.com/itohio/EasyRobot/x/math/filter/iir"
)

const (
	// SampleRate is the rate the filters are designed for, Hz.
	SampleRate = 48000
	// BlockFrames is the I2S block the audio core takes, frames; a block is 2*BlockFrames words, left and right interleaved.
	BlockFrames = 64
	// Steps is the number of cutoffs: step 0 is MinHz, the last step MaxHz, log-spaced between.
	Steps = 64
	// MinHz and MaxHz bound the cutoff.
	MinHz = 100
	MaxHz = 20000
)

// Cutoff returns the cutoff of step in Hz, in whole Hz: MinHz * (MaxHz/MinHz)^(step/(Steps-1)).
func Cutoff(step int) int {
	step = min(max(step, 0), Steps-1)
	return int(math.Round(MinHz * math.Pow(float64(MaxHz)/MinHz, float64(step)/(Steps-1))))
}

// Bank holds the coefficients of every step, built once.
type Bank struct {
	b, a [Steps][]float32
}

// NewBank designs every step with iir.NewButterworthLowPass. It allocates: call it before the audio core starts.
func NewBank() *Bank {
	k := new(Bank)
	for i := range k.b {
		k.b[i], k.a[i] = iir.NewButterworthLowPass(2, float32(Cutoff(i)), SampleRate).GetCoeffs()
	}
	return k
}

const (
	sampleMax = 1<<23 - 1
	sampleMin = -1 << 23
	fullScale = 1 << 23
)

// Filter is the stereo low-pass of the audio core: two iir.IIR, one per channel, that run on every block, filter in or out, so that
// switching it in has no start-up transient and the audio core's cost is the same either way.
type Filter struct {
	bank *Bank
	ch   [2]*iir.IIR
	step int
}

// NewFilter returns a filter at the highest cutoff. It allocates.
func NewFilter(bank *Bank) *Filter {
	f := &Filter{bank: bank, step: Steps - 1}
	for i := range f.ch {
		f.ch[i] = iir.NewButterworthLowPass(2, MaxHz, SampleRate)
	}
	return f
}

func (f *Filter) set(step int) {
	for _, c := range f.ch {
		c.SetCoeffs(f.bank.b[step], f.bank.a[step])
	}
	f.step = step
}

// sample filters one 24-bit sample with c and returns it rounded and saturated to 24 bits.
func sample(c *iir.IIR, x int32) int32 {
	y := c.Process(float32(x)) // the samples keep their 24-bit scale: the filter's gain is 1 at DC whatever the scale
	if y != y {                // NaN: the state is lost, start again
		c.Reset()
		return 0
	}
	if y >= 0 {
		y += 0.5
	} else {
		y -= 0.5
	}
	switch {
	case y >= sampleMax:
		return sampleMax
	case y <= sampleMin:
		return sampleMin
	}
	return int32(y)
}

// Block takes the words received (24-bit samples in the top 24 bits of each word, left and right interleaved) and fills tx with the
// words to send: filtered at step when on, the received words unchanged when off. A change of step applies to this block as a whole.
// It does not allocate.
func (f *Filter) Block(step int, on bool, rx, tx []uint32) {
	if step != f.step {
		f.set(min(max(step, 0), Steps-1))
	}
	for i := 0; i+1 < len(rx) && i+1 < len(tx); i += 2 {
		l := sample(f.ch[0], int32(rx[i])>>8)
		r := sample(f.ch[1], int32(rx[i+1])>>8)
		if on {
			tx[i], tx[i+1] = uint32(l)<<8, uint32(r)<<8
		} else {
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
	n    atomic.Uint32 // the samples written, ever
}

// Feed takes a block of sent words (interleaved) and keeps every Decimate-th left sample, 16 bits. BlockFrames is a multiple of
// Decimate, so the phase is the same every block.
func (s *Scope) Feed(tx []uint32) {
	n := s.n.Load()
	for i := 0; i < len(tx); i += 2 * Decimate {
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

// Command is a parsed serial line: Step is the new cutoff step or -1; Filter and Sweep are 1 (on), 0 (off) or -1 (unchanged).
type Command struct{ Step, Filter, Sweep int }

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

// ParseCommand reads one line without its newline: "sweep" or "sweep on", "sweep off", "filter on", "filter off", "step N" (N in
// 0..Steps-1). It does not allocate. ok is false for any other line.
func ParseCommand(b []byte) (c Command, ok bool) {
	c = Command{-1, -1, -1}
	switch {
	case is(b, "sweep"), is(b, "sweep on"):
		c.Sweep = 1
	case is(b, "sweep off"):
		c.Sweep = 0
	case is(b, "filter on"):
		c.Filter = 1
	case is(b, "filter off"):
		c.Filter = 0
	case len(b) > 5 && len(b) <= 7 && is(b[:5], "step "):
		v := 0
		for _, ch := range b[5:] {
			if ch < '0' || ch > '9' {
				return Command{-1, -1, -1}, false
			}
			v = v*10 + int(ch-'0')
		}
		if v >= Steps {
			return Command{-1, -1, -1}, false
		}
		c.Step = v
	default:
		return Command{-1, -1, -1}, false
	}
	return c, true
}
