package i2sloop

import (
	"math"
	_ "unsafe" // TinyGo honours //go:section only in a package that imports unsafe
)

// Meter measures a block pair: the words received and the words sent, per channel, as the sum of squares and the peak of the 24-bit
// samples, and the number of word pairs that differ. It allocates nothing and uses only integers, for the audio core. A window is
// 5 s or less of frames before the sums overflow.
type Meter struct {
	// Frames is the frames measured since the window began.
	Frames uint32
	// Mismatch is the word pairs (all 32 bits) where the sent word differs from the received one.
	Mismatch uint32
	sumSq    [2][2]uint64 // [0 in, 1 out][channel]
	peak     [2][2]int32
}

// Block measures rx (received) and tx (sent), one block each, interleaved L R. It and add are RAM-resident on the RP2040: an audio core that
// runs them next to a RAM-resident filter fetches nothing from flash, whatever the other core does to the flash cache.
//
//go:section .ramfuncs
//go:noinline
func (m *Meter) Block(rx, tx []uint32) {
	if m == nil { // explicit, so the compiler adds no nil-check panic call (a call into flash)
		return
	}
	for i := uint(0); i+1 < uint(len(rx)) && i+1 < uint(len(tx)); i += 2 { // unsigned, the tests are the bounds tests: no panic call (a call into flash)
		a0, a1, b0, b1 := rx[i], rx[i+1], tx[i], tx[i+1]
		if a0 != b0 {
			m.Mismatch++
		}
		if a1 != b1 {
			m.Mismatch++
		}
		m.add(0, 0, int32(a0)>>8)
		m.add(1, 0, int32(b0)>>8)
		m.add(0, 1, int32(a1)>>8)
		m.add(1, 1, int32(b1)>>8)
		m.Frames++
	}
}

// square returns v*v for a 24-bit sample from 32-bit multiplies (v = a*2^12 + b, b in 0..4095): the compiler's 64-bit multiply is a call
// into flash, and this runs for every sample.
//
//go:section .ramfuncs
//go:noinline
func square(v int32) uint64 {
	a, b := v>>12, v&0xFFF
	return uint64(int64(a*a)<<24 + int64(2*a*b)<<12 + int64(b*b))
}

//go:section .ramfuncs
//go:noinline
func (m *Meter) add(io, ch int, v int32) {
	m.sumSq[io][ch] += square(v)
	if v < 0 {
		v = -v
	}
	if v > m.peak[io][ch] {
		m.peak[io][ch] = v
	}
}

// Level returns the window's rms and peak of channel ch (0 left, 1 right) of the input (io 0) or the output (io 1), in dBFS: -Inf for
// silence, and an empty window.
func (m *Meter) Level(io, ch int) (rms, peak float64) {
	if m.Frames == 0 {
		return math.Inf(-1), math.Inf(-1)
	}
	const full = 1 << 23
	rms = 10 * math.Log10(float64(m.sumSq[io][ch])/float64(m.Frames)/(full*full))
	peak = 20 * math.Log10(float64(m.peak[io][ch])/full)
	return rms, peak
}

// Pass is the passthrough's audio core: Block copies each received block to the transmit block unchanged and measures both. It
// allocates nothing and is for one core to call; the other core asks for a window by counting up a request number and reads Window
// when Block reports that number done.
type Pass struct {
	// Window is the measurements of the blocks since the last request, valid once Block has reported the request done.
	Window Meter

	cur    Meter
	served uint32
}

// Block copies rx to tx and measures them. A req that differs from the last one served asks for a window: this block is the last of
// it, Window then holds it and the next window starts empty; Block returns req.
func (p *Pass) Block(req uint32, rx, tx []uint32) (done uint32, ok bool) {
	copy(tx, rx)
	p.cur.Block(rx, tx)
	if req == p.served {
		return 0, false
	}
	p.Window, p.cur, p.served = p.cur, Meter{}, req
	return req, true
}
