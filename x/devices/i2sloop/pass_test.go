package i2sloop

import (
	"math"
	"math/rand/v2"
	"testing"
)

func block(l, r int32) []uint32 {
	b := make([]uint32, 2*BlockFrames)
	for i := 0; i < len(b); i += 2 {
		b[i], b[i+1] = uint32(l)<<8, uint32(r)<<8
	}
	return b
}

func TestPassCopiesAndMeters(t *testing.T) {
	var p Pass
	rx := block(1<<22, -(1 << 21)) // -6 dBFS and -12 dBFS, constant
	tx := make([]uint32, len(rx))
	if _, ok := p.Block(0, rx, tx); ok {
		t.Fatal("no request, no window")
	}
	for i := range rx {
		if tx[i] != rx[i] {
			t.Fatalf("word %d: out %08x in %08x", i, tx[i], rx[i])
		}
	}
	p.Block(0, rx, tx)
	done, ok := p.Block(1, rx, tx) // a request: this block ends the window
	if !ok || done != 1 {
		t.Fatalf("done %d ok %v", done, ok)
	}
	w := &p.Window
	if w.Frames != 3*BlockFrames || w.Mismatch != 0 {
		t.Fatalf("frames %d mismatch %d", w.Frames, w.Mismatch)
	}
	for io := 0; io < 2; io++ {
		rms, peak := w.Level(io, 0)
		if math.Abs(rms+6.02) > 0.01 || math.Abs(peak+6.02) > 0.01 {
			t.Errorf("L io=%d rms %.2f peak %.2f", io, rms, peak)
		}
		rms, peak = w.Level(io, 1)
		if math.Abs(rms+12.04) > 0.01 || math.Abs(peak+12.04) > 0.01 {
			t.Errorf("R io=%d rms %.2f peak %.2f", io, rms, peak)
		}
	}
	// the next window starts empty
	p.Block(1, rx, tx)
	if _, ok := p.Block(2, rx, tx); !ok || p.Window.Frames != 2*BlockFrames {
		t.Fatalf("second window frames %d", p.Window.Frames)
	}
}

func TestPassSilenceAndFullScale(t *testing.T) {
	var p Pass
	rx, tx := block(0, math.MinInt32>>8), make([]uint32, 2*BlockFrames)
	p.Block(5, rx, tx)
	p.Block(6, rx, tx)
	rms, peak := p.Window.Level(0, 0)
	if !math.IsInf(rms, -1) || !math.IsInf(peak, -1) {
		t.Errorf("silence: %v %v", rms, peak)
	}
	if _, peak = p.Window.Level(1, 1); math.Abs(peak) > 1e-9 {
		t.Errorf("full scale peak %v", peak)
	}
}

func TestWindowCountsMismatch(t *testing.T) {
	var m Meter
	rx, tx := block(100, 100), block(100, 100)
	tx[3] ^= 1
	tx[10] ^= 0x100
	m.Block(rx, tx)
	if m.Mismatch != 2 {
		t.Fatalf("mismatch %d", m.Mismatch)
	}
}

// A received word with bits in the 8 bits under its 24-bit sample is a misread, and Pass forwards it as it is, on both channels, in the first
// block and the ones after (no hold-last-sample, no replacement): what the DAC gets is what the port received, so the evidence stays in the
// words, and the meter, which compares what was sent with what was received, counts nothing.
func TestPassForwardsAWordWithLowByteBitsUnchanged(t *testing.T) {
	var p Pass
	rng := rand.New(rand.NewPCG(1, 2))
	for blk := range 3 {
		rx, tx := make([]uint32, 2*BlockFrames), make([]uint32, 2*BlockFrames)
		for i := range rx {
			rx[i] = rng.Uint32() | 1 // every word has a low-byte bit
		}
		p.Block(uint32(blk), rx, tx)
		for i := range rx {
			if tx[i] != rx[i] {
				t.Fatalf("block %d word %d: sent %08x, received %08x", blk, i, tx[i], rx[i])
			}
		}
		if p.Window.Mismatch != 0 || p.cur.Mismatch != 0 {
			t.Fatalf("block %d: mismatch %d/%d", blk, p.Window.Mismatch, p.cur.Mismatch)
		}
	}
}

func TestSquare(t *testing.T) {
	for _, v := range []int32{0, 1, -1, 4095, 4096, -4096, -4097, 1<<23 - 1, -1 << 23, 123456, -654321} {
		if got, want := square(v), uint64(int64(v)*int64(v)); got != want {
			t.Errorf("square(%d) = %d, want %d", v, got, want)
		}
	}
	for v := int32(-1 << 23); v < 1<<23; v += 997 {
		if got, want := square(v), uint64(int64(v)*int64(v)); got != want {
			t.Fatalf("square(%d) = %d, want %d", v, got, want)
		}
	}
}
