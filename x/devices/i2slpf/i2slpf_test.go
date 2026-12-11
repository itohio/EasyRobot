package i2slpf

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/encoder"
)

func TestCutoffSteps(t *testing.T) {
	if Cutoff(0) != MinHz || Cutoff(Steps-1) != MaxHz {
		t.Fatalf("ends %d %d", Cutoff(0), Cutoff(Steps-1))
	}
	ratio := math.Pow(MaxHz/float64(MinHz), 1.0/(Steps-1))
	for i := 1; i < Steps; i++ {
		if Cutoff(i) <= Cutoff(i-1) {
			t.Fatalf("step %d not above step %d", i, i-1)
		}
		if r := float64(Cutoff(i)) / float64(Cutoff(i-1)); math.Abs(r/ratio-1) > 0.006 { // whole-Hz rounding at 100 Hz is 0.5 %
			t.Fatalf("step %d: ratio %.4f, want %.4f", i, r, ratio)
		}
	}
	if Cutoff(-5) != MinHz || Cutoff(500) != MaxHz {
		t.Fatal("out of range steps are not clamped")
	}
}

func sineBlock(frames int, hz, amp float64, start int) []uint32 {
	w := make([]uint32, 2*frames)
	for i := 0; i < frames; i++ {
		v := int32(math.Round(amp * math.Sin(2*math.Pi*hz*float64(start+i)/testFS)))
		w[2*i], w[2*i+1] = uint32(v)<<8, uint32(-v)<<8
	}
	return w
}

func rms(w []uint32, ch int) float64 {
	var s float64
	for i := ch; i < len(w); i += 2 {
		v := float64(int32(w[i]) >> 8)
		s += v * v
	}
	return math.Sqrt(s / float64(len(w)/2))
}

// run feeds 3 s of a sine and returns the last 0.5 s received and sent, so that an rms is over many cycles even at 100 Hz.
func run(f *Filter, step int, on bool, hz, amp float64) (rx, tx []uint32) {
	out := make([]uint32, 2*BlockFrames)
	const blocks, keep = 2250, 375
	for b := 0; b < blocks; b++ {
		in := sineBlock(BlockFrames, hz, amp, b*BlockFrames)
		f.Block(step, on, in, out)
		if b >= blocks-keep {
			rx, tx = append(rx, in...), append(tx, out...)
		}
	}
	return rx, tx
}

// Off passes the words unchanged, whatever the step; on, a tone far above the cutoff is cut and one far below it is not, on both channels.
func TestFilterBlock(t *testing.T) {
	f := NewFilter(NewBank(testFS))
	rx, tx := run(f, 20, false, 1000, 3e6)
	for i := range rx {
		if rx[i] != tx[i] {
			t.Fatalf("off: word %d changed", i)
		}
	}
	step := 31 // about 1.4 kHz
	hz := float64(Cutoff(step))
	for _, tc := range []struct {
		f        float64
		min, max float64 // gain bounds
	}{{hz / 10, 0.98, 1.02}, {hz * 8, 0, 0.03}} {
		rx, tx = run(f, step, true, tc.f, 3e6)
		for ch := range 2 {
			if g := rms(tx, ch) / rms(rx, ch); g < tc.min || g > tc.max {
				t.Errorf("%.0f Hz channel %d: gain %.4f, want %.3f..%.3f (cutoff %.0f)", tc.f, ch, g, tc.min, tc.max, hz)
			}
		}
	}
}

// Every step, on a tone at its own cutoff, is about 3 dB down.
func TestCutoffIsMinus3dB(t *testing.T) {
	bank := NewBank(testFS)
	f := NewFilter(bank)
	for step := 0; step < Steps; step += 7 {
		rx, tx := run(f, step, true, float64(Cutoff(step)), 3e6)
		if db := 20 * math.Log10(rms(tx, 0)/rms(rx, 0)); math.Abs(db+3) > 0.5 {
			t.Errorf("step %d (%d Hz): %.2f dB", step, Cutoff(step), db)
		}
	}
}

// A full-scale square does not wrap: the output saturates.
func TestSaturates(t *testing.T) {
	f := NewFilter(NewBank(testFS))
	rx := make([]uint32, 2*BlockFrames)
	tx := make([]uint32, 2*BlockFrames)
	for b := 0; b < 200; b++ {
		for i := 0; i < BlockFrames; i++ {
			v := int32(sampleMax)
			if (b*BlockFrames+i)/16%2 == 1 {
				v = sampleMin
			}
			rx[2*i], rx[2*i+1] = uint32(v)<<8, uint32(v)<<8
		}
		f.Block(Steps-1, true, rx, tx)
		for i, w := range tx {
			if w&0xFF != 0 {
				t.Fatalf("block %d word %d: low byte %#x", b, i, w&0xFF)
			}
		}
	}
}

func TestParseCommand(t *testing.T) {
	for _, tc := range []struct {
		line string
		want Command
		ok   bool
	}{
		{"sweep", Command{-1, -1, 1, -1}, true},
		{"sweep on", Command{-1, -1, 1, -1}, true},
		{"sweep off", Command{-1, -1, 0, -1}, true},
		{"filter on", Command{-1, 1, -1, -1}, true},
		{"filter off", Command{-1, 0, -1, -1}, true},
		{"display off", Command{-1, -1, -1, 0}, true},
		{"display on", Command{-1, -1, -1, 1}, true},
		{"display", Command{-1, -1, -1, -1}, false},
		{"step 0", Command{0, -1, -1, -1}, true},
		{"step 63", Command{63, -1, -1, -1}, true},
		{"step 64", Command{-1, -1, -1, -1}, false},
		{"step 6x", Command{-1, -1, -1, -1}, false},
		{"step ", Command{-1, -1, -1, -1}, false},
		{"step 100", Command{-1, -1, -1, -1}, false},
		{"", Command{-1, -1, -1, -1}, false},
		{"sweeps", Command{-1, -1, -1, -1}, false},
		{"filter", Command{-1, -1, -1, -1}, false},
	} {
		if got, ok := ParseCommand([]byte(tc.line)); got != tc.want || ok != tc.ok {
			t.Errorf("%q: %+v %v, want %+v %v", tc.line, got, ok, tc.want, tc.ok)
		}
	}
}

// The sweep visits every step, turns at both ends without repeating the end step, and is periodic.
func TestSweepNext(t *testing.T) {
	step, up := 0, true
	seen := map[int]bool{}
	var seq []int
	for i := 0; i < 2*(Steps-1)+1; i++ {
		seen[step] = true
		seq = append(seq, step)
		step, up = SweepNext(step, up)
	}
	if len(seen) != Steps {
		t.Fatalf("visited %d steps", len(seen))
	}
	if seq[Steps-1] != Steps-1 || seq[Steps] != Steps-2 || seq[2*(Steps-1)] != 0 {
		t.Fatalf("turns: %v", seq)
	}
	if step != 1 || !up {
		t.Fatalf("after one period at %d up=%v, want 1 up", step, up)
	}
}

// The knob, through the configuration the firmware uses: the board's clockwise sequence, (A, B) = 01, 11, 10, 00 (lofi-pedal
// internal/input/encoder_test.go:14), counts up by one detent per cycle, and the other way counts down.
type knobPin struct {
	level bool
	cb    func(devices.Pin)
}

func (p *knobPin) Get() bool  { return p.level }
func (p *knobPin) Set(v bool) { p.level = v }
func (p *knobPin) High()      { p.level = true }
func (p *knobPin) Low()       { p.level = false }
func (p *knobPin) SetInterrupt(_ devices.PinChange, cb func(devices.Pin)) error {
	p.cb = cb
	return nil
}

func TestKnobClockwiseCountsUp(t *testing.T) {
	a, b := &knobPin{}, &knobPin{}
	d := encoder.New(a, b, EncoderConfig())
	if err := d.Configure(); err != nil {
		t.Fatal(err)
	}
	turn := func(seq [][2]bool, cycles int) {
		for range cycles {
			for _, ab := range seq {
				if a.level != ab[0] {
					a.level = ab[0]
					a.cb(a)
				}
				if b.level != ab[1] {
					b.level = ab[1]
					b.cb(b)
				}
			}
		}
	}
	clockwise := [][2]bool{{false, true}, {true, true}, {true, false}, {false, false}}
	counter := [][2]bool{{true, false}, {true, true}, {false, true}, {false, false}}
	turn(clockwise, 3)
	if p := d.Position(); p != 3*EncoderCountsPerDetent {
		t.Fatalf("three clockwise detents: position %d, want %d", p, 3*EncoderCountsPerDetent)
	}
	turn(counter, 5)
	if p := d.Position(); p != -2*EncoderCountsPerDetent {
		t.Fatalf("then five counter-clockwise: position %d, want %d", p, -2*EncoderCountsPerDetent)
	}
}

// set is the audio core's step change and has no panic path: a nil filter or a filter without a bank returns, and any step lands in range.
func TestSetHasNoPanicPath(t *testing.T) {
	var nilFilter *Filter
	nilFilter.set(3)
	(&Filter{}).set(3)
	f := NewFilter(NewBank(testFS))
	for _, step := range []int{0, 1, 63, 64, 65, 1000, -1, -64} {
		f.set(step)
		if f.step < 0 || f.step >= Steps || f.step != step&(Steps-1) {
			t.Fatalf("set(%d): step %d", step, f.step)
		}
		g := NewFilter(f.bank) // the same step set the plain way: the same output
		g.set(f.step)
		resetAll(f)
		resetAll(g)
		for i := int32(0); i < 200; i++ {
			x := (i*7919)%2000000 - 1000000
			if a, b := f.ch[1].Process(x), g.ch[1].Process(x); a != b {
				t.Fatalf("set(%d): sample %d is %d, step %d gives %d", step, i, a, f.step, b)
			}
		}
	}
}

// A filter is never made without coefficients: NewFilter refuses a nil bank at start-up.
func TestNewFilterRefusesNilBank(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("NewFilter(nil) did not panic")
		}
	}()
	NewFilter(nil)
}
