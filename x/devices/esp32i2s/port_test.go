package esp32i2s

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/i2s"
)

// fakeStream is machine.I2S0 as the port sees it: it records every call, Reads counting words, and keeps what was Written.
type fakeStream struct {
	calls    []string
	setup    Setup
	read     uint32 // the next word ReadStereo produces
	written  [][]uint32
	readErr  error
	wrErr    error
	cpuHz    uint32 // the CPU clock the fake reports; 0 means 240 MHz
	routeErr error
	quiet    bool  // records nothing: to measure the port's own allocations, not the fake's
	now      int64 // the clock Now reports, in ns: a test sets it before each Take

	// SetMSBShift as the stream saw it: how many times, with what, and how many other calls came before it
	msbCalls     int
	msbRX, msbTX bool
	msbAt        int

	// SetRXWordSelect as the stream saw it
	wsCalls    int
	wsLeftHigh bool
	wsAt       int
}

func (f *fakeStream) SetRXWordSelect(leftHigh bool) {
	f.wsCalls, f.wsLeftHigh, f.wsAt = f.wsCalls+1, leftHigh, len(f.calls)
}

func (f *fakeStream) SetMSBShift(rx, tx bool) {
	f.msbCalls, f.msbRX, f.msbTX, f.msbAt = f.msbCalls+1, rx, tx, len(f.calls)
}

func (f *fakeStream) Configure(s Setup) error {
	f.calls = append(f.calls, "Configure")
	f.setup = s
	return nil
}
func (f *fakeStream) Enable(on bool) {
	if on {
		f.calls = append(f.calls, "Enable(true)")
	} else {
		f.calls = append(f.calls, "Enable(false)")
	}
}
func (f *fakeStream) ReadStereo(b []uint32) (int, error) {
	if !f.quiet {
		f.calls = append(f.calls, "Read")
	}
	if f.readErr != nil {
		return 0, f.readErr
	}
	for i := range b {
		f.read++
		b[i] = f.read
	}
	return len(b), nil
}
func (f *fakeStream) WriteStereo(b []uint32) (int, error) {
	if !f.quiet {
		f.calls = append(f.calls, "Write")
		f.written = append(f.written, append([]uint32(nil), b...))
	}
	return len(b), f.wrErr
}

func (f *fakeStream) Now() int64 { return f.now }

func (f *fakeStream) RouteMCLK(pin uint8) error {
	if !f.quiet {
		f.calls = append(f.calls, fmt.Sprintf("RouteMCLK %d", pin))
	}
	return f.routeErr
}
func (f *fakeStream) CPUHz() (uint32, error) {
	if f.cpuHz == 0 {
		return 240_000_000, nil
	}
	return f.cpuHz, nil
}

var _ stream = (*fakeStream)(nil)

func newPort(t *testing.T) (*Port, *fakeStream) {
	t.Helper()
	f := &fakeStream{}
	p, err := New(f, Pins{SCK: 4, WS: 5})
	if err != nil {
		t.Fatal(err)
	}
	if err := p.SetRX(i2s.RXLine{Pin: 7, Format: i2s.Philips}); err != nil {
		t.Fatal(err)
	}
	if err := p.SetTX(i2s.TXLine{Pin: 6, Format: i2s.Philips}); err != nil {
		t.Fatal(err)
	}
	return p, f
}

func ready(t *testing.T) (*Port, *fakeStream) {
	t.Helper()
	p, f := newPort(t)
	if err := p.Configure(i2s.DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	f.calls = nil
	if err := p.Start(); err != nil {
		t.Fatal(err)
	}
	return p, f
}

func TestConfigureMapsTheConfigAndLeavesTheStreamStopped(t *testing.T) {
	p, f := newPort(t)
	if err := p.Configure(i2s.DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	want := Setup{SCK: 4, WS: 5, SDO: 6, SDI: 7, Rate: 48000}
	if f.setup != want {
		t.Fatalf("setup %+v, want %+v", f.setup, want)
	}
	// TinyGo starts the stream inside its Configure (machine_esp32xx_i2s.go:201-202): the port stops it again, so Start is the one that starts it
	if want := []string{"Configure", "Enable(false)"}; !reflect.DeepEqual(f.calls, want) {
		t.Fatalf("calls %v, want %v", f.calls, want)
	}
	if got := p.SampleRate(); got != 48000 {
		t.Fatalf("SampleRate %v, want 48000", got)
	}
}

// The ESP32-S3 has one MSB shift bit for each direction: I2S_RX_CONF1_REG (0x0028) RX_MSB_SHIFT and I2S_TX_CONF1_REG (0x002C) TX_MSB_SHIFT, bit 29 in
// both (TRM v1.8 pp. 1063 and 1069; 1: the MSB comes one BCK after the WS edge, I2S/Philips; 0: aligned with the edge, left-justified). The
// ESP32-C6 has the same two bits (esp32c6.i2s_struct.h, bitpos 29). The stream is handed what each bit must be.
func TestEachDirectionKeepsItsOwnFormat(t *testing.T) {
	cases := []struct {
		name         string
		rx, tx       i2s.Format
		wantRX, want bool
	}{
		{"both Philips", i2s.Philips, i2s.Philips, true, true},
		{"both left-justified", i2s.LeftJustified, i2s.LeftJustified, false, false},
		// drivers/esp-i2spass: the PCM1802 with its FMT0 pad open is left-justified, the PCM5102A is Philips
		{"receive left-justified, transmit Philips", i2s.LeftJustified, i2s.Philips, false, true},
		{"receive Philips, transmit left-justified", i2s.Philips, i2s.LeftJustified, true, false},
	}
	for _, c := range cases {
		c := c
		t.Run(c.name, func(t *testing.T) {
			f := &fakeStream{}
			p, _ := New(f, Pins{SCK: 4, WS: 5})
			_ = p.SetRX(i2s.RXLine{Pin: 7, Format: c.rx})
			_ = p.SetTX(i2s.TXLine{Pin: 6, Format: c.tx})
			if err := p.Configure(i2s.DefaultConfig()); err != nil {
				t.Fatalf("%s: Configure = %v, want the two formats accepted", c.name, err)
			}
			if f.msbCalls != 1 || f.msbRX != c.wantRX || f.msbTX != c.want {
				t.Fatalf("%s: SetMSBShift called %d times, with rx %v tx %v; want once, rx %v tx %v", c.name, f.msbCalls, f.msbRX, f.msbTX, c.wantRX, c.want)
			}
			// after TinyGo's Configure and the stop that follows it (TinyGo starts the stream there), so that Start's register update carries it
			if f.msbAt != 2 {
				t.Fatalf("%s: SetMSBShift came after %d calls %v, want after Configure and Enable(false)", c.name, f.msbAt, f.calls)
			}
		})
	}
}

// Which word is left follows the receive format: I2S has the left word while the word clock is low, left-justified while it is high (the
// i2s package's contract, i2s.go:55). The chip's default is low, I2S_RX_CONF_REG (0x0020) I2S_RX_WS_IDLE_POL bit 17, reset 0: "0: WS remains low
// when receiving left channel data ... 1: WS remains high when receiving left channel data" (TRM v1.8 p.1062). So a left-justified receive
// line needs the bit set, or the left and right samples of a PCM1802 arrive swapped. The transmit direction is not touched.
func TestLeftJustifiedReceiveTakesTheLeftWordWhileTheWordClockIsHigh(t *testing.T) {
	for _, c := range []struct {
		name     string
		rx, tx   i2s.Format
		leftHigh bool
	}{
		{"receive Philips", i2s.Philips, i2s.Philips, false},
		{"receive left-justified, transmit Philips", i2s.LeftJustified, i2s.Philips, true},
		{"both left-justified", i2s.LeftJustified, i2s.LeftJustified, true},
		{"receive Philips, transmit left-justified", i2s.Philips, i2s.LeftJustified, false},
	} {
		c := c
		t.Run(c.name, func(t *testing.T) {
			f := &fakeStream{}
			p, _ := New(f, Pins{SCK: 4, WS: 5})
			_ = p.SetRX(i2s.RXLine{Pin: 7, Format: c.rx})
			_ = p.SetTX(i2s.TXLine{Pin: 6, Format: c.tx})
			if err := p.Configure(i2s.DefaultConfig()); err != nil {
				t.Fatal(err)
			}
			if f.wsCalls != 1 || f.wsLeftHigh != c.leftHigh {
				t.Fatalf("SetRXWordSelect called %d times with leftHigh %v, want once with %v", f.wsCalls, f.wsLeftHigh, c.leftHigh)
			}
			if f.wsAt != 2 {
				t.Fatalf("SetRXWordSelect came after %d calls %v, want after Configure and Enable(false), like SetMSBShift", f.wsAt, f.calls)
			}
		})
	}
}

func TestOrderRulesMatchTheRP2040Port(t *testing.T) {
	p, _ := newPort(t)
	if _, err := p.Take(); !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("Take before Start = %v, want ErrInvalidState", err)
	}
	if err := p.Start(); !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("Start before Configure = %v, want ErrInvalidState", err)
	}
	p, _ = ready(t)
	b, err := p.Take()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.Take(); !errors.Is(err, i2s.ErrBlockHeld) {
		t.Fatalf("second Take = %v, want ErrBlockHeld", err)
	}
	if err := p.Release(i2s.Block{Seq: b.Seq + 1}); !errors.Is(err, i2s.ErrNotHeld) {
		t.Fatalf("Release of another block = %v, want ErrNotHeld", err)
	}
	if err := p.Release(b); err != nil {
		t.Fatal(err)
	}
	if err := p.Release(b); !errors.Is(err, i2s.ErrNotHeld) {
		t.Fatalf("second Release = %v, want ErrNotHeld", err)
	}
	if err := p.SetRX(i2s.RXLine{Pin: 7}); !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("SetRX while running = %v, want ErrInvalidState", err)
	}
	if err := p.Configure(i2s.DefaultConfig()); !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("Configure while running = %v, want ErrInvalidState", err)
	}
	if err := p.Stop(); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Take(); !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("Take after Stop = %v, want ErrInvalidState", err)
	}
}

func TestTakeHandsOutExactlyWhatReadProducedAndReleaseWritesExactlyTX(t *testing.T) {
	p, f := ready(t)
	for n := range 3 {
		b, err := p.Take()
		if err != nil {
			t.Fatal(err)
		}
		if len(b.RX) != Words || len(b.TX) != Words || b.Seq != uint32(n) {
			t.Fatalf("block %d: %d RX words, %d TX words, Seq %d, want %d words and Seq %d", n, len(b.RX), len(b.TX), b.Seq, Words, n)
		}
		for i, w := range b.RX {
			if want := uint32(n*Words + i + 1); w != want {
				t.Fatalf("block %d RX[%d] = %d, want %d: Take must hand out what ReadStereo produced", n, i, w, want)
			}
		}
		for i := range b.TX {
			b.TX[i] = ^b.RX[i]
		}
		if err := p.Release(b); err != nil {
			t.Fatal(err)
		}
		got := f.written[n]
		if len(got) != Words {
			t.Fatalf("block %d: %d words written, want %d", n, len(got), Words)
		}
		for i := range got {
			if got[i] != ^b.RX[i] {
				t.Fatalf("block %d: Write got %d at %d, want TX word %d", n, got[i], i, ^b.RX[i])
			}
		}
	}
	if want := []string{"Enable(true)", "Read", "Write", "Read", "Write", "Read", "Write"}; !reflect.DeepEqual(f.calls, want) {
		t.Fatalf("calls %v, want %v", f.calls, want)
	}
}

func TestReadAndWriteErrorsReachTheCaller(t *testing.T) {
	p, f := ready(t)
	f.readErr = errors.New("read")
	if _, err := p.Take(); err != f.readErr {
		t.Fatalf("Take = %v, want the read error", err)
	}
	f.readErr = nil
	b, err := p.Take() // the failed Take did not leave a block held
	if err != nil {
		t.Fatalf("Take after a failed Take: %v", err)
	}
	f.wrErr = errors.New("write")
	if err := p.Release(b); err != f.wrErr {
		t.Fatalf("Release = %v, want the write error", err)
	}
	if _, err := p.Take(); err != nil {
		t.Fatalf("Take after a failed Release: %v: the block is not held any more", err)
	}
}

func TestRefusals(t *testing.T) {
	// a block of another size: TinyGo's ring is 128 words of 32 bits, 64 frames, fixed (machine_esp32xx_i2s.go:57-58)
	p, f := newPort(t)
	cfg := i2s.DefaultConfig()
	cfg.BlockFrames = 128
	if err := p.Configure(cfg); !errors.Is(err, devices.ErrInvalidValue) {
		t.Fatalf("128-frame block = %v, want ErrInvalidValue", err)
	}
	// a master clock of another ratio, or with no pin
	q, _ := New(&fakeStream{}, Pins{SCK: 4, WS: 5})
	for _, l := range []i2s.RXLine{{Pin: 7, MCLK: 512, MCLKPin: 8}, {Pin: 7, MCLK: i2s.MCLKRatio, MCLKPin: i2s.NoPin}} {
		if err := q.SetRX(l); !errors.Is(err, devices.ErrInvalidValue) {
			t.Fatalf("SetRX(%+v) = %v, want ErrInvalidValue", l, err)
		}
	}
	// beyond the user's precision, and a rate TinyGo's own arithmetic crashes on
	for _, tc := range []struct {
		rate uint32
		ppm  uint32
	}{{47999, i2s.MaxErrorExact}, {48082, i2s.MaxErrorLoose}, {400000, i2s.MaxErrorLoose}} {
		cfg = i2s.DefaultConfig()
		cfg.SampleRate, cfg.MaxErrorPPM = tc.rate, tc.ppm
		if err := p.Configure(cfg); !errors.Is(err, ErrRate) {
			t.Fatalf("%d Hz within %d ppm = %v, want ErrRate", tc.rate, tc.ppm, err)
		}
	}
	if len(f.calls) != 0 {
		t.Fatalf("refused configurations reached the stream: %v", f.calls)
	}
	// both lines are needed
	r, _ := New(&fakeStream{}, Pins{SCK: 4, WS: 5})
	if err := r.Configure(i2s.DefaultConfig()); !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("Configure with no lines = %v, want ErrInvalidState", err)
	}
	if _, err := New(&fakeStream{}, Pins{SCK: i2s.NoPin, WS: 5}); !errors.Is(err, devices.ErrInvalidValue) {
		t.Fatalf("New with no clock pin = %v, want ErrInvalidValue", err)
	}
}

func TestSampleRateIsTheRateTheDividerMakes(t *testing.T) {
	p, _ := newPort(t)
	cfg := i2s.DefaultConfig()
	cfg.SampleRate, cfg.MaxErrorPPM = 47999, 1 // 47,999 Hz comes out -0.27 ppm off, as 47,998.98683 Hz
	if err := p.Configure(cfg); err != nil {
		t.Fatal(err)
	}
	if got := p.SampleRate(); math.Abs(got-47998.98682877406) > 1e-4 {
		t.Fatalf("SampleRate %.6f, want the achieved 47998.986829, not the 47999 asked for", got)
	}
}

func TestTakeAndReleaseDoNotAllocate(t *testing.T) {
	p, f := ready(t)
	f.quiet = true
	if n := testing.AllocsPerRun(100, func() {
		b, err := p.Take()
		if err != nil {
			t.Fatal(err)
		}
		if err := p.Release(b); err != nil {
			t.Fatal(err)
		}
	}); n != 0 {
		t.Fatalf("%v allocations for Take+Release, want 0", n)
	}
}

// the port drives i2s.PassThrough, the caller every example is
func TestPassThroughRunsOnThePort(t *testing.T) {
	p, f := newPort(t)
	if err := i2s.PassThrough(p, i2s.DefaultConfig(), 2); err != nil {
		t.Fatal(err)
	}
	for n := range 2 {
		for i, w := range f.written[n] {
			if want := uint32(n*Words + i + 1); w != want {
				t.Fatalf("block %d word %d: %d, want %d", n, i, w, want)
			}
		}
	}
}

// the rate table was checked at the CPU clocks of the plans only
func TestConfigureRefusesACPUClockTheRateTableWasNotCheckedAt(t *testing.T) {
	for _, tc := range []struct {
		hz uint32
		ok bool
	}{{80_000_000, true}, {160_000_000, true}, {240_000_000, true}, {40_000_000, false}, {17_500_000, false}} {
		p, f := newPort(t)
		f.cpuHz = tc.hz
		err := p.Configure(i2s.DefaultConfig())
		if (err == nil) != tc.ok {
			t.Errorf("CPU at %d Hz: error %v, want ok=%v", tc.hz, err, tc.ok)
		}
		if !tc.ok && (!errors.Is(err, ErrRate) || len(f.calls) != 0) {
			t.Errorf("CPU at %d Hz: error %v, stream calls %v: must refuse before touching the stream", tc.hz, err, f.calls)
		}
	}
}

// The PCM1802's SCKI: a line that wants a master clock gets its pin routed once, after the stream is configured, and before Start.
func TestConfigureRoutesTheMasterClockOnceAfterTheStreamIsSetUp(t *testing.T) {
	f := &fakeStream{}
	p, _ := New(f, Pins{SCK: 4, WS: 5})
	if err := p.SetRX(i2s.RXLine{Pin: 7, Format: i2s.Philips, MCLK: i2s.MCLKRatio, MCLKPin: 8}); err != nil {
		t.Fatal(err)
	}
	if err := p.SetTX(i2s.TXLine{Pin: 6, Format: i2s.Philips, MCLK: i2s.MCLKRatio, MCLKPin: 8}); err != nil { // the same pin from both lines
		t.Fatal(err)
	}
	if err := p.Configure(i2s.DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	want := []string{"Configure", "Enable(false)", "RouteMCLK 8"}
	if !reflect.DeepEqual(f.calls, want) {
		t.Fatalf("calls = %v, want %v", f.calls, want)
	}
}

func TestTwoMasterClockPinsAreBothRoutedAndNoneWhenNotAsked(t *testing.T) {
	f := &fakeStream{}
	p, _ := New(f, Pins{SCK: 4, WS: 5})
	_ = p.SetRX(i2s.RXLine{Pin: 7, MCLK: i2s.MCLKRatio, MCLKPin: 8})
	_ = p.SetTX(i2s.TXLine{Pin: 6, MCLK: i2s.MCLKRatio, MCLKPin: 9})
	if err := p.Configure(i2s.DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	want := []string{"Configure", "Enable(false)", "RouteMCLK 8", "RouteMCLK 9"}
	if !reflect.DeepEqual(f.calls, want) {
		t.Fatalf("calls = %v, want %v", f.calls, want)
	}
	g := &fakeStream{}
	q, _ := New(g, Pins{SCK: 4, WS: 5})
	_ = q.SetRX(i2s.RXLine{Pin: 7})
	_ = q.SetTX(i2s.TXLine{Pin: 6})
	if err := q.Configure(i2s.DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	for _, c := range g.calls {
		if strings.HasPrefix(c, "RouteMCLK") {
			t.Fatalf("a port with no master clock routed one: %v", g.calls)
		}
	}
}

func TestAFailedRouteIsReturned(t *testing.T) {
	f := &fakeStream{routeErr: devices.ErrInvalidValue}
	p, _ := New(f, Pins{SCK: 4, WS: 5})
	_ = p.SetRX(i2s.RXLine{Pin: 7, MCLK: i2s.MCLKRatio, MCLKPin: 8})
	_ = p.SetTX(i2s.TXLine{Pin: 6})
	if err := p.Configure(i2s.DefaultConfig()); !errors.Is(err, devices.ErrInvalidValue) {
		t.Fatalf("Configure = %v, want the route's error", err)
	}
}
