package i2s

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/sysclock"
)

// The clock plans the port makes for the system clocks sysclock offers, each checked for what it must be: an integer divider, MCLK = 256 fs
// and BCK = 64 fs exactly, and the fs the divider makes.
func TestResolveMakesAnIntegerDividerOf256fsMCLKAnd64fsBCK(t *testing.T) {
	for _, w := range []struct {
		name    string
		plan    sysclock.Plan
		ask     uint32 // the sample rate asked for, Hz
		ppm     uint32
		div     uint32
		fsMilli uint64 // fs in millihertz
		mclk    uint32 // Hz
		cycles  uint64 // system clock cycles in a 64-frame block
	}{
		{"200 MHz", sysclock.MHz200, 48828, 10, 8, 48_828_125, 12_500_000, 262_144},
		{"196.5 MHz", sysclock.MHz196_5, 47974, 20, 8, 47_973_632, 12_281_250, 262_144},
		{"196.8 MHz", sysclock.MHz196_8, 48000, 2000, 8, 48_046_875, 12_300_000, 262_144},
		{"172 MHz", sysclock.MHz172, 47991, 10, 7, 47_991_071, 12_285_714, 229_376},
	} {
		c, err := Config{SampleRate: w.ask, MaxErrorPPM: w.ppm, BlockFrames: 64}.Resolve(w.plan.Hz)
		if err != nil {
			t.Errorf("%s: %v", w.name, err)
			continue
		}
		if err := c.Validate(); err != nil {
			t.Errorf("%s: %v", w.name, err)
			continue
		}
		if c.SysHz != w.plan.Hz || c.Div != w.div || c.MCLKCycles != 2 || c.BCKCycles != 8 {
			t.Errorf("%s: %+v, want system clock %d, divider %d, 2 and 8 cycles", w.name, c, w.plan.Hz, w.div)
		}
		if got := c.FSMilliHz(); got != w.fsMilli {
			t.Errorf("%s: fs %d mHz, want %d", w.name, got, w.fsMilli)
		}
		// MCLK = 256 fs and BCK = 64 fs exactly: in cycles, 256 MCLK periods and 64 BCK periods make one frame.
		if 256*uint64(c.MCLKCycles) != c.cyclesPerFrame() || 64*uint64(c.BCKCycles) != c.cyclesPerFrame() {
			t.Errorf("%s: %d MCLK cycles and %d BCK cycles do not make 256 and 64 periods of one frame", w.name, c.MCLKCycles, c.BCKCycles)
		}
		if got := uint32(c.MCLKMilliHz() / 1000); got != w.mclk {
			t.Errorf("%s: MCLK %d Hz, want %d", w.name, got, w.mclk)
		}
		if ratio := float64(c.MCLKMilliHz()) / float64(c.FSMilliHz()); ratio < 255.99 || ratio > 256.01 { // millihertz truncation only
			t.Errorf("%s: MCLK/fs = %v", w.name, ratio)
		}
		if ratio := float64(c.BCKMilliHz()) / float64(c.FSMilliHz()); ratio < 63.99 || ratio > 64.01 {
			t.Errorf("%s: BCK/fs = %v", w.name, ratio)
		}
		if blk := uint64(c.CyclesPerBlock(64)); blk != w.cycles {
			t.Errorf("%s: %d cycles in a 64-frame block, want %d", w.name, blk, w.cycles)
		}
	}
}

// The default asks for 48 kHz: at the owner's 196.8 MHz it makes divider 8, 48,046.875 Hz, MCLK 12.3 MHz, as the row it replaced did.
func TestDefaultResolvesToDivider8At196_8MHz(t *testing.T) {
	c, err := DefaultConfig().Resolve(sysclock.MHz196_8.Hz)
	if err != nil {
		t.Fatal(err)
	}
	if c != (Clock{SysHz: 196_800_000, Div: 8, MCLKCycles: 2, BCKCycles: 8}) {
		t.Errorf("default clock %+v", c)
	}
	if c.FSHz() != 48046.875 || c.FS() != 48047 {
		t.Errorf("fs %v (%d)", c.FSHz(), c.FS())
	}
	want := "sys 196800000 Hz / 8 = state machine clock 24600000 Hz; fs 48046.875 Hz, BCK 3075000 Hz, MCLK 12300000 Hz"
	if c.String() != want {
		t.Errorf("banner %q, want %q", c.String(), want)
	}
}

// With no allowed integer divider the port refuses: it makes no other rate, and it has nothing to change the system clock with.
func TestResolveRefusesASystemClockNoDividerFits(t *testing.T) {
	def := DefaultConfig() // 48 kHz within 2,000 ppm
	for _, c := range []struct {
		name string
		cfg  Config
		sys  uint32
	}{
		{"TinyGo's 200 MHz: divider 8 makes 48,828.125 Hz, 17,000 ppm off", def, sysclock.MHz200.Hz},
		{"61.44 MHz: 2.5 is not a divider; 3 makes 40,960 Hz", def, sysclock.MHz61_44.Hz},
		{"a system clock too slow for any divider (it would be 0)", def, 10_000_000},
		{"exactly 48 kHz at 196.8 MHz: the divider makes it 976 ppm off", Config{SampleRate: 48000, BlockFrames: 64}, sysclock.MHz196_8.Hz},
		{"a divider above 65535", Config{SampleRate: 1, MaxErrorPPM: 1_000_000, BlockFrames: 64}, sysclock.MHz196_8.Hz},
		{"above 200 MHz", def, 250_000_000},
		{"no system clock", def, 0},
		{"no sample rate", Config{BlockFrames: 64}, sysclock.MHz196_8.Hz},
	} {
		if clk, err := c.cfg.Resolve(c.sys); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("%s: %+v, %v; want ErrInvalidValue", c.name, clk, err)
		}
	}
	// the same configuration is accepted at the clock that has a divider for it: the refusal is about the clock, not the request
	if _, err := def.Resolve(sysclock.MHz196_8.Hz); err != nil {
		t.Errorf("196.8 MHz: %v", err)
	}
	// the nearest divider is chosen, either side of the rate asked for
	for _, c := range []struct {
		ask uint32
		sys uint32
		div uint32
	}{{48000, 172_000_000, 7}, {48000, 196_500_000, 8}, {24000, 196_800_000, 16}, {96000, 196_800_000, 4}} {
		clk, err := Config{SampleRate: c.ask, MaxErrorPPM: 5000, BlockFrames: 64}.Resolve(c.sys)
		if err != nil || clk.Div != c.div {
			t.Errorf("%d Hz at %d Hz: %+v, %v; want divider %d", c.ask, c.sys, clk, err, c.div)
		}
	}
}

func TestClockValidateRefusesWhatTheChipCannotDo(t *testing.T) {
	ok := Clock{SysHz: 200_000_000, Div: 8, MCLKCycles: 2, BCKCycles: 8}
	for _, c := range []struct {
		name string
		edit func(*Clock)
	}{
		{"divider 0", func(c *Clock) { c.Div = 0 }},
		{"divider 65536", func(c *Clock) { c.Div = 65536 }},
		{"MCLK in one cycle", func(c *Clock) { c.MCLKCycles, c.BCKCycles = 1, 4 }},
		{"BCK not 4 MCLK periods", func(c *Clock) { c.BCKCycles = 9 }},
		{"no system clock", func(c *Clock) { c.SysHz = 0 }},
		{"above 200 MHz", func(c *Clock) { c.SysHz = 250_000_000 }},
	} {
		clk := ok
		c.edit(&clk)
		if err := clk.Validate(); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("%s: %v, want ErrInvalidValue", c.name, err)
		}
	}
	if err := ok.Validate(); err != nil {
		t.Errorf("a good plan: %v", err)
	}
}
