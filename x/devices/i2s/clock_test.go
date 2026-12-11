package i2s

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// The divider is an integer, or an error: never a rounded fraction.
func TestPlanClockIsAnIntegerOrAnError(t *testing.T) {
	cases := []struct {
		sys, fs uint32
		div     uint32 // 0 = an error
		fsMilli uint64
	}{
		{196_608_000, 48000, 8, 48_000_000}, // exact: 196.608 MHz / (512 * 8)
		{196_800_000, 48000, 8, 48_046_875}, // +0.098 %
		{200_000_000, 48000, 0, 0},          // 200 MHz: the nearest integer divider (8) gives 48,828 Hz, +1.7 %
		{125_000_000, 48000, 0, 0},          // divider 5 gives 47,683 Hz, -0.66 %
		{172_000_000, 48000, 7, 47_991_071}, // -0.019 %
		{196_608_000, 96000, 4, 96_000_000},
		{196_608_000, 24000, 16, 24_000_000},
		{196_608_000, 0, 0, 0},
		{0, 48000, 0, 0},
		{1_000_000, 48000, 0, 0}, // divider below 1
	}
	for _, c := range cases {
		got, err := PlanClock(c.sys, c.fs)
		if c.div == 0 {
			if !errors.Is(err, devices.ErrInvalidValue) {
				t.Errorf("sys %d fs %d: got %+v err %v, want ErrInvalidValue", c.sys, c.fs, got, err)
			}
			continue
		}
		if err != nil {
			t.Errorf("sys %d fs %d: %v", c.sys, c.fs, err)
			continue
		}
		if got.Div != c.div || got.SysHz != c.sys || got.FSMilliHz() != c.fsMilli {
			t.Errorf("sys %d fs %d: div %d fs %d mHz, want div %d fs %d mHz", c.sys, c.fs, got.Div, got.FSMilliHz(), c.div, c.fsMilli)
		}
	}
}

// MCLK is 256 fs and BCK 64 fs of the same fs, whatever the divider.
func TestClockRatesAreFixedMultiplesOfFS(t *testing.T) {
	c, err := PlanClock(196_608_000, 48000)
	if err != nil {
		t.Fatal(err)
	}
	if c.FSMilliHz() != 48_000_000 || c.BCKMilliHz() != 64*48_000_000 || c.MCLKMilliHz() != 256*48_000_000 {
		t.Errorf("fs %d, BCK %d, MCLK %d mHz", c.FSMilliHz(), c.BCKMilliHz(), c.MCLKMilliHz())
	}
	if c.FS() != 48000 {
		t.Errorf("FS() = %d", c.FS())
	}
	c, _ = PlanClock(196_800_000, 48000)
	if c.FSMilliHz()*256 != c.MCLKMilliHz() && (c.MCLKMilliHz()-c.FSMilliHz()*256) > 256 { // equal up to the millihertz truncation
		t.Errorf("MCLK %d mHz is not 256 x fs %d mHz", c.MCLKMilliHz(), c.FSMilliHz())
	}
}

// The tolerance is 0.2 % on both sides.
func TestPlanClockToleranceIsTwoPerMille(t *testing.T) {
	// divider 8 at sys: fs = sys/4096. 48 kHz * 1.0019 and * 0.9981 are inside, * 1.0021 and * 0.9979 outside.
	in := []uint32{196_608_000 * 10019 / 10000, 196_608_000 * 9981 / 10000}
	out := []uint32{196_608_000 * 10021 / 10000, 196_608_000 * 9979 / 10000}
	for _, sys := range in {
		if _, err := PlanClock(sys, 48000); err != nil {
			t.Errorf("sys %d: %v, want accepted", sys, err)
		}
	}
	for _, sys := range out {
		if _, err := PlanClock(sys, 48000); err == nil {
			t.Errorf("sys %d: accepted, want an error", sys)
		}
	}
}

// 200 MHz cannot make 48 kHz; the PLL search finds a system clock that can, and what it returns is itself a valid plan.
func TestPLLForFindsASystemClockThatMakesTheRate(t *testing.T) {
	for _, fs := range []uint32{48000, 44100, 32000, 96000, 24000, 16000} {
		pll, c, err := PLLFor(fs)
		if err != nil {
			t.Errorf("fs %d: %v", fs, err)
			continue
		}
		if pll.SysHz() != c.SysHz || pll.SysHz() > MaxSysHz || pll.SysHz() < minSysHz {
			t.Errorf("fs %d: PLL %+v sys %d, plan %+v", fs, pll, pll.SysHz(), c)
		}
		if v := pll.VCOHz(); v < pllVCOMin || v > pllVCOMax {
			t.Errorf("fs %d: VCO %d out of range", fs, v)
		}
		if pll.Post1 < pll.Post2 || pll.Post1 > 7 || pll.Post2 < 1 || pll.FB < 16 || pll.FB > 320 {
			t.Errorf("fs %d: PLL %+v out of the chip's ranges", fs, pll)
		}
		if _, err := PlanClock(pll.SysHz(), fs); err != nil {
			t.Errorf("fs %d: %v", fs, err)
		}
	}
	pll, c, _ := PLLFor(48000)
	if pll != (PLL{FB: 82, Post1: 5, Post2: 1}) || c.Div != 8 || c.FSMilliHz() != 48_046_875 {
		t.Errorf("48 kHz: %+v %+v, want FB 82 / 5 / 1 = 196.8 MHz, divider 8, 48046.875 Hz", pll, c)
	}
	if _, _, err := PLLFor(1); err == nil {
		t.Error("1 Hz: want an error")
	}
}

// The board's clock, pinned: the PLL makes 196.8 MHz (VCO 984 MHz = 12 x 82, post dividers 5 and 1), one divider of exactly 8 feeds every state
// machine (24.6 MHz), and the three clocks are 2, 8 and 512 state machine ticks per period: MCLK 12.3 MHz, BCK 3.075 MHz, fs 48,046.875 Hz.
func TestTheBoardClockIsPinned(t *testing.T) {
	pll, c, err := PLLFor(48000)
	if err != nil {
		t.Fatal(err)
	}
	if pll != (PLL{FB: 82, Post1: 5, Post2: 1}) || pll.VCOHz() != 984_000_000 || pll.SysHz() != 196_800_000 {
		t.Errorf("PLL %+v: VCO %d sys %d, want FB 82 / 5 / 1: 984 MHz, 196.8 MHz", pll, pll.VCOHz(), pll.SysHz())
	}
	if c.SysHz != 196_800_000 || c.Div != 8 {
		t.Fatalf("clock %+v, want sys 196800000, divider 8", c)
	}
	tick := uint64(c.SysHz / c.Div) // state machine ticks per second, every machine
	if tick != 24_600_000 {
		t.Errorf("state machine clock %d Hz, want 24.6 MHz", tick)
	}
	if got := [3]uint64{tick / 2, tick / 8, tick / 512}; got != [3]uint64{12_300_000, 3_075_000, 48_046} { // fs truncated to whole Hz
		t.Errorf("MCLK, BCK, fs = %v", got)
	}
	if c.MCLKMilliHz() != 12_300_000_000 || c.BCKMilliHz() != 3_075_000_000 || c.FSMilliHz() != 48_046_875 {
		t.Errorf("MCLK %d, BCK %d, fs %d mHz", c.MCLKMilliHz(), c.BCKMilliHz(), c.FSMilliHz())
	}
	want := "sys 196800000 Hz / 8 = state machine clock 24600000 Hz; fs 48046.875 Hz, BCK 3075000 Hz, MCLK 12300000 Hz"
	if c.String() != want {
		t.Errorf("banner %q, want %q", c.String(), want)
	}
}

// FSHz is the rate the divider really makes, with no rounding: what a filter or a tone is designed from.
func TestFSHzIsTheExactRate(t *testing.T) {
	c, err := PlanClock(196_800_000, 48000)
	if err != nil {
		t.Fatal(err)
	}
	if c.FSHz() != 48046.875 { // 196.8 MHz / 4096, exact in binary floating point
		t.Errorf("FSHz = %v, want 48046.875", c.FSHz())
	}
	if c.FS() != 48047 {
		t.Errorf("FS = %d", c.FS())
	}
}
