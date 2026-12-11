package i2s

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// The rows of the sample rate options, each checked for what it must be: an integer divider, a PLL inside the chip's limits that makes the
// system clock, MCLK = 256 fs and BCK = 64 fs exactly, and the fs the table says.
func TestEveryRowIsAnIntegerDividerOf256fsMCLKAnd64fsBCK(t *testing.T) {
	want := map[string]struct {
		fsMilli  uint64 // fs in millihertz
		mclk     uint32 // Hz
		pllSysHz uint32 // 0 = no PLL
		cycles   uint64 // state machine cycles in a 64-frame block
	}{
		"B": {48_828_125, 12_500_000, 0, 262_144},
		"C": {47_973_632, 12_281_250, 196_500_000, 262_144},
		"D": {48_046_875, 12_300_000, 196_800_000, 262_144},
		"E": {47_991_071, 12_285_714, 172_000_000, 229_376},
		"F": {48_000_000, 12_288_000, 61_440_000, 81_920},
	}
	if len(Rows) != len(want) {
		t.Fatalf("%d rows, want %d", len(Rows), len(want))
	}
	for _, r := range Rows {
		w, ok := want[r.Name]
		if !ok {
			t.Errorf("row %s is not in the table", r.Name)
			continue
		}
		c := r.Clock
		if err := c.Validate(); err != nil {
			t.Errorf("row %s: %v", r.Name, err)
			continue
		}
		if c.Div < 1 {
			t.Errorf("row %s: divider %d is not an integer of at least 1", r.Name, c.Div)
		}
		if got := c.FSMilliHz(); got != w.fsMilli {
			t.Errorf("row %s: fs %d mHz, want %d", r.Name, got, w.fsMilli)
		}
		// MCLK = 256 fs and BCK = 64 fs exactly: in cycles, 256 MCLK periods and 64 BCK periods make one frame.
		if 256*uint64(c.MCLKCycles) != c.cyclesPerFrame() || 64*uint64(c.BCKCycles) != c.cyclesPerFrame() {
			t.Errorf("row %s: %d MCLK cycles and %d BCK cycles do not make 256 and 64 periods of one frame", r.Name, c.MCLKCycles, c.BCKCycles)
		}
		if got := uint32(c.MCLKMilliHz() / 1000); got != w.mclk {
			t.Errorf("row %s: MCLK %d Hz, want %d", r.Name, got, w.mclk)
		}
		if ratio := float64(c.MCLKMilliHz()) / float64(c.FSMilliHz()); ratio < 255.99 || ratio > 256.01 { // millihertz truncation only
			t.Errorf("row %s: MCLK/fs = %v", r.Name, ratio)
		}
		if ratio := float64(c.BCKMilliHz()) / float64(c.FSMilliHz()); ratio < 63.99 || ratio > 64.01 {
			t.Errorf("row %s: BCK/fs = %v", r.Name, ratio)
		}
		if c.HasPLL() != (w.pllSysHz != 0) || (c.HasPLL() && c.PLL.SysHz() != w.pllSysHz) {
			t.Errorf("row %s: PLL %+v, want sys %d Hz", r.Name, c.PLL, w.pllSysHz)
		}
		if blk := uint64(c.CyclesPerBlock(64)); blk != w.cycles { // system clock cycles in a 64-frame block
			t.Errorf("row %s: %d cycles in a 64-frame block, want %d", r.Name, blk, w.cycles)
		}
		// exactly 48 kHz only where the table says so
		if exact := c.FSMilliHz() == 48_000_000; exact != (r.Name == "F") {
			t.Errorf("row %s: exactly 48 kHz = %v", r.Name, exact)
		}
		if r.Name == "F" {
			if err := c.Supported(); !errors.Is(err, devices.ErrNotSupported) {
				t.Errorf("row F: Supported = %v, want ErrNotSupported (the port's programs make 8 and 2 cycles)", err)
			}
		} else if err := c.Supported(); err != nil {
			t.Errorf("row %s: Supported = %v", r.Name, err)
		}
	}
}

// The default is row D, the owner's clock: 196.8 MHz from the PLL, divider 8, 48,046.875 Hz, MCLK 12.3 MHz.
func TestDefaultIsRowD(t *testing.T) {
	c := DefaultConfig().Clock
	if c != RowD || !c.HasPLL() || c.SysHz != 196_800_000 || c.Div != 8 {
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

func TestClockValidateRefusesWhatTheChipOrTheClocksCannotDo(t *testing.T) {
	ok := RowB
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
		{"PLL that does not make the clock", func(c *Clock) { c.PLL = PLL{FB: 82, Post1: 5, Post2: 1} }}, // 196.8 MHz against 200 MHz
		{"VCO below 750 MHz", func(c *Clock) { c.PLL, c.SysHz = PLL{FB: 50, Post1: 1, Post2: 1}, 600_000_000 }},
		{"VCO above 1600 MHz", func(c *Clock) { c.PLL, c.SysHz = PLL{FB: 150, Post1: 7, Post2: 1}, 257_142_857 }},
		{"post divider 2 above post divider 1", func(c *Clock) { c.PLL, c.SysHz = PLL{FB: 82, Post1: 1, Post2: 5}, 196_800_000 }},
		{"FB out of range", func(c *Clock) { c.PLL, c.SysHz = PLL{FB: 321, Post1: 7, Post2: 7}, 78_612_244 }},
	} {
		clk := ok
		c.edit(&clk)
		if err := clk.Validate(); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("%s: %v, want ErrInvalidValue", c.name, err)
		}
	}
}

// Only row F makes exactly 48 kHz. Searched over the whole space the chip allows: every PLL (reference divider 1 or 2, FB 16-320, post dividers
// 1-7 each, VCO 750-1600 MHz), every system clock up to 200 MHz, every integer divider, every cycle count with MCLK = 256, 384, 512 or 768 fs.
// With MCLK = 256 fs there is one system clock, 61.44 MHz, with divider 1, 20 cycles per bit clock period and 5 per master clock period; at
// the other ratios there is none; and TinyGo's 200 MHz makes none.
func TestOnlyRowFMakesExactly48kHz(t *testing.T) {
	// every system clock a PLL can make up to 200 MHz, in hertz as a numerator over the reference divider (12 MHz x FB / (ref x post1 x post2))
	sys := map[uint64]bool{}
	for ref := uint64(1); ref <= 2; ref++ {
		for fb := uint64(16); fb <= 320; fb++ {
			vco := 12_000_000 * fb / ref // exact when it is used: checked below
			if 12_000_000*fb%ref != 0 || vco < pllVCOMin || vco > pllVCOMax {
				continue
			}
			for p1 := uint64(1); p1 <= 7; p1++ {
				for p2 := uint64(1); p2 <= 7; p2++ {
					if vco%(p1*p2) == 0 && vco/(p1*p2) <= MaxSysHz {
						sys[vco/(p1*p2)] = true
					}
				}
			}
		}
	}
	// 2061 clocks in all, 1072 of them a whole number of hertz: only those can equal 48,000 x 64 x bck x div, an integer. A search over fewer
	// clocks would prove less, so the count is pinned.
	if len(sys) != 1072 {
		t.Fatalf("%d distinct whole-hertz PLL system clocks up to 200 MHz, want 1072", len(sys))
	}
	type sol struct{ sys, div, bck, mclk uint64 }
	for _, ratio := range []uint64{256, 384, 512, 768} {
		var found []sol
		for bck := uint64(2); bck <= 256; bck++ { // cycles per bit clock period
			if bitsPerFrame*bck%ratio != 0 {
				continue
			}
			mclk := bitsPerFrame * bck / ratio // cycles per master clock period
			if mclk < 2 {
				continue
			}
			for div := uint64(1); ; div++ {
				s := 48000 * bitsPerFrame * bck * div
				if s > MaxSysHz {
					break
				}
				if sys[s] {
					found = append(found, sol{s, div, bck, mclk})
				}
			}
		}
		if ratio == 256 {
			if len(found) != 1 || found[0] != (sol{61_440_000, 1, 20, 5}) {
				t.Errorf("MCLK 256 fs: %+v, want only 61.44 MHz / 1 / 20 / 5 (row F)", found)
			}
		} else if len(found) != 0 {
			t.Errorf("MCLK %d fs: %+v, want none", ratio, found)
		}
	}
	// TinyGo's 200 MHz: no divider and cycle count makes exactly 48 kHz
	for bck := uint64(2); bck <= 256; bck++ {
		for div := uint64(1); div <= 200; div++ {
			if 200_000_000 == 48000*bitsPerFrame*bck*div {
				t.Errorf("200 MHz makes 48 kHz with %d cycles and divider %d", bck, div)
			}
		}
	}
}

// TinyGo derives the I2C and UART dividers from machine.CPUFrequency(), 200 MHz whatever the PLL was set to. After a plan at 196.8 MHz the
// peripherals run 1.6 % slow unless the frequency asked of TinyGo is corrected; TinyGoFreq makes the correction. The test runs TinyGo's own
// formulas (machine_rp2_i2c.go:162-167, machine_rp2_uart.go:109) against the real system clock.
func TestTinyGoFreqKeepsI2CAndUARTOnRateAfterThePLLMoves(t *testing.T) {
	const tinygoHz = 200_000_000
	i2c := func(sys, asked uint32) float64 { // the SCL rate the divider TinyGo computes gives at the real clock
		period := (tinygoHz + asked/2) / asked
		return float64(sys) / float64(period)
	}
	uart := func(sys, asked uint32) float64 { // the baud rate: div = 8 x CPUFrequency / baud, the real rate is 8 x sys / div
		return 8 * float64(sys) / float64(8*uint64(tinygoHz)/uint64(asked))
	}
	for _, row := range []Row{{"B", RowB}, {"C", RowC}, {"D", RowD}, {"E", RowE}} {
		c := row.Clock
		for _, want := range []uint32{100_000, 400_000, 1_000_000} {
			got := i2c(c.SysHz, c.TinyGoFreq(want, tinygoHz))
			if dev := got/float64(want) - 1; dev > 0.003 || dev < -0.003 {
				t.Errorf("row %s I2C %d Hz: runs at %.0f Hz (%.2f %%) with the corrected request", row.Name, want, got, dev*100)
			}
		}
		got := uart(c.SysHz, c.TinyGoFreq(115200, tinygoHz))
		if dev := got/115200 - 1; dev > 0.003 || dev < -0.003 {
			t.Errorf("row %s UART 115200: runs at %.0f (%.2f %%)", row.Name, got, dev*100)
		}
	}
	// without the correction row D is 1.6 % slow: the number the correction exists for
	if dev := i2c(RowD.SysHz, 400_000)/400_000 - 1; dev > -0.015 || dev < -0.017 {
		t.Errorf("uncorrected I2C at row D: %.2f %%, want -1.6 %%", dev*100)
	}
	if RowB.TinyGoFreq(400_000, tinygoHz) != 400_000 {
		t.Error("row B moves no clock and corrects nothing")
	}
	// PWM takes a period: 1 ms asked as 984 us lasts 1 ms at the real clock (the counter is sized at 200 MHz)
	if got := RowD.TinyGoPeriod(1_000_000, tinygoHz); got != 984_000 {
		t.Errorf("PWM period for 1 ms at row D: %d ns, want 984000", got)
	}
}
