package sysclock

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/sysfreq"
)

// What Set writes into the PLL registers is what sysfreq reads back as the plan's clock, for every plan with a PLL: the writer's packing of
// the registers and the reader's decoding agree, in each of the fields (reference divider, feedback, both post dividers).
func TestWhatSetWritesIsWhatSysfreqReads(t *testing.T) {
	for _, c := range []struct {
		name string
		plan Plan
	}{{"MHz196_8", MHz196_8}} {
		cs, fb, prim := c.plan.PLL.regs()
		got, err := sysfreq.Decode(sysfreq.Regs{
			RefCtrl: 2,          // clk_ref from the crystal
			RefDiv:  1 << 8,     // divided by 1
			SysCtrl: 1,          // clk_sys from the auxiliary mux, whose source 0 is the system PLL (Set's last step)
			SysDiv:  1 << 8,     // divided by 1
			PLLCS:   cs | 1<<31, // the PLL locked
			PLLFB:   fb,
			PLLP:    prim,
		})
		if err != nil || got != c.plan.Hz {
			t.Errorf("%s: registers %#x %d %#x read as %d Hz (%v), want %d", c.name, cs, fb, prim, got, err, c.plan.Hz)
		}
	}
}

// Every plan is what its name says: a PLL inside the chip's limits that makes the clock, or none for TinyGo's own.
func TestEveryPlanIsAValidClock(t *testing.T) {
	for _, c := range []struct {
		name   string
		plan   Plan
		hz     uint32
		hasPLL bool
	}{
		{"MHz200", MHz200, 200_000_000, false},
		{"MHz196_8", MHz196_8, 196_800_000, true},
	} {
		if err := c.plan.Validate(); err != nil {
			t.Errorf("%s: %v", c.name, err)
		}
		if c.plan.Hz != c.hz || c.plan.HasPLL() != c.hasPLL {
			t.Errorf("%s: %d Hz, PLL %v; want %d Hz, PLL %v", c.name, c.plan.Hz, c.plan.HasPLL(), c.hz, c.hasPLL)
		}
	}
}

func TestPlanValidateRefusesWhatTheChipCannotDo(t *testing.T) {
	for _, c := range []struct {
		name string
		plan Plan
	}{
		{"no system clock", Plan{}},
		{"above 200 MHz", Plan{Hz: 250_000_000}},
		{"PLL that does not make the clock", Plan{PLL: PLL{FB: 82, Post1: 5, Post2: 1}, Hz: 200_000_000}}, // 196.8 MHz against 200 MHz
		{"VCO below 750 MHz", Plan{PLL: PLL{FB: 50, Post1: 1, Post2: 1}, Hz: 600_000_000}},
		{"VCO above 1600 MHz", Plan{PLL: PLL{FB: 150, Post1: 7, Post2: 1}, Hz: 257_142_857}},
		{"post divider 2 above post divider 1", Plan{PLL: PLL{FB: 82, Post1: 1, Post2: 5}, Hz: 196_800_000}},
		{"FB out of range", Plan{PLL: PLL{FB: 321, Post1: 7, Post2: 7}, Hz: 78_612_244}},
	} {
		if err := c.plan.Validate(); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("%s: %v, want ErrInvalidValue", c.name, err)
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
	for _, c := range []struct {
		name string
		plan Plan
	}{{"MHz200", MHz200}, {"MHz196_8", MHz196_8}} {
		for _, want := range []uint32{100_000, 400_000, 1_000_000} {
			got := i2c(c.plan.Hz, c.plan.TinyGoFreq(want, tinygoHz))
			if dev := got/float64(want) - 1; dev > 0.003 || dev < -0.003 {
				t.Errorf("%s I2C %d Hz: runs at %.0f Hz (%.2f %%) with the corrected request", c.name, want, got, dev*100)
			}
		}
		got := uart(c.plan.Hz, c.plan.TinyGoFreq(115200, tinygoHz))
		if dev := got/115200 - 1; dev > 0.003 || dev < -0.003 {
			t.Errorf("%s UART 115200: runs at %.0f (%.2f %%)", c.name, got, dev*100)
		}
	}
	// without the correction 196.8 MHz is 1.6 % slow: the number the correction exists for
	if dev := i2c(MHz196_8.Hz, 400_000)/400_000 - 1; dev > -0.015 || dev < -0.017 {
		t.Errorf("uncorrected I2C at 196.8 MHz: %.2f %%, want -1.6 %%", dev*100)
	}
	if MHz200.TinyGoFreq(400_000, tinygoHz) != 400_000 {
		t.Error("MHz200 moves no clock and corrects nothing")
	}
	// PWM takes a period: 1 ms asked as 984 us lasts 1 ms at the real clock (the counter is sized at 200 MHz)
	if got := MHz196_8.TinyGoPeriod(1_000_000, tinygoHz); got != 984_000 {
		t.Errorf("PWM period for 1 ms at 196.8 MHz: %d ns, want 984000", got)
	}
}
