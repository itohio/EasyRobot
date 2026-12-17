package sysclock

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
)

// The ESP plans: the CPU clock of the ESP32-S3 (80, 160 or 240 MHz) and the ESP32-C6 (160 MHz). They are Plans with no PLL setting: the chip's own
// PLL is TinyGo's and this package does not program it. Plan.Validate is the RP2040's (it refuses above 200 MHz); on the ESP the plan is checked by
// Set, from the tables below.
var (
	// MHz80 is the S3 at 80 MHz (the 320 MHz PLL).
	MHz80 = Plan{Hz: 80_000_000}
	// MHz160 is the S3 at 160 MHz (the 320 MHz PLL), and the C6 at the 160 MHz TinyGo runs it at, the only plan the C6 has.
	MHz160 = Plan{Hz: 160_000_000}
	// MHz240 is the S3 at 240 MHz (the 480 MHz PLL), the clock TinyGo's start-up sets (runtime_esp32s3.go:50-70).
	MHz240 = Plan{Hz: 240_000_000}
)

// s3Setting is the S3's CPU_PER_CONF fields for a plan: what machine.SetCPUFrequency writes (machine_esp32s3.go:49-61, TinyGo 0.43). The plan is
// refused here when TinyGo's function would refuse it, so Set never asks TinyGo for a frequency it does not take.
type s3Regs struct {
	CPUPeriodSel uint32 // SYSTEM.CPU_PER_CONF.CPUPERIOD_SEL
	PLLFreqSel   uint32 // SYSTEM.CPU_PER_CONF.PLL_FREQ_SEL: 0 the 320 MHz PLL, 1 the 480 MHz PLL
}

func s3Setting(p Plan) (s3Regs, error) {
	if p.HasPLL() {
		return s3Regs{}, fmt.Errorf("sysclock: the S3 plan has a PLL setting %+v: the PLL is TinyGo's: %w", p.PLL, devices.ErrInvalidValue)
	}
	switch p.Hz {
	case 80_000_000:
		return s3Regs{CPUPeriodSel: 0, PLLFreqSel: 0}, nil
	case 160_000_000:
		return s3Regs{CPUPeriodSel: 1, PLLFreqSel: 0}, nil
	case 240_000_000:
		return s3Regs{CPUPeriodSel: 2, PLLFreqSel: 1}, nil
	}
	return s3Regs{}, fmt.Errorf("sysclock: the S3 runs at 80, 160 or 240 MHz, not %d Hz (machine_esp32s3.go:63): %w", p.Hz, devices.ErrInvalidValue)
}

// PLLHz is the PLL the setting selects: ESP-IDF components/esp_hal_clock/esp32s3/include/hal/clk_tree_ll.h:274-282 (PLL_FREQ_SEL 0 is 320 MHz, 1 is 480 MHz).
func (s s3Regs) PLLHz() uint32 {
	if s.PLLFreqSel == 0 {
		return 320_000_000
	}
	return 480_000_000
}

// i2sSourceHz is the PLL_F160M clock the setting leaves for TinyGo's I2S. ESP-IDF defines PLL_F160M as "derived from PLL, and has a fixed frequency
// of 160MHz" (components/soc/esp32s3/include/soc/clk_tree_defs.h:143); the divider that makes it is inferred (320 / 2, 480 / 3: the same file
// :340-342 says PLL_D2 is 240 MHz at 480 and 160 MHz at 320), so a setting whose PLL gives another value reports it here and the test fails.
func (s s3Regs) i2sSourceHz() uint32 {
	switch s.PLLHz() {
	case 320_000_000:
		return s.PLLHz() / 2
	case 480_000_000:
		return s.PLLHz() / 3
	}
	return 0
}

// I2SSourceHz is the clock the ESP I2S divides, in Hz, when the S3's CPU runs the plan p. It is 160 MHz for every S3 plan, so changing the CPU clock
// does not move the I2S rate (and a running port needs no guard against Set).
func I2SSourceHz(p Plan) (uint32, error) {
	s, err := s3Setting(p)
	if err != nil {
		return 0, err
	}
	return s.i2sSourceHz(), nil
}

// c6Check accepts a plan on the C6 only when it is the clock the chip already runs (cur, TinyGo's constant): TinyGo has no setter for it
// (machine_esp32c6.go:23-27), and writing PCR registers here would be a second owner of what the runtime sets (runtime_esp32c6.go:55-60).
func c6Check(p Plan, cur uint32) error {
	if p.HasPLL() || p.Hz != cur {
		return fmt.Errorf("sysclock: the C6 runs at %d Hz and TinyGo has no way to change it, not %d Hz: %w", cur, p.Hz, devices.ErrInvalidValue)
	}
	return nil
}
