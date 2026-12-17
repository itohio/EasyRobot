package sysclock

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/esp32i2s"
)

// The S3 plans against TinyGo's own values: machine.SetCPUFrequency (machine_esp32s3.go:49-61) writes CPU_PER_CONF.CPUPERIOD_SEL and
// PLL_FREQ_SEL as 80 -> (0, 0), 160 -> (1, 0), 240 -> (2, 1), and PLL_FREQ_SEL 0 is the 320 MHz PLL, 1 the 480 MHz one (ESP-IDF
// components/esp_hal_clock/esp32s3/include/hal/clk_tree_ll.h:274-282).
func TestS3PlansAreTinyGosSettings(t *testing.T) {
	for _, tc := range []struct {
		plan       Plan
		period, pl uint32
		pllHz      uint32
	}{
		{MHz80, 0, 0, 320_000_000},
		{MHz160, 1, 0, 320_000_000},
		{MHz240, 2, 1, 480_000_000},
	} {
		s, err := s3Setting(tc.plan)
		if err != nil {
			t.Fatalf("%d Hz: %v", tc.plan.Hz, err)
		}
		if s.CPUPeriodSel != tc.period || s.PLLFreqSel != tc.pl || s.PLLHz() != tc.pllHz {
			t.Errorf("%d Hz: CPUPERIOD_SEL %d, PLL_FREQ_SEL %d, PLL %d Hz; want %d, %d, %d", tc.plan.Hz, s.CPUPeriodSel, s.PLLFreqSel, s.PLLHz(), tc.period, tc.pl, tc.pllHz)
		}
	}
}

// Anything TinyGo's SetCPUFrequency does not take is refused here first, with the plans of the RP2040 among them.
func TestS3RefusesWhatTinyGoCannotSet(t *testing.T) {
	for _, p := range []Plan{MHz200, MHz196_8, {Hz: 120_000_000}, {Hz: 0}, {Hz: 240_000_000, PLL: PLL{FB: 1, Post1: 1, Post2: 1}}} {
		if _, err := s3Setting(p); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("%d Hz (PLL %+v): error %v, want ErrInvalidValue", p.Hz, p.PLL, err)
		}
	}
}

// The I2S coupling (ER-ESP-SYSCLK-1 fact 1): TinyGo's I2S divides a 160 MHz source (esp32i2s.SourceHz). ESP-IDF defines that source,
// PLL_F160M, as "derived from PLL, and has a fixed frequency of 160MHz" (components/soc/esp32s3/include/soc/clk_tree_defs.h:143) while the PLL
// itself is 320 or 480 MHz by PLL_FREQ_SEL: every S3 plan keeps it at 160 MHz, so Set needs no I2S guard. This pins that for the plan table: a plan
// added later with another PLL fails here.
func TestEveryS3PlanKeepsTheI2SSourceAt160MHz(t *testing.T) {
	for _, p := range []Plan{MHz80, MHz160, MHz240} {
		hz, err := I2SSourceHz(p)
		if err != nil || hz != esp32i2s.SourceHz {
			t.Errorf("%d Hz CPU: I2S source %d Hz (%v), want %d", p.Hz, hz, err, esp32i2s.SourceHz)
		}
	}
}

// The C6: TinyGo has no setter (machine_esp32c6.go:23-27, CPUFrequency is the constant 160 MHz, the runtime sets SPLL 480 / 3 at start-up,
// runtime_esp32c6.go:55-60), so a plan is accepted only when it is what the chip already runs.
func TestC6RefusesAnyPlanButTheCurrentOne(t *testing.T) {
	if err := c6Check(MHz160, 160_000_000); err != nil {
		t.Fatalf("the current clock: %v", err)
	}
	for _, p := range []Plan{MHz80, MHz240, MHz200, MHz196_8} {
		if err := c6Check(p, 160_000_000); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("%d Hz on the C6: error %v, want ErrInvalidValue", p.Hz, err)
		}
	}
}
