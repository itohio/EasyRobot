package i2s

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// CheckSystemClock, which Configure calls with the clock the chip runs at (rp2040.go), accepts a system clock that is the plan's and
// refuses any other with ErrInvalidState, for every row. This pins the check, not Configure: that Configure applies no PLL itself cannot be
// tested on the host, because Configure is TinyGo-only (it drives the machine package).
func TestCheckSystemClockRefusesAnyClockButTheOwn(t *testing.T) {
	const tinygoHz = 200_000_000
	for _, r := range Rows {
		for _, got := range []uint32{tinygoHz, r.Clock.SysHz} {
			err := r.Clock.CheckSystemClock(got)
			if got == r.Clock.SysHz {
				if err != nil {
					t.Errorf("row %s at its own clock: %v", r.Name, err)
				}
				continue
			}
			if !errors.Is(err, devices.ErrInvalidState) {
				t.Errorf("row %s at %d Hz: %v, want ErrInvalidState", r.Name, got, err)
			}
		}
	}
	if err := RowB.CheckSystemClock(tinygoHz); err != nil {
		t.Errorf("row B at TinyGo's clock: %v", err)
	}
	if err := RowD.CheckSystemClock(tinygoHz); err == nil {
		t.Error("row D at TinyGo's 200 MHz was accepted: nothing set the PLL")
	}
}
