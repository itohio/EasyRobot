package i2s

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// The port never changes the system clock: Configure only checks that it is the plan's, and a plan whose clock the program has not set up
// is refused with ErrInvalidState, for every row, so a PLL plan is never applied as a side effect of opening a port.
func TestAPlanIsRefusedWhenTheSystemClockIsNotItsOwn(t *testing.T) {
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
