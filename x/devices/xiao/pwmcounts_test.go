package xiao

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// A slice counting 0..top has top+1 counts per period. With top = 39999 a 20 ms period (50 Hz) is 40000 counts, so every
// microsecond is exactly two counts.
func TestPulseCountsAreThePulseShareOfThePeriod(t *testing.T) {
	const top, period = 39999, 20000
	for _, c := range []struct{ us, want uint32 }{{0, 0}, {500, 1000}, {1500, 3000}, {2500, 5000}, {20000, 39999}} {
		got, err := PulseCounts(c.us, period, top)
		if err != nil || got != c.want {
			t.Errorf("PulseCounts(%d) = %d, %v, want %d", c.us, got, err, c.want)
		}
	}
}

// A full-period pulse must stay at or under top: the slice's level register is 16 bits and 65536 would wrap to 0.
func TestPulseCountsNeverExceedTopEvenAtSixteenBits(t *testing.T) {
	got, err := PulseCounts(20000, 20000, 65535)
	if err != nil || got != 65535 {
		t.Errorf("full period at top 65535 = %d, %v, want 65535", got, err)
	}
	// 1500 µs of 20 ms across 65536 counts is 4915.2, rounded down.
	if got, _ := PulseCounts(1500, 20000, 65535); got != 4915 {
		t.Errorf("1500 µs at top 65535 = %d, want 4915", got)
	}
}

func TestPulseCountsRefuseWhatDoesNotFitThePeriod(t *testing.T) {
	if _, err := PulseCounts(20001, 20000, 39999); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("a pulse longer than the period: error = %v, want ErrInvalidValue", err)
	}
	if _, err := PulseCounts(1500, 0, 39999); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("a zero period: error = %v, want ErrInvalidState", err)
	}
}

// Set runs every 100 ms in the firmware: it must not allocate.
func TestPulseCountsAllocateNothing(t *testing.T) {
	if n := testing.AllocsPerRun(100, func() { _, _ = PulseCounts(1500, 20000, 39999) }); n != 0 {
		t.Errorf("PulseCounts allocates %v times per call", n)
	}
}
