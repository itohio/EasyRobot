package esp32i2s

import (
	"errors"
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/i2s"
)

// The expected values come from an independent implementation of TinyGo's divider search (the same algorithm written in Python with exact
// fractions, ER-ESP-RATE-1's working), not from Rate: achieved Hz = 160 MHz / (Integ + Num/Den) / 256.
func TestRateTable(t *testing.T) {
	for _, tc := range []struct {
		req       uint32
		div       Divider
		hz        float64
		ppm       float64
		wantError bool
	}{
		{req: 44100, div: Divider{14, 76, 441}, hz: 44100, ppm: 0},
		{req: 48000, div: Divider{13, 1, 48}, hz: 48000, ppm: 0},
		{req: 8000, div: Divider{78, 1, 8}, hz: 8000, ppm: 0},
		{req: 16000, div: Divider{39, 1, 16}, hz: 16000, ppm: 0},
		{req: 32000, div: Divider{19, 17, 32}, hz: 32000, ppm: 0},
		{req: 96000, div: Divider{6, 49, 96}, hz: 96000, ppm: 0},
		// not exact: the fraction the search wants has a denominator above 511 (TinyGo's divMax), so it takes the nearest one it can
		{req: 47999, div: Divider{13, 8, 379}, hz: 47998.98682877406, ppm: -0.2744062571550112},
		{req: 44101, div: Divider{14, 59, 343}, hz: 44101.00802304053, ppm: 0.1819242313471488},
		{req: 12345, div: Divider{50, 113, 180}, hz: 12345.001646000219, ppm: 0.13333335111111347},
		// the edges of the integer part: 255 is the largest TinyGo takes, 256 is refused; below 2 is refused
		{req: 2442, div: Divider{255, 226, 241}, hz: 2441.99998, ppm: -0.01328},
		{req: 2441, wantError: true},
		{req: 2000, wantError: true},
		{req: 400000, wantError: true},
		// TinyGo's setClock divides by zero for these (the search picks the fraction 1): refused instead of reaching the panic
		{req: 48082, wantError: true},
		{req: 156316, wantError: true},
		{req: 0, wantError: true},
	} {
		div, hz, err := Rate(SourceHz, tc.req)
		if tc.wantError {
			if !errors.Is(err, ErrRate) {
				t.Errorf("Rate(%d): error %v, want ErrRate", tc.req, err)
			}
			continue
		}
		if err != nil {
			t.Errorf("Rate(%d): %v", tc.req, err)
			continue
		}
		if div != tc.div {
			t.Errorf("Rate(%d): divider %+v, want %+v", tc.req, div, tc.div)
		}
		if math.Abs(hz-tc.hz) > 1e-4 {
			t.Errorf("Rate(%d) = %.6f Hz, want %.6f", tc.req, hz, tc.hz)
		}
		if ppm := ErrorPPM(tc.req, hz); math.Abs(ppm-tc.ppm) > 1e-3 {
			t.Errorf("Rate(%d): %.5f ppm, want %.5f", tc.req, ppm, tc.ppm)
		}
	}
}

// Check takes a rate within the limit, at the limit, and refuses beyond it; the limits are i2s's named choices.
func TestCheckAgainstTheUsersLimit(t *testing.T) {
	for _, req := range []uint32{44100, 48000} {
		if _, err := Check(req, i2s.MaxErrorExact); err != nil {
			t.Errorf("Check(%d, exact): %v: TinyGo makes it exactly", req, err)
		}
	}
	if _, err := Check(47999, i2s.MaxErrorExact); !errors.Is(err, ErrRate) {
		t.Errorf("Check(47999, exact) = %v, want ErrRate: it is off by 0.27 ppm", err)
	}
	if hz, err := Check(47999, 1); err != nil || math.Abs(hz-47998.98682877406) > 1e-4 {
		t.Errorf("Check(47999, 1 ppm) = %v, %v: 0.27 ppm is within it", hz, err)
	}
	// at the limit: the smallest whole limit that holds 0.2744 ppm is 1, one ppm below it (0) refuses; 12345 is +0.1333 ppm
	if _, err := Check(12345, 1); err != nil {
		t.Errorf("Check(12345, 1): %v", err)
	}
	if _, err := Check(12345, 0); !errors.Is(err, ErrRate) {
		t.Errorf("Check(12345, 0) = %v, want ErrRate", err)
	}
	// a rate the divider cannot make at all is refused whatever the limit
	if _, err := Check(400000, i2s.MaxErrorLoose); !errors.Is(err, ErrRate) {
		t.Errorf("Check(400000, loose) = %v, want ErrRate", err)
	}
}

func TestRateDoesNotAllocateOnSuccess(t *testing.T) {
	if n := testing.AllocsPerRun(100, func() {
		_, _, _ = Rate(SourceHz, 47999)
		_, _ = Check(44100, i2s.MaxErrorAudio)
	}); n != 0 {
		t.Fatalf("%v allocations, want 0", n)
	}
}
