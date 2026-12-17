package i2s

import (
	"math"
	"testing"
)

// DefaultConfig is what every example starts from: pinned, so naming the precision choices cannot change it.
func TestDefaultConfigIsPinned(t *testing.T) {
	want := Config{SampleRate: 48000, MaxErrorPPM: 2000, BlockFrames: 64}
	if got := DefaultConfig(); got != want {
		t.Fatalf("DefaultConfig() = %+v, want %+v", got, want)
	}
	if DefaultConfig().MaxErrorPPM != MaxErrorAudio {
		t.Fatalf("the default precision is %d ppm, not MaxErrorAudio (%d)", DefaultConfig().MaxErrorPPM, MaxErrorAudio)
	}
}

// The named choices, their values, and what a parts-per-million error is in cents (1200 x log2(1 + ppm/1e6)): the doc comments quote these.
func TestPrecisionChoicesAndTheirCents(t *testing.T) {
	for _, tc := range []struct {
		name  string
		ppm   uint32
		value uint32
		cents float64 // as the doc comment states it
	}{
		{"MaxErrorExact", MaxErrorExact, 0, 0},
		{"MaxErrorAudio", MaxErrorAudio, 2000, 3.46},
		{"MaxErrorLoose", MaxErrorLoose, 20000, 34.3},
	} {
		if tc.ppm != tc.value {
			t.Errorf("%s = %d, want %d", tc.name, tc.ppm, tc.value)
		}
		got := 1200 * math.Log2(1+float64(tc.ppm)/1e6)
		if math.Abs(got-tc.cents) > 0.05 {
			t.Errorf("%s: %d ppm is %.3f cents, the doc says %.2f", tc.name, tc.ppm, got, tc.cents)
		}
	}
}

// What each choice does on the RP2040 at the two system clocks the examples run: 48 kHz is exact only at 196.608 MHz (divider 8 x 24.576 MHz),
// which no sysclock plan makes; the owner's 196.8 MHz is +976 ppm, and TinyGo's own 200 MHz is +17,252 ppm.
func TestWhatEachChoiceDoesOnTheRP2040(t *testing.T) {
	for _, tc := range []struct {
		sysHz  uint32
		choice uint32
		ok     bool
	}{
		{196_608_000, MaxErrorExact, true},
		{196_800_000, MaxErrorExact, false},
		{196_800_000, MaxErrorAudio, true}, // +976 ppm: the owner's clock
		{200_000_000, MaxErrorAudio, false},
		{200_000_000, MaxErrorLoose, true}, // +17,252 ppm: TinyGo's clock, for a use that does not care about pitch
	} {
		cfg := DefaultConfig()
		cfg.MaxErrorPPM = tc.choice
		_, err := cfg.Resolve(tc.sysHz)
		if (err == nil) != tc.ok {
			t.Errorf("48 kHz at %d Hz within %d ppm: error %v, want ok=%v", tc.sysHz, tc.choice, err, tc.ok)
		}
	}
}
