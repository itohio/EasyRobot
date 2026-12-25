package mask

import (
	"math"
	"testing"
)

// CarrierHz 0 is baseband: Validate keeps it. It used to replace 0 (and any negative value) with 1 kHz without a word, so a
// baseband configuration was a 1 kHz passband one.
func TestValidateKeepsBasebandCarrier(t *testing.T) {
	defer deadline(t)()
	cfg := DefaultConfig()
	cfg.CarrierHz = 0
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Validate of a baseband configuration: %v", err)
	}
	if cfg.CarrierHz != 0 {
		t.Fatalf("Validate changed CarrierHz 0 to %v", cfg.CarrierHz)
	}
	for _, mode := range []string{"rectangular", "raised_cosine"} {
		cfg := DefaultConfig()
		cfg.CarrierHz, cfg.Envelope = 0, mode
		if err := cfg.Validate(); err != nil {
			t.Errorf("baseband, envelope %q: %v", mode, err)
		}
	}
}

// A carrier that is negative or not a number is an error, not a 1 kHz carrier; a positive one is kept.
func TestValidateRefusesACarrierThatIsNotAFrequency(t *testing.T) {
	defer deadline(t)()
	for _, hz := range []float32{-1, -10_000, float32(math.NaN()), float32(math.Inf(-1))} {
		cfg := DefaultConfig()
		cfg.CarrierHz = hz
		if err := cfg.Validate(); err == nil {
			t.Errorf("CarrierHz %v: Validate accepted it (carrier now %v)", hz, cfg.CarrierHz)
		}
	}
	cfg := DefaultConfig()
	cfg.CarrierHz = 3_000
	if err := cfg.Validate(); err != nil || cfg.CarrierHz != 3_000 {
		t.Errorf("CarrierHz 3000: err %v, carrier %v", err, cfg.CarrierHz)
	}
}

// A baseband signal occupies 0 to half its bandwidth: it must still fit under Nyquist, and a carrier of zero is not exempt.
func TestBasebandBandwidthMustFitUnderNyquist(t *testing.T) {
	defer deadline(t)()
	cfg := DefaultConfig()
	cfg.CarrierHz = 0
	cfg.SamplesPerSymbol = 2 // a symbol rate at fs/2: the raised-cosine bandwidth is past Nyquist
	if err := cfg.Validate(); err == nil {
		t.Fatalf("baseband with a bandwidth of %v Hz at fs %v was accepted", cfg.RequiredBandwidth(), cfg.SampleRate)
	}
}
