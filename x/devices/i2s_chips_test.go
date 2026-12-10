package devices

import (
	"errors"
	"testing"
)

func TestI2SNeedsMCLK(t *testing.T) {
	cases := []struct {
		name  string
		chips []I2SChip
		want  bool
	}{
		{"default pair PCM1808 + PCM5102", []I2SChip{I2SPCM1808, I2SPCM5102}, true},
		{"PCM5102 alone", []I2SChip{I2SPCM5102}, false},
		{"MAX98357A alone", []I2SChip{I2SMAX98357A}, false},
		{"CS4344 alone", []I2SChip{I2SCS4344}, true},
		{"nothing", nil, false},
	}
	for _, c := range cases {
		if got := I2SNeedsMCLK(c.chips...); got != c.want {
			t.Errorf("%s: I2SNeedsMCLK = %v, want %v", c.name, got, c.want)
		}
	}
}

func TestI2SCheckRateAgainstChips(t *testing.T) {
	if err := I2SCheckRate(48000, I2SPCM1808, I2SPCM5102); err != nil {
		t.Errorf("48 kHz default pair: %v", err)
	}
	if err := I2SCheckRate(192000, I2SPCM1808, I2SPCM5102); !errors.Is(err, ErrInvalidValue) {
		t.Errorf("192 kHz with PCM1808: err = %v, want ErrInvalidValue", err)
	}
	if err := I2SCheckRate(192000, I2SPCM5102); err != nil {
		t.Errorf("192 kHz PCM5102 alone: %v", err)
	}
}

func TestI2SChipsHaveRolesAndNames(t *testing.T) {
	for _, c := range []I2SChip{I2SPCM1808, I2SPCM5102, I2SMAX98357A, I2SCS4344} {
		if c.Name == "" || c.MaxRate == 0 {
			t.Errorf("chip %+v is incomplete", c)
		}
	}
	if I2SPCM1808.Role != I2SRoleADC {
		t.Errorf("PCM1808 role = %v, want ADC", I2SPCM1808.Role)
	}
	for _, c := range []I2SChip{I2SPCM5102, I2SMAX98357A, I2SCS4344} {
		if c.Role != I2SRoleDAC {
			t.Errorf("%s role = %v, want DAC", c.Name, c.Role)
		}
	}
}

func TestI2SCS4344RunsTo192kHz(t *testing.T) {
	// CS4344 datasheet DS613F2 §1 features: "Automatically Detects Sample
	// Rates up to 192 kHz."
	if err := I2SCheckRate(192000, I2SCS4344); err != nil {
		t.Errorf("CS4344 at 192 kHz: %v", err)
	}
}

func TestI2SPCM1802IsA96kHzADCThatTakesMCLKAt256fs(t *testing.T) {
	// PCM1802 datasheet SLES023D: sampling 16 to 96 kHz (§6.5), system clock
	// 256, 384, 512 or 768 fs auto-detected in slave mode (§7.3.3). The port
	// can drive 256.
	c := I2SPCM1802
	if c.Name != "PCM1802" || c.Role != I2SRoleADC || c.MCLKMultiple != 256 || c.MaxRate != 96000 {
		t.Errorf("PCM1802 = %+v", c)
	}
	if err := I2SCheckRate(48000, I2SPCM1802, I2SCS4344); err != nil {
		t.Errorf("48 kHz PCM1802 + CS4344: %v", err)
	}
	if err := I2SCheckRate(96000, I2SPCM1802); err != nil {
		t.Errorf("96 kHz PCM1802: %v", err)
	}
	if err := I2SCheckRate(96001, I2SPCM1802); !errors.Is(err, ErrInvalidValue) {
		t.Errorf("96001 Hz with PCM1802: err = %v, want ErrInvalidValue", err)
	}
	if !I2SNeedsMCLK(I2SPCM1802, I2SPCM5102) {
		t.Error("PCM1802 + PCM5102 must drive MCLK: the ADC needs SCKI")
	}
}
