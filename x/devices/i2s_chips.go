package devices

import "fmt"

// I2SRole tells whether a converter chip is an ADC or a DAC.
type I2SRole uint8

const (
	I2SRoleADC I2SRole = iota
	I2SRoleDAC
)

func (r I2SRole) String() string {
	if r == I2SRoleADC {
		return "ADC"
	}
	return "DAC"
}

// I2SChip describes what the port needs to know about a converter chip. All
// of them speak I2S with 32-bit slots; only the clocking differs, so there is
// one port and a table of chips, not a driver per chip.
//
// The values come from memory of the data sheets, not from a check against
// them: read the sheet of the board in hand before wiring.
type I2SChip struct {
	Name string
	Role I2SRole
	// MCLKMultiple is the master clock the chip needs, in multiples of the
	// sample rate; 0 when it runs from BCK alone. The port can drive 256.
	MCLKMultiple uint16
	// MaxRate is the highest sample rate in Hz the chip accepts.
	MaxRate uint32
}

// Converter chips the port has wiring notes for.
var (
	// I2SPCM1808 is a 24-bit ADC. Slave mode: it takes BCK and LRCK from the
	// port and needs SCKI (MCLK) at 256, 384 or 512 fs.
	I2SPCM1808 = I2SChip{Name: "PCM1808", Role: I2SRoleADC, MCLKMultiple: 256, MaxRate: 96000}
	// I2SPCM1802 is a 24-bit ADC with a single-ended 3 Vp-p input. Slave mode
	// (MODE1:0 = 00): it takes BCK and LRCK from the port, detects SCKI at 256,
	// 384, 512 or 768 fs by itself, and runs 16 to 96 kHz. PCM1802 datasheet
	// SLES023D, §6.5, §7.3.3 and Table 9. The PCM1808 values fit it too; the
	// chip has its own entry because its pins and boards differ: it has an
	// FSYNC input, and it wants LRCK locked to SCKI (§7.4.2.3), which the
	// port's shared divider gives.
	I2SPCM1802 = I2SChip{Name: "PCM1802", Role: I2SRoleADC, MCLKMultiple: 256, MaxRate: 96000}
	// I2SPCM5102 is a 32-bit DAC that makes its own clock from BCK when its
	// SCK pin is tied to ground.
	I2SPCM5102 = I2SChip{Name: "PCM5102", Role: I2SRoleDAC, MCLKMultiple: 0, MaxRate: 384000}
	// I2SMAX98357A is a class-D amplifier with an I2S input; it needs no MCLK.
	// SD_MODE picks the channel: high plays the left word, high through a
	// resistor the right word, high through another the (left+right)/2 mix.
	// MAX98357A datasheet rev 7, SD_MODE and Shutdown Operation, Table 5.
	I2SMAX98357A = I2SChip{Name: "MAX98357A", Role: I2SRoleDAC, MCLKMultiple: 0, MaxRate: 96000}
	// I2SCS4344 is a 24-bit DAC that needs MCLK. It detects rates up to 192
	// kHz: CS4344 datasheet DS613F2, section 1 (features).
	I2SCS4344 = I2SChip{Name: "CS4344", Role: I2SRoleDAC, MCLKMultiple: 256, MaxRate: 192000}
)

// I2SNeedsMCLK reports whether any of the chips needs the port to drive MCLK.
func I2SNeedsMCLK(chips ...I2SChip) bool {
	for _, c := range chips {
		if c.MCLKMultiple != 0 {
			return true
		}
	}
	return false
}

// I2SCheckRate returns an error naming the first chip that cannot run at rate.
func I2SCheckRate(rate uint32, chips ...I2SChip) error {
	for _, c := range chips {
		if rate > c.MaxRate {
			return fmt.Errorf("i2s: %s %s runs up to %d Hz, not %d: %w", c.Name, c.Role, c.MaxRate, rate, ErrInvalidValue)
		}
	}
	return nil
}
