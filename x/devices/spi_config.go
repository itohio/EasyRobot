//go:build !tinygo

package devices

// SPIMode represents SPI mode (clock polarity and phase).
type SPIMode uint8

const (
	// SPIMode0: CPOL=0, CPHA=0 (clock idle low, data sampled on rising edge)
	SPIMode0 SPIMode = 0
	// SPIMode1: CPOL=0, CPHA=1 (clock idle low, data sampled on falling edge)
	SPIMode1 SPIMode = 1
	// SPIMode2: CPOL=1, CPHA=0 (clock idle high, data sampled on falling edge)
	SPIMode2 SPIMode = 2
	// SPIMode3: CPOL=1, CPHA=1 (clock idle high, data sampled on rising edge)
	SPIMode3 SPIMode = 3
)

// SPIConfig holds SPI configuration for Raspberry Pi.
type SPIConfig struct {
	// SpeedHz is the SPI clock speed in Hz (default: 500000 = 500kHz)
	SpeedHz uint32
	// Mode is the SPI mode (default: SPIMode0)
	Mode SPIMode
	// BitsPerWord is the number of bits per word (default: 8)
	BitsPerWord uint8
}

// DefaultSPIConfig returns a default SPI configuration suitable for most devices.
func DefaultSPIConfig() SPIConfig {
	return SPIConfig{
		SpeedHz:     500000, // 500kHz
		Mode:        SPIMode0,
		BitsPerWord: 8,
	}
}
