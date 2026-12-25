package as734x

import "time"

// DefaultAddress is the default I2C address for AS734x devices
const DefaultAddress = 0x39

// Variant represents the AS734x device variant.
type Variant uint8

const (
	// VariantUnknown is the zero Variant: no AS7341 or AS7343 was detected (Configure has not run, or detectVariant
	// failed).
	VariantUnknown Variant = iota
	// VariantAS7341 is the AS7341 spectral sensor; it accepts Gain up to Gain512x.
	VariantAS7341
	// VariantAS7343 is the AS7343 spectral sensor; it accepts Gain up to Gain2048x.
	VariantAS7343
)

// String returns "AS7341" or "AS7343", and "UNKNOWN" for VariantUnknown and any other value.
func (v Variant) String() string {
	switch v {
	case VariantAS7341:
		return "AS7341"
	case VariantAS7343:
		return "AS7343"
	default:
		return "UNKNOWN"
	}
}

// Gain represents the gain setting for the device.
type Gain uint8

const (
	// Gain0p5x is the 0.5x gain setting, register value 0.
	Gain0p5x Gain = iota
	// Gain1x is the 1x gain setting, register value 1.
	Gain1x
	// Gain2x is the 2x gain setting, register value 2.
	Gain2x
	// Gain4x is the 4x gain setting, register value 3.
	Gain4x
	// Gain8x is the 8x gain setting, register value 4.
	Gain8x
	// Gain16x is the 16x gain setting, register value 5; DefaultConfig uses it.
	Gain16x
	// Gain32x is the 32x gain setting, register value 6.
	Gain32x
	// Gain64x is the 64x gain setting, register value 7.
	Gain64x
	// Gain128x is the 128x gain setting, register value 8.
	Gain128x
	// Gain256x is the 256x gain setting, register value 9.
	Gain256x
	// Gain512x is the 512x gain setting, register value 10; the highest the AS7341 accepts.
	Gain512x
	// Gain1024x is the 1024x gain setting, register value 11; the AS7343 accepts it, the AS7341 refuses it.
	Gain1024x
	// Gain2048x is the 2048x gain setting, register value 12; the highest the AS7343 accepts, refused by the AS7341.
	Gain2048x
)

// Multiplier returns the gain multiplier as a float32.
func (g Gain) Multiplier() float32 {
	switch g {
	case Gain0p5x:
		return 0.5
	case Gain1x:
		return 1
	case Gain2x:
		return 2
	case Gain4x:
		return 4
	case Gain8x:
		return 8
	case Gain16x:
		return 16
	case Gain32x:
		return 32
	case Gain64x:
		return 64
	case Gain128x:
		return 128
	case Gain256x:
		return 256
	case Gain512x:
		return 512
	case Gain1024x:
		return 1024
	case Gain2048x:
		return 2048
	default:
		return 1
	}
}

// Config holds the configuration for the AS734x device.
type Config struct {
	Address       uint8
	Gain          Gain
	ATime         uint8
	AStep         uint16
	FlickerEnable bool
}

// DefaultConfig returns a default configuration.
func DefaultConfig() Config {
	return Config{
		Address:       DefaultAddress,
		Gain:          Gain16x,
		ATime:         29,
		AStep:         599,
		FlickerEnable: true,
	}
}

// Flicker contains flicker detection data.
type Flicker struct {
	Frequency uint16
	Valid     bool
	Saturated bool
	Raw       uint8
}

// RawMeasurement contains a raw spectral measurement.
type RawMeasurement struct {
	Timestamp     time.Time
	Variant       Variant
	Channels      []uint16
	IntegrationUs uint32
	Gain          Gain
	Flicker       Flicker
	Saturated     bool
}

