package esp32i2s_test

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices/esp32i2s"
	"github.com/itohio/EasyRobot/x/devices/i2s"
)

// On the ESP the divider of the 160 MHz source is fractional, so most rates come out exact and the choice of Config.MaxErrorPPM matters only for
// the ones that do not: 48 kHz is exact, 48,828 Hz (the rate the RP2040 pedal drivers run at) is 2.56 ppm fast.
func ExampleCheck_precise() {
	for _, rate := range []uint32{48000, 48828} {
		hz, err := esp32i2s.Check(rate, i2s.MaxErrorExact)
		fmt.Printf("MaxErrorExact, %d Hz: refused: %v (the divider makes %.4f Hz)\n", rate, err != nil, hz)
	}
	// Output:
	// MaxErrorExact, 48000 Hz: refused: false (the divider makes 48000.0000 Hz)
	// MaxErrorExact, 48828 Hz: refused: true (the divider makes 48828.1250 Hz)
}

func ExampleCheck_approximate() {
	for _, rate := range []uint32{48000, 48828} {
		hz, err := esp32i2s.Check(rate, i2s.MaxErrorAudio)
		fmt.Printf("MaxErrorAudio, %d Hz: refused: %v, %.4f Hz, %+.2f ppm\n", rate, err != nil, hz, esp32i2s.ErrorPPM(rate, hz))
	}
	// Output:
	// MaxErrorAudio, 48000 Hz: refused: false, 48000.0000 Hz, +0.00 ppm
	// MaxErrorAudio, 48828 Hz: refused: false, 48828.1250 Hz, +2.56 ppm
}
