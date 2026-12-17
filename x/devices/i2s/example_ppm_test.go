package i2s_test

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices/i2s"
)

// How precise a sample clock is, is the program's choice (Config.MaxErrorPPM), not a rule of the port. On the RP2040 the rate is the system clock
// over an integer divider, so the clock decides it: 48 kHz from 196.8 MHz (sysclock.MHz196_8) is divider 8 and 48,046.875 Hz, 976.6 ppm fast.
func ExampleConfig_Resolve_approximate() {
	cfg := i2s.DefaultConfig() // 48 kHz, MaxErrorAudio (2,000 ppm)
	clk, err := cfg.Resolve(196_800_000)
	fmt.Printf("MaxErrorAudio: %.3f Hz, %+.1f ppm, error %v\n", clk.FSHz(), (clk.FSHz()-48000)/48000*1e6, err)

	// the same clock, asked for the exact rate: refused, and the program says so rather than playing 976.6 ppm (1.7 cents) sharp
	cfg.MaxErrorPPM = i2s.MaxErrorExact
	_, err = cfg.Resolve(196_800_000)
	fmt.Println("MaxErrorExact: refused:", err != nil)

	// TinyGo's own 200 MHz clock is 17,252 ppm fast for 48 kHz: only the loosest choice takes it
	cfg.MaxErrorPPM = i2s.MaxErrorAudio
	_, err = cfg.Resolve(200_000_000)
	fmt.Println("MaxErrorAudio at 200 MHz: refused:", err != nil)
	cfg.MaxErrorPPM = i2s.MaxErrorLoose
	clk, _ = cfg.Resolve(200_000_000)
	fmt.Printf("MaxErrorLoose at 200 MHz: %.3f Hz\n", clk.FSHz())
	// Output:
	// MaxErrorAudio: 48046.875 Hz, +976.6 ppm, error <nil>
	// MaxErrorExact: refused: true
	// MaxErrorAudio at 200 MHz: refused: true
	// MaxErrorLoose at 200 MHz: 48828.125 Hz
}
