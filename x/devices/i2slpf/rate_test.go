package i2slpf

import (
	"github.com/itohio/EasyRobot/x/devices/i2s"
	"github.com/itohio/EasyRobot/x/devices/sysclock"
)

// testFS is the frame rate the filters are designed for in these tests: what the image's clock (sysclock.MHz196_8, 196.8 MHz, divider 8)
// really makes, 48,046.875 Hz, not the 48 kHz asked of it. The firmware designs the bank from port.SampleRate(), which is the same number.
var testFS = func() float64 {
	c, err := i2s.DefaultConfig().Resolve(sysclock.MHz196_8.Hz)
	if err != nil {
		panic(err)
	}
	return c.FSHz()
}()
