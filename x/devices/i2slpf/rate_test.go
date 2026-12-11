package i2slpf

import "github.com/itohio/EasyRobot/x/devices/i2s"

// testFS is the frame rate the filters are designed for in these tests: what the image's clock (i2s.RowD, 196.8 MHz / 8) really makes,
// 48,046.875 Hz, not the 48 kHz asked of it. The firmware designs the bank from port.SampleRate(), which is the same number.
var testFS = i2s.RowD.FSHz()
