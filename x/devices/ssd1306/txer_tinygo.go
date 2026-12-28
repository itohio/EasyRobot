//go:build tinygo

package ssd1306

import "machine"

// A TinyGo program passes its machine.I2C to New as it is.
var _ txer = (*machine.I2C)(nil)
