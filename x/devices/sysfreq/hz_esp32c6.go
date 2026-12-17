//go:build esp32c6

package sysfreq

import "machine"

// Hz is the C6's CPU clock: TinyGo's constant 160 MHz (machine_esp32c6.go:23-27), not a register read, because TinyGo exposes none and the runtime
// sets the clock tree once at start-up (runtime_esp32c6.go:55-60). It writes nothing; x/devices/sysclock accepts only this value.
func Hz() (uint32, error) { return machine.CPUFrequency(), nil }
