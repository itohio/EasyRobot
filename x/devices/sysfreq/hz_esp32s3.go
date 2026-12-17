//go:build esp32s3

package sysfreq

import "machine"

// Hz is the S3's CPU clock now, read from the clock registers by TinyGo (machine.GetCPUFrequency, machine_esp32s3.go:21-40): 80, 160 or 240 MHz on
// the PLL, or the crystal or internal oscillator's. It writes nothing; x/devices/sysclock sets it.
func Hz() (uint32, error) { return machine.GetCPUFrequency() }
