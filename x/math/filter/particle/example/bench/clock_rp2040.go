//go:build rp2040

package main

import "machine"

// cpuHz is the core clock, read from the runtime.
var cpuHz = machine.CPUFrequency()

// cpuNote says where cpuHz came from.
const cpuNote = "(read)"
