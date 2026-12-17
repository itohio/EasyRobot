//go:build rp2040

package main

import "github.com/itohio/EasyRobot/x/math/filter/particle"

// model is WeightBell on the RP2040: the Cortex-M0+ has no FPU, and exp is about half of a Gaussian particle's cost there.
const model = particle.WeightBell
