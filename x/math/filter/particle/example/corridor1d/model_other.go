//go:build !rp2040

package main

import "github.com/itohio/EasyRobot/x/math/filter/particle"

// model is WeightGaussian everywhere else (the ESP32-S3, the host, the Pi): exact, and exp is cheap enough there.
const model = particle.WeightGaussian
