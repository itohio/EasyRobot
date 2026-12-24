// Rate is TinyGo's arithmetic: the divider search of setClock in src/machine/machine_esp32xx_i2s.go of TinyGo (https://github.com/tinygo-org/tinygo, BSD 3-Clause; the file has no copyright line of its own, the repository's LICENSE gives the line below). The licence of TinyGo, as its LICENSE gives it (the parts about the Go standard library and LLVM do not apply to this file):
//
// Copyright (c) 2018-2026 The TinyGo Authors. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
//    * Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//    * Redistributions in binary form must reproduce the above
// copyright notice, this list of conditions and the following disclaimer
// in the documentation and/or other materials provided with the
// distribution.
//    * Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

// The fractional divider search follows components/hal/i2s_hal.c of ESP-IDF v5.3.1 (the fractional search; https://github.com/espressif/esp-idf; upstream header: SPDX-FileCopyrightText 2020-2023 Espressif Systems (Shanghai) CO LTD, SPDX-License-Identifier Apache-2.0), through TinyGo's copy in machine_esp32xx_i2s.go, whose licence is:
//
// Copyright 2020-2023 Espressif Systems (Shanghai) CO LTD
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// The full text is in LICENSES/Apache-2.0.txt at the repository root.
//
// Changes: the search is re-expressed in Go for a host and checked against TinyGo's function (EasyRobot, 2026).

// Package esp32i2s is the ESP32 side of x/devices/i2s's Port: an I2S port over TinyGo's machine.I2S on the ESP32-S3 and ESP32-C6 (machine.I2S0:
// GDMA channel 0, a CPU interrupt and the clock enables are inside TinyGo, see Port). This file is the part that needs no chip: the rate
// TinyGo's I2S really makes, so the port can report it (TinyGo keeps only the rate asked for) and refuse one the user's precision does not allow.
package esp32i2s

import (
	"errors"
	"fmt"
)

// SourceHz is the clock TinyGo's I2S divides on the S3, C6 and C3: the 160 MHz PLL output (machine_esp32xx_i2s.go:85-86, i2sPLL160MClockFreq).
// TinyGo does not read it back, so a change of the PLL elsewhere is not seen here (TG-I2S-READ §3).
const SourceHz = 160_000_000

// The constants of TinyGo's search (machine_esp32xx_i2s.go:87-89): the master clock is 256 times the frame rate, the fraction's denominator is
// 1 to 511, and the integer part 2 to 255.
const (
	mclkMultiple = 256
	denMax       = 511
	integMax     = 255
)

// ErrRate is returned when no divider makes the rate asked for, or the one that does is further from it than the user allows.
var ErrRate = errors.New("esp32i2s: rate not available")

// Divider is the divider of the source clock that makes the master clock: Integ + Num/Den, with Den 1 (and Num 0) when it is whole.
type Divider struct {
	Integ, Num, Den uint32
}

// Rate is the divider TinyGo's setClock chooses for the frame rate req from the source clock srcHz, and the frame rate that divider makes:
// srcHz / (Integ + Num/Den) / 256. It is TinyGo's arithmetic (machine_esp32xx_i2s.go:244-275, the fractional search of ESP-IDF
// components/hal/i2s_hal.c, Apache-2.0, in TinyGo, BSD-3-Clause, Copyright The TinyGo Authors) up to the divider, without the register encoding
// that follows it (x:277-295), so it runs on any host; it is checked against TinyGo's own function for every integer rate from 8,000 to
// 192,000 Hz (ER-ESP-RATE-1). It fails with ErrRate when the integer part is outside 2 to 255 (TinyGo's ErrInvalidSampleFrequency), and where
// TinyGo itself would crash: for 167 rates in that range (48,082 Hz is one; 44,100 and 48,000 are not) its search picks a fraction equal to 1 and
// its register encoding divides by zero. Refusing those here keeps the port from reaching that panic.
func Rate(srcHz, req uint32) (Divider, float64, error) {
	if req == 0 || srcHz == 0 {
		return Divider{}, 0, errNoRate(req, srcHz)
	}
	mclk := uint64(req) * mclkMultiple
	integ := uint64(srcHz) / mclk
	rem := uint64(srcHz) % mclk
	denom, numer := uint64(1), uint64(0)
	if rem != 0 {
		if rem*2*denMax <= mclk*(2*denMax-1) {
			best := ^uint64(0)
			for a := uint64(2); a <= denMax; a++ {
				b := (a*rem*2 + mclk) / (2 * mclk)
				ma, mb := rem*a, mclk*b
				diff := ma - mb
				if mb > ma {
					diff = mb - ma
				}
				if diff < best {
					denom, numer, best = a, b, diff
				}
				if diff == 0 {
					break
				}
			}
		} else {
			integ++
		}
	}
	if integ < 2 || integ > integMax {
		return Divider{}, 0, errInteg(req, srcHz, integ)
	}
	if numer == denom {
		// the search chose a whole step (Num == Den): TinyGo's register encoding then takes z = Den - Num = 0 and divides by it
		// (machine_esp32xx_i2s.go:280-286), a runtime panic inside Configure; 167 of the rates from 8,000 to 192,000 Hz do it
		return Divider{}, 0, errWholeStep(req, integ, numer)
	}
	d := Divider{Integ: uint32(integ), Num: uint32(numer), Den: uint32(denom)}
	return d, float64(srcHz) * float64(d.Den) / (float64(d.Integ*d.Den+d.Num) * mclkMultiple), nil
}

// ErrorPPM is how far the rate got is from the rate req asked for, in parts per million (positive when it is faster).
func ErrorPPM(req uint32, got float64) float64 {
	return (got - float64(req)) / float64(req) * 1e6
}

// Check is Rate from SourceHz with the user's precision applied: it returns the rate TinyGo will make for req, or ErrRate when none can be made
// or it is further than maxErrPPM (i2s.Config.MaxErrorPPM, one of i2s's MaxError choices) from req. A rate exactly maxErrPPM off is accepted.
func Check(req, maxErrPPM uint32) (float64, error) {
	_, hz, err := Rate(SourceHz, req)
	if err != nil {
		return 0, err
	}
	if ppm := ErrorPPM(req, hz); ppm > float64(maxErrPPM) || -ppm > float64(maxErrPPM) {
		return hz, errTooFar(req, hz, ppm, maxErrPPM)
	}
	return hz, nil
}

// The errors are built in functions of their own: formatting boxes the numbers, and TinyGo then allocates the variables that feed it where they
// are declared, on the success path too (it showed in -print-allocs). Here only the failing call allocates.

func errNoRate(req, srcHz uint32) error {
	return fmt.Errorf("esp32i2s: %d Hz from a %d Hz source: %w", req, srcHz, ErrRate)
}

func errInteg(req, srcHz uint32, integ uint64) error {
	return fmt.Errorf("esp32i2s: %d Hz from a %d Hz source needs the integer part %d, the chip takes 2 to %d: %w", req, srcHz, integ, integMax, ErrRate)
}

func errWholeStep(req uint32, integ, whole uint64) error {
	return fmt.Errorf("esp32i2s: %d Hz makes the divider %d + %d/%d, which TinyGo's setClock divides by zero on: %w", req, integ, whole, whole, ErrRate)
}

func errTooFar(req uint32, hz, ppm float64, maxErrPPM uint32) error {
	return fmt.Errorf("esp32i2s: %d Hz comes out as %.4f Hz, %.2f ppm off, at most %d ppm allowed: %w", req, hz, ppm, maxErrPPM, ErrRate)
}
