// The white-balance gain registers and their 0x40 = unity scale follow OpenMV's ov2640.c (https://github.com/openmv/openmv; espressif/esp32-camera v2.1.9 ships the file with this header: "This file is part of the OpenMV project ... licensed under the MIT license"). The MIT licence text:
//
// Copyright (c) 2013/2014 Ibrahim Abdelkader <i.abdalkader@gmail.com>
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

package ov2640

import (
	"errors"

	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
)

// Control registers (OV2640 datasheet register names; WB gain registers and
// their 0x40 = unity scale as used by OpenMV's ov2640.c).
const (
	gain  = 0x00 // sensor bank: AGC gain
	aecLo = 0x04 // sensor bank REG04 bits 1:0 = AEC[1:0]
	aec   = 0x10 // sensor bank AEC[9:2]
	reg45 = 0x45 // sensor bank bits 5:0 = AEC[15:10]

	com8AEC = 0x01
	com8AGC = 0x04
	ctrl1WB = 0x08 // DSP bank CTRL1: AWB enable

	wbR, wbG, wbB = 0xCC, 0xCD, 0xCE // DSP bank manual WB gains
	wbUnity       = 0x40
)

// ErrNoLineTime means the line period of the current mode is unknown
// (Options.LineNS is 0, or the sensor runs in a mode LineNS does not
// describe: SVGA, UXGA or JPEG), so exposure cannot be converted between µs
// and line periods.
var ErrNoLineTime = errors.New("ov2640: line period unknown for this mode (Options.LineNS)")

// LineNS estimates the line period for one clock setup only: the K210
// backend's raw (non-JPEG) CIF mode, CLKRC 2× ÷4 (Options ClockDouble true,
// ClockDiv 3) with DVP PCLK auto, at XCLK xclkHz. It ignores Options and
// is wrong for other setups, e.g. the JPEG path (CLKRC 0) or another
// host's clocking. The init tables' banding value BD50 = 0xCA says 202
// line periods per 10 ms at the 24 MHz XCLK they were tuned for; line time
// scales with 1/XCLK. Inferred, not measured: the C1 run suggests it is ~2×
// too short (frame period 32.8 ms at a 335-line clamp).
func LineNS(xclkHz uint32) uint32 {
	if xclkHz == 0 {
		return 0
	}
	return uint32(uint64(10_000_000) * 24_000_000 / (202 * uint64(xclkHz)))
}

func (s *Sensor) read(bank, r uint8) (uint8, error) {
	if err := s.Bus.WriteReg8(Addr, bankSel, bank); err != nil {
		return 0, err
	}
	return s.Bus.ReadReg8(Addr, r)
}

// encodeGain returns the GAIN register value for g: bits 7:4 are four ×2
// stages (set from bit 4 up), bits 3:0 add (1 + n/16). A fraction that
// rounds up to 2 moves to the next ×2 stage instead of being clamped down.
func encodeGain(g float32) uint8 {
	if !(g >= 1) {
		g = 1
	}
	var stages uint8
	for g >= 2 && stages < 4 {
		g /= 2
		stages++
	}
	n := int((g-1)*16 + 0.5)
	if n > 15 {
		if stages < 4 {
			stages, n = stages+1, 0
		} else {
			n = 15
		}
	}
	return uint8(1<<stages-1)<<4 | uint8(n)
}

func decodeGain(v uint8) float32 {
	g := 1 + float32(v&0x0F)/16
	for bit := uint8(0x10); bit != 0; bit <<= 1 {
		if v&bit != 0 {
			g *= 2
		}
	}
	return g
}

// SetControls applies c. Manual exposure needs Options.LineNS and a raw CIF
// mode (the setup LineNS describes), else
// ErrNoLineTime. It does not allocate.
func (s *Sensor) SetControls(c sensor.Controls) error {
	com8v, err := s.read(bankSensor, com8)
	if err != nil {
		return err
	}
	com8v &^= com8AEC | com8AGC
	if c.AutoExposure {
		com8v |= com8AEC
	}
	if c.AutoGain {
		com8v |= com8AGC
	}
	// A fixed array filled in place (no closure, no append): on TinyGo
	// anything else makes regs escape to the heap.
	var regs [13]reg // the most this function writes
	regs[0], regs[1] = reg{bankSel, bankSensor}, reg{com8, com8v}
	n := 2
	if !c.AutoExposure {
		if s.Opts.LineNS == 0 || s.noLineTime {
			return ErrNoLineTime
		}
		lines := (uint64(c.ExposureUS)*1000 + uint64(s.Opts.LineNS)/2) / uint64(s.Opts.LineNS)
		lines = min(max(lines, 1), 0xFFFF)
		lo, err := s.read(bankSensor, aecLo)
		if err != nil {
			return err
		}
		hi, err := s.read(bankSensor, reg45)
		if err != nil {
			return err
		}
		regs[n] = reg{bankSel, bankSensor}
		regs[n+1] = reg{aecLo, lo&^0x03 | uint8(lines&0x03)}
		regs[n+2] = reg{aec, uint8(lines >> 2)}
		regs[n+3] = reg{reg45, hi&^0x3F | uint8(lines>>10)&0x3F}
		n += 4
	}
	if !c.AutoGain {
		regs[n], regs[n+1] = reg{bankSel, bankSensor}, reg{gain, encodeGain(c.Gain)}
		n += 2
	}
	ctrl1v, err := s.read(bankDSP, ctrl1)
	if err != nil {
		return err
	}
	ctrl1v &^= ctrl1WB
	if c.AutoWB {
		ctrl1v |= ctrl1WB
	}
	regs[n], regs[n+1] = reg{bankSel, bankDSP}, reg{ctrl1, ctrl1v}
	n += 2
	if !c.AutoWB {
		regs[n] = reg{wbR, wbReg(c.WB[0])}
		regs[n+1] = reg{wbG, wbReg(c.WB[1])}
		regs[n+2] = reg{wbB, wbReg(c.WB[2])}
		n += 3
	}
	return s.write(regs[:n])
}

// wbReg converts a white-balance gain (1 = unity) to its register value,
// clamped to 0..255 (negative and NaN gains give 0).
func wbReg(g float32) uint8 {
	v := g*wbUnity + 0.5
	if !(v > 0) {
		return 0
	}
	if v > 255 {
		return 255
	}
	return uint8(v)
}

// ReadControls reads the current settings, including the values the auto
// loops chose. ExposureUS is 0 when the line period of the current mode is
// unknown (see ErrNoLineTime).
func (s *Sensor) ReadControls() (sensor.Controls, error) {
	var c sensor.Controls
	var v [8]uint8
	for i, r := range []struct{ bank, reg uint8 }{
		{bankSensor, com8}, {bankSensor, aecLo}, {bankSensor, aec}, {bankSensor, reg45},
		{bankSensor, gain}, {bankDSP, ctrl1}, {bankDSP, wbR}, {bankDSP, wbG},
	} {
		x, err := s.read(r.bank, r.reg)
		if err != nil {
			return c, err
		}
		v[i] = x
	}
	b, err := s.read(bankDSP, wbB)
	if err != nil {
		return c, err
	}
	c.AutoExposure = v[0]&com8AEC != 0
	c.AutoGain = v[0]&com8AGC != 0
	lines := uint32(v[1]&0x03) | uint32(v[2])<<2 | uint32(v[3]&0x3F)<<10
	if !s.noLineTime {
		c.ExposureUS = uint32(uint64(lines) * uint64(s.Opts.LineNS) / 1000)
	}
	c.Gain = decodeGain(v[4])
	c.AutoWB = v[5]&ctrl1WB != 0
	c.WB = [3]float32{float32(v[6]) / wbUnity, float32(v[7]) / wbUnity, float32(b) / wbUnity}
	return c, nil
}
