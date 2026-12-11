// Package uc8179 is the device of the UC8179 e-paper controller on the
// CrowPanel 4.2" glass (400×300, one bit a plane, two planes, SPI). This file
// is its four-grey drive: the parameters of a drive and the five tables that
// carry it to the controller. It imports nothing outside the standard library.
package uc8179

import "errors"

// GreyDrive is the drive of a four-grey refresh in the ladder's own parameters:
// the refresh plays N controller frames in all, and each grey pair drives toward
// black for D frames then holds (GND) for the rest: the WB pair (light grey) D1
// frames, BW (dark grey) D2, BB (black) D3, WW none. N runs 1 to 63 (the 6-bit
// frame field of a phase byte) and each D from 0 to N.
type GreyDrive struct{ N, D1, D2, D3 int }

// DefaultGreyDrive is the ladder's setting for the Earthrise: N = 24 frames,
// which takes 163 + 19.8 N = 638 ms, measured (esp32cam). Levels read off the
// glass, normalised with white at about 1.10, by frames of drive d:
//
//	table          d=1   2     3     4     6     12    24    30
//	23 WB (light)  0.79  0.51        0.23  0.16              0.07
//	22 BW (dark)         0.55        0.30                    0.15
//	24 BB (black)  0.76        0.29        0.11  0.08  0.03  0.03
//
// Light is 0.79 (D1 = 1, measured), dark about 0.42 (D2 = 3, interpolated
// between d = 2 and d = 4 on table 22) and black 0.03 (D3 = 24, measured): gaps
// of about 0.31, 0.37 and 0.39. If the picture shows the dark too close to the
// light, the fallback is D2 = 4 (0.30, measured).
var DefaultGreyDrive = GreyDrive{N: 24, D1: 1, D2: 3, D3: 24}

// ErrGreyDrive means a GreyDrive is out of range.
var ErrGreyDrive = errors.New("uc8179: grey drive out of range")

// GreyPair is the one table that maps a grey level to the pair of plane bits the
// controller sees: {the bit in the plane written to 0x10 (old), the bit in the
// plane written to 0x13 (new)}, 1 = white in a plane (as in the 1-bit frames).
// The level is 0 white, 1 light grey, 2 dark grey, 3 black. The pair picks the
// controller's table: (1,1) WW, (1,0) WB, (0,1) BW, (0,0) BB, and the grey order
// white < WB < BW < black is the one the ladder's photographs confirmed; if a
// glass reorders them, this table is the only line that changes (then go
// generate in drivers/panel/demo). The planes follow the 1-bit frames'
// convention, 1 for white; the PANEL-GRAY-3 ladder table writes its pairs with
// 0 for white, so its (0,1) WB is (1,0) here.
var GreyPair = [4][2]byte{
	{1, 1}, // 0 white: WW
	{1, 0}, // 1 light grey: WB
	{0, 1}, // 2 dark grey: BW
	{0, 0}, // 3 black: BB
}

// GreyTables builds the five tables of a four-grey refresh, 0x20 to 0x24 (VCOM,
// WW, BW, WB, BB), in the shipped form (see tables.go): one 6-byte group each.
// Byte 0 is the header 0x01 (any other makes the chip read groups whose counts
// are about 100 frames each); bytes 1 to 4 are up to four phase bytes (level in
// bits 7-6, 01 VDH, 00 GND; frames in bits 5-0); byte 5 is the number of times
// the group repeats, 1 here and never 0, which ends the table early. All five play N frames: they run in lockstep
// on one refresh, so none may be shorter, and the GND phase pads the drives.
// VCOM and WW are `01 N 00 00 00 01` (no drive); each other table is
// `01 (0x40|D) (N-D) 00 00 01` for its D, and a D of 0 is `01 N 00 00 00 01`. The
// rest of each 42 bytes is zero. A D of 64 or more would carry into the level
// bits and be another level, so N and D stop at 63. Refresh time is
// 163 + 19.8 N ms (measured).
func GreyTables(d GreyDrive) (t [5][42]byte, err error) {
	if d.N < 1 || d.N > 63 {
		return t, ErrGreyDrive
	}
	for _, v := range [3]int{d.D1, d.D2, d.D3} {
		if v < 0 || v > d.N {
			return t, ErrGreyDrive
		}
	}
	idle := [42]byte{0x01, byte(d.N), 0, 0, 0, 1}
	drive := func(v int) [42]byte {
		if v == 0 {
			return idle
		}
		return [42]byte{0x01, 0x40 | byte(v), byte(d.N - v), 0, 0, 1}
	}
	t[0] = idle        // 0x20 VCOM
	t[1] = idle        // 0x21 WW
	t[2] = drive(d.D2) // 0x22 BW
	t[3] = drive(d.D1) // 0x23 WB
	t[4] = drive(d.D3) // 0x24 BB
	return t, nil
}
