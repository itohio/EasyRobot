package main

import (
	"errors"
	"unsafe"
)

// The detector's input is inputSide×inputSide pixels of inputChannels int8
// values each, row by row, R, G, B within a pixel: the uint8 pixel − 128, so
// that the model's (pixel − 128) / 128 is the value / 128.
const (
	// inputSide is the side of the square the detector runs on. It repeats
	// inputSize of gen.go (the host side that builds the model, absent from
	// the board build); a host test keeps the two equal.
	inputSide = 256
	// inputChannels is the colour channels of a pixel.
	inputChannels = 3
	// padPixel is the uint8 value the rows below a letterboxed camera image
	// are filled with: mid-grey, the one value the model reads as 0, so the
	// bars look to the network like a plain grey image and no edge appears
	// where they meet the picture.
	padPixel = 128
	// padValue is padPixel as the detector's int8 input.
	padValue = int8(padPixel - 128)
)

// errFrame reports a camera frame or destination that does not fit the
// detector input.
var errFrame = errors.New("ssd: the camera frame does not fit the detector input")

// prepPlanar writes the detector input to dst from one camera frame in the
// DVP's RGB888 planar output (the K210 camera device, sensor.RGB888Planar):
// the R plane, then the G plane, then the B plane, each rows lines of
// inputSide bytes. The sensor scales the picture to inputSide pixels wide
// and rows high, 1 ≤ rows ≤ inputSide: inputSide rows fill the input, fewer
// are letterboxed at the top with the pad (padPixel) below.
//
// dst is inputSide×inputSide×inputChannels long and src exactly
// inputChannels×inputSide×rows; anything else is errFrame and dst is left
// as it was. It allocates nothing. src is read four bytes at a time when it
// starts on a 4-byte boundary (the camera buffer does: the DVP needs 8),
// since the buffer is the camera's uncached alias, where every load is a
// bus transaction; otherwise a byte at a time, with the same result.
func prepPlanar(dst []int8, src []byte, rows int) error {
	if rows < 1 || rows > inputSide || len(dst) != inputSide*inputSide*inputChannels || len(src) != inputChannels*inputSide*rows {
		return errFrame
	}
	n := inputSide * rows // pixels of one plane
	r, g, b := src[:n], src[n:2*n], src[2*n:]
	if uintptr(unsafe.Pointer(&src[0]))&3 == 0 {
		planarWords(dst, r, g, b)
	} else {
		planarBytes(dst, r, g, b)
	}
	pad := dst[n*inputChannels:]
	for i := range pad {
		pad[i] = padValue
	}
	return nil
}

// planarBytes interleaves the planes one pixel at a time.
func planarBytes(dst []int8, r, g, b []byte) {
	for i := range r {
		dst[3*i] = int8(r[i] ^ 0x80)
		dst[3*i+1] = int8(g[i] ^ 0x80)
		dst[3*i+2] = int8(b[i] ^ 0x80)
	}
}

// planarWords interleaves the planes four pixels at a time from 32-bit
// loads; the planes start on 4-byte boundaries and are a multiple of 4
// bytes long (inputSide is).
func planarWords(dst []int8, r, g, b []byte) {
	n := len(r) / 4
	rw := unsafe.Slice((*uint32)(unsafe.Pointer(unsafe.SliceData(r))), n)
	gw := unsafe.Slice((*uint32)(unsafe.Pointer(unsafe.SliceData(g))), n)
	bw := unsafe.Slice((*uint32)(unsafe.Pointer(unsafe.SliceData(b))), n)
	o := 0
	for i := range n {
		rv, gv, bv := rw[i]^0x80808080, gw[i]^0x80808080, bw[i]^0x80808080
		for k := range 4 {
			sh := 8 * k
			dst[o] = int8(rv >> sh)
			dst[o+1] = int8(gv >> sh)
			dst[o+2] = int8(bv >> sh)
			o += 3
		}
	}
}
