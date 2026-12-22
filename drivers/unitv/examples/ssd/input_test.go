package main

import (
	"math/rand/v2"
	"testing"
	"unsafe"
)

// planarFrame returns a rows×inputSide RGB888 planar frame (the R plane,
// then G, then B, as the DVP's AI output writes it) of random bytes, in a
// buffer whose first byte is at the given offset from a 4-byte boundary.
func planarFrame(r *rand.Rand, rows, offset int) []byte {
	n := inputChannels * inputSide * rows
	backing := make([]uint32, (n+offset)/4+2)
	b := unsafe.Slice((*byte)(unsafe.Pointer(&backing[0])), 4*len(backing))
	f := b[offset : offset+n]
	for i := range f {
		f[i] = byte(r.Uint32())
	}
	return f
}

// referencePrep is the plain statement of the layout: the detector wants
// rows of inputSide pixels, each pixel its R, G, B as int8 (the uint8 value
// − 128), and the rows below the camera's rows filled with the pad.
func referencePrep(src []byte, rows int) []int8 {
	out := make([]int8, inputSide*inputSide*inputChannels)
	plane := inputSide * rows
	for y := range inputSide {
		for x := range inputSide {
			for c := range inputChannels {
				v := int8(padPixel - 128)
				if y < rows {
					v = int8(int(src[c*plane+y*inputSide+x]) - 128)
				}
				out[(y*inputSide+x)*inputChannels+c] = v
			}
		}
	}
	return out
}

// The input must be what the straightforward loops give, for the full
// 256-row frame and for letterboxed ones (down to one row), whatever the
// alignment of the camera buffer, and whatever the destination held before.
func TestPrepPlanarMatchesTheReference(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for _, rows := range []int{256, 255, 192, 100, 4, 1} {
		for _, offset := range []int{0, 1, 2, 3} {
			src := planarFrame(r, rows, offset)
			dst := make([]int8, inputSide*inputSide*inputChannels)
			for i := range dst {
				dst[i] = 0x55 // an earlier frame's bytes must not survive
			}
			if err := prepPlanar(dst, src, rows); err != nil {
				t.Fatalf("rows %d offset %d: %v", rows, offset, err)
			}
			want := referencePrep(src, rows)
			for i := range want {
				if dst[i] != want[i] {
					t.Fatalf("rows %d offset %d: byte %d (pixel %d, channel %d, row %d) = %d, want %d",
						rows, offset, i, i/inputChannels, i%inputChannels, i/inputChannels/inputSide, dst[i], want[i])
				}
			}
		}
	}
}

// A mid-grey frame is the detector's zero (the model's input is
// (pixel − 128) / 128), and the pad must be that same grey, so the
// letterbox bars look like a grey image to the network.
func TestPadIsTheModelsZero(t *testing.T) {
	const rows = 192
	src := make([]byte, inputChannels*inputSide*rows)
	for i := range src {
		src[i] = 128
	}
	dst := make([]int8, inputSide*inputSide*inputChannels)
	for i := range dst {
		dst[i] = 7
	}
	if err := prepPlanar(dst, src, rows); err != nil {
		t.Fatal(err)
	}
	for i, v := range dst {
		if v != 0 {
			t.Fatalf("byte %d = %d: a grey frame and its pad should both be 0", i, v)
		}
	}
}

// The three planes go to the three channels of one pixel, not mixed up:
// R=255, G=0, B=1 at the first pixel is 127, -128, -127.
func TestPrepPlanarChannelOrder(t *testing.T) {
	const rows = 256
	src := make([]byte, inputChannels*inputSide*rows)
	plane := inputSide * rows
	src[0], src[plane], src[2*plane] = 255, 0, 1
	dst := make([]int8, inputSide*inputSide*inputChannels)
	if err := prepPlanar(dst, src, rows); err != nil {
		t.Fatal(err)
	}
	if dst[0] != 127 || dst[1] != -128 || dst[2] != -127 {
		t.Errorf("first pixel = %d %d %d, want 127 -128 -127", dst[0], dst[1], dst[2])
	}
	if dst[3] != -128 || dst[4] != -128 || dst[5] != -128 {
		t.Errorf("second pixel = %d %d %d, want black (-128) in all channels", dst[3], dst[4], dst[5])
	}
}

// A frame that does not fit is refused and the destination is left alone.
func TestPrepPlanarRefusesWhatDoesNotFit(t *testing.T) {
	full := make([]int8, inputSide*inputSide*inputChannels)
	frame := func(rows int) []byte { return make([]byte, inputChannels*inputSide*rows) }
	for _, c := range []struct {
		name string
		dst  []int8
		src  []byte
		rows int
	}{
		{"no rows", full, frame(0), 0},
		{"more rows than the input", full, frame(257), 257},
		{"negative rows", full, frame(1), -1},
		{"short frame", full, frame(192)[:100], 192},
		{"long frame", full, append(frame(192), 0), 192},
		{"short destination", full[:len(full)-1], frame(256), 256},
	} {
		for i := range c.dst {
			c.dst[i] = 9
		}
		if err := prepPlanar(c.dst, c.src, c.rows); err != errFrame {
			t.Errorf("%s: err %v, want errFrame", c.name, err)
		}
		for _, v := range c.dst {
			if v != 9 {
				t.Errorf("%s: the destination was written", c.name)
				break
			}
		}
	}
}

func TestPrepPlanarAllocatesNothing(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	src := planarFrame(r, 192, 0)
	dst := make([]int8, inputSide*inputSide*inputChannels)
	if n := testing.AllocsPerRun(5, func() { prepPlanar(dst, src, 192) }); n != 0 {
		t.Errorf("%v allocations per frame", n)
	}
}

// The constant here is a copy of the one the host side (gen.go) uses to
// build the model; the board build has only this one.
func TestInputSideIsTheModels(t *testing.T) {
	if inputSide != inputSize {
		t.Errorf("inputSide %d, but the model is built for %d", inputSide, inputSize)
	}
}
