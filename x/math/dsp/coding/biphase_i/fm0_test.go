package biphase_i

import (
	"bytes"
	"testing"

	"github.com/itohio/EasyRobot/x/math/dsp/coding/biphase_m"
	"github.com/itohio/EasyRobot/x/math/dsp/coding/internal/codectest"
)

// TestEncodesFM0 pins what the type doc says: the level toggles at every bit boundary and a 0 adds a toggle in the middle
// of the bit; a 1 has none. Each bit is two chips (first half, second half), most significant bit first, starting
// from a low line.
func TestEncodesFM0(t *testing.T) {
	var out codectest.Sink
	for _, c := range []struct {
		in   byte
		want []byte
	}{
		{0xFF, []byte{0xCC, 0xCC}}, // 11 00 11 00 11 00 11 00: toggle at every boundary, nothing mid-bit
		{0x00, []byte{0xAA, 0xAA}}, // 10 10 10 10 ...: a toggle at the boundary and one mid-bit for every 0
		{0x80, []byte{0xD5, 0x55}}, // 11 then seven 0s: 01 01 01 01 01 01 01
	} {
		if got := codectest.Run(NewEncoder(), []byte{c.in}, 0, &out); !bytes.Equal(got, c.want) {
			t.Errorf("%#02x encoded to %#x, want %#x", c.in, got, c.want)
		}
	}
}

// TestEncodesFM0OnAnyByte checks the rule itself on every byte: between bits the level changes, inside a bit it changes
// exactly when the bit is 0.
func TestEncodesFM0OnAnyByte(t *testing.T) {
	var out codectest.Sink
	enc := NewEncoder()
	level := false // the line before the first bit
	for b := 0; b < 256; b++ {
		got := codectest.Run(enc, []byte{byte(b)}, 0, &out) // the encoder keeps the line level between calls
		for bit := 0; bit < 8; bit++ {
			first := got[bit/4]>>(7-2*(bit%4))&1 == 1
			second := got[bit/4]>>(6-2*(bit%4))&1 == 1
			if first == level {
				t.Fatalf("byte %#x bit %d: no toggle at the bit boundary", b, bit)
			}
			if mid := first != second; mid != (byte(b)>>(7-bit)&1 == 0) {
				t.Fatalf("byte %#x bit %d: mid-bit toggle %v for a %d", b, bit, mid, byte(b)>>(7-bit)&1)
			}
			level = second
		}
	}
}

// TestSameAsBiphaseM pins the sentence in the docs of both packages that they currently produce identical output; if one
// changes, this fails and the docs of both must change with it.
func TestSameAsBiphaseM(t *testing.T) {
	var a, b codectest.Sink
	frame := codectest.Frame(256)
	if !bytes.Equal(codectest.Run(NewEncoder(), frame, 0, &a), codectest.Run(biphase_m.NewEncoder(), frame, 0, &b)) {
		t.Error("biphase_i and biphase_m encode a frame differently")
	}
	coded := append([]byte(nil), a.B...)
	if !bytes.Equal(codectest.Run(NewDecoder(), coded, 0, &a), codectest.Run(biphase_m.NewDecoder(), coded, 0, &b)) {
		t.Error("biphase_i and biphase_m decode a frame differently")
	}
}
