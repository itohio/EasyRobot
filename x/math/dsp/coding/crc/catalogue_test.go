package crc

import (
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/buffer"
)

// catalogueRef is the RevEng catalogue's definition of a parametrised CRC, bit by bit: the message is fed MSB first
// (LSB first when refin), the register is reversed at the end when refout.
// https://reveng.sourceforge.io/crc-catalogue/all.htm (Revision 1.21)
func catalogueRef(width uint, poly, init uint64, refin, refout bool, xorout uint64, data []byte) uint64 {
	top := uint64(1) << (width - 1)
	mask := top<<1 - 1
	reverse := func(v uint64, n uint) uint64 {
		var r uint64
		for i := uint(0); i < n; i++ {
			r = r<<1 | v>>i&1
		}
		return r
	}
	reg := init & mask
	for _, b := range data {
		v := uint64(b)
		if refin {
			v = reverse(v, 8)
		}
		for i := 7; i >= 0; i-- {
			in := v >> uint(i) & 1
			if (reg&top != 0) != (in != 0) {
				reg = reg<<1 ^ poly
			} else {
				reg <<= 1
			}
			reg &= mask
		}
	}
	if refout {
		reg = reverse(reg, width)
	}
	return (reg ^ xorout) & mask
}

type catalogueEntry struct {
	name          string
	width         uint
	poly, init    uint64
	refin, refout bool
	xorout, check uint64
	enc           func() *Encoder
	dec           func() *Decoder
}

// The three presets; each is named after the catalogue entry its doc comment names:
// CRC-8 poly 0x07 is CRC-8/SMBUS, "CRC-16 (CCITT)" with init 0xFFFF is CRC-16/IBM-3740 (CCITT-FALSE),
// "CRC-32 (IEEE 802.3)" is CRC-32/ISO-HDLC.
var presets = []catalogueEntry{
	{"CRC-8/SMBUS", 8, 0x07, 0x00, false, false, 0x00, 0xF4, NewEncoderCRC8, NewDecoderCRC8},
	{"CRC-16/IBM-3740", 16, 0x1021, 0xFFFF, false, false, 0x0000, 0x29B1, NewEncoderCRC16, NewDecoderCRC16},
	{"CRC-32/ISO-HDLC", 32, 0x04C11DB7, 0xFFFFFFFF, true, true, 0xFFFFFFFF, 0xCBF43926, NewEncoderCRC32, NewDecoderCRC32},
}

// encode returns the CRC the encoder appends (little-endian) as a number.
func encode(t *testing.T, e *Encoder, data []byte) uint64 {
	t.Helper()
	dst := buffer.New(make([]byte, 0, len(data)+8))
	n := e.Process(dst, buffer.New(data))
	out := dst.Items()
	w := e.Width() / 8
	if n != len(data)+w || len(out) != n {
		t.Fatalf("encoded %d bytes (len %d) for %d data bytes, want %d", n, len(out), len(data), len(data)+w)
	}
	var v uint64
	for i := w - 1; i >= 0; i-- {
		v = v<<8 | uint64(out[len(data)+i])
	}
	return v
}

func TestPresetsMatchTheCatalogueCheckValue(t *testing.T) {
	msg := []byte("123456789")
	for _, p := range presets {
		if got := catalogueRef(p.width, p.poly, p.init, p.refin, p.refout, p.xorout, msg); got != p.check {
			t.Fatalf("%s: the test's own reference gives %#x, the catalogue says %#x", p.name, got, p.check)
		}
		if got := encode(t, p.enc(), msg); got != p.check {
			t.Errorf("%s: Encoder CRC of \"123456789\" = %#x, catalogue check %#x", p.name, got, p.check)
		}
	}
}

// One byte, lengths on and around the encoder's 256-byte read chunk, and a long input: the encoder folds the chunks into
// one running CRC, which must equal the one-shot catalogue value.
func TestPresetsMatchTheCatalogueReference(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	for _, p := range presets {
		for _, n := range []int{1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 255, 256, 257, 511, 512, 513, 1000} {
			data := make([]byte, n)
			r.Read(data)
			want := catalogueRef(p.width, p.poly, p.init, p.refin, p.refout, p.xorout, data)
			if got := encode(t, p.enc(), data); got != want {
				t.Errorf("%s, %d bytes: Encoder CRC %#x, catalogue definition %#x", p.name, n, got, want)
			}
		}
	}
}

// The decoder accepts the catalogue's frame (data followed by the check value, little-endian) and refuses one flipped bit.
func TestPresetDecodersAcceptTheCatalogueFrame(t *testing.T) {
	msg := []byte("123456789")
	for _, p := range presets {
		frame := append([]byte(nil), msg...)
		for i := uint(0); i < p.width; i += 8 {
			frame = append(frame, byte(p.check>>i))
		}
		dst := buffer.New(make([]byte, 0, 32))
		if n := p.dec().Process(dst, buffer.New(frame)); n != len(msg) {
			t.Errorf("%s: decoder returned %d for the catalogue frame, want %d", p.name, n, len(msg))
		}
		frame[3] ^= 0x10
		dst = buffer.New(make([]byte, 0, 32))
		if n := p.dec().Process(dst, buffer.New(frame)); n != 0 {
			t.Errorf("%s: decoder returned %d for a frame with a flipped bit, want 0", p.name, n)
		}
	}
}

// The custom constructors against catalogue entries of both kinds; the check value is the CRC of "123456789" as the
// catalogue lists it (https://reveng.sourceforge.io/crc-catalogue/all.htm, Revision 1.21).
func TestCustomConstructorsMatchTheCatalogue(t *testing.T) {
	custom := []struct {
		name               string
		width              int
		poly, init, xorout uint32
		reflected          bool
		check              uint64
	}{
		{"CRC-8/MAXIM-DOW", 8, 0x31, 0x00, 0x00, true, 0xA1},
		{"CRC-16/XMODEM", 16, 0x1021, 0x0000, 0x0000, false, 0x31C3},
		{"CRC-16/KERMIT", 16, 0x1021, 0x0000, 0x0000, true, 0x2189},
		{"CRC-16/MODBUS", 16, 0x8005, 0xFFFF, 0x0000, true, 0x4B37},
		{"CRC-16/TMS37157", 16, 0x1021, 0x89EC, 0x0000, true, 0x26B1}, // asymmetric init: the register runs LSB first, so init is reversed
		{"CRC-32/BZIP2", 32, 0x04C11DB7, 0xFFFFFFFF, 0xFFFFFFFF, false, 0xFC891918},
		{"CRC-32/ISCSI", 32, 0x1EDC6F41, 0xFFFFFFFF, 0xFFFFFFFF, true, 0xE3069283},
	}
	msg := []byte("123456789")
	for _, c := range custom {
		var e *Encoder
		var d *Decoder
		if c.reflected {
			e, d = NewEncoderReflectedWith(c.poly, c.init, c.xorout, c.width), NewDecoderReflectedWith(c.poly, c.init, c.xorout, c.width)
		} else {
			e, d = NewEncoderWith(c.poly, c.init, c.xorout, c.width), NewDecoderWith(c.poly, c.init, c.xorout, c.width)
		}
		if got := encode(t, e, msg); got != c.check {
			t.Errorf("%s: CRC of \"123456789\" = %#x, catalogue check %#x", c.name, got, c.check)
		}
		frame := append([]byte(nil), msg...)
		for i := 0; i < c.width; i += 8 {
			frame = append(frame, byte(c.check>>uint(i)))
		}
		if n := d.Process(buffer.New(make([]byte, 0, 32)), buffer.New(frame)); n != len(msg) {
			t.Errorf("%s: decoder returned %d for the catalogue frame, want %d", c.name, n, len(msg))
		}
	}
}
