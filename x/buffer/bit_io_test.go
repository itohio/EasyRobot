package buffer

import (
	"io"
	"testing"
)

// bitIO is the single-bit surface of Bits and BitRing: one signature per method.
type bitIO interface {
	WriteBit(bit bool) error
	ReadBit() (bool, error)
	Reset()
}

var (
	_ bitIO = (*Bits)(nil)
	_ bitIO = (*BitRing)(nil)
)

// A bit written is read back in order, and a read with no bit left is io.EOF, for both buffers.
func TestBitIO(t *testing.T) {
	newBits := func() bitIO {
		b, err := NewBits(1)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	newRing := func() bitIO {
		r, err := NewBitRing(1, 8)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	for _, tc := range []struct {
		name string
		mk   func() bitIO
	}{{"Bits", newBits}, {"BitRing", newRing}} {
		t.Run(tc.name, func(t *testing.T) {
			b := tc.mk()
			in := []bool{true, false, true, true, false}
			for i, bit := range in {
				if err := b.WriteBit(bit); err != nil {
					t.Fatalf("WriteBit %d: %v", i, err)
				}
			}
			if bits, ok := b.(*Bits); ok {
				bits.SetPosition(0) // Bits reads from the position its writes left behind
			}
			for i, want := range in {
				got, err := b.ReadBit()
				if err != nil || got != want {
					t.Fatalf("ReadBit %d = %v, %v, want %v, nil", i, got, err, want)
				}
			}
			if _, err := b.ReadBit(); err != io.EOF {
				t.Fatalf("ReadBit with no bit left: err = %v, want io.EOF", err)
			}
		})
	}
}
