package buffer

import (
	"bytes"
	"io"
	"testing"
)

// Every Writer[byte] counts what Write returns in elements (bytes): Bits and BitRing pack BitsLength() bits per element, and
// their n is the number of elements taken, not of bits.
func TestWriteCountsElements(t *testing.T) {
	type buf interface {
		Writer[byte]
		Reader[byte]
	}
	newBits := func(bitLength int) func(t *testing.T) (buf, int) {
		return func(t *testing.T) (buf, int) {
			b, err := NewBits(bitLength)
			if err != nil {
				t.Fatal(err)
			}
			return b, 1 << 30 // grows: takes everything
		}
	}
	newBitRing := func(bitLength, capacity int) func(t *testing.T) (buf, int) {
		return func(t *testing.T) (buf, int) {
			r, err := NewBitRing(bitLength, capacity)
			if err != nil {
				t.Fatal(err)
			}
			return r, capacity
		}
	}
	newValues := func(t *testing.T) (buf, int) { return New(make([]byte, 0, 8)), 1 << 30 }
	for _, tc := range []struct {
		name string
		mk   func(t *testing.T) (buf, int)
	}{
		{"Values", newValues},
		{"Bits 1 bit", newBits(1)},
		{"Bits 4 bits", newBits(4)},
		{"Bits 8 bits", newBits(8)},
		{"BitRing 3 bits", newBitRing(3, 6)},
		{"BitRing 4 bits", newBitRing(4, 5)},
		{"BitRing 8 bits", newBitRing(8, 5)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b, room := tc.mk(t)
			in := []byte{1, 0, 1, 1, 0, 1, 1, 0, 1}
			want := min(len(in), room)

			n, err := b.Write(in)
			if n != want {
				t.Fatalf("Write of %d elements with room for %d returned n = %d, want %d", len(in), room, n, want)
			}
			if want < len(in) && err != io.ErrShortWrite {
				t.Fatalf("short write err = %v, want io.ErrShortWrite", err)
			}
			if want == len(in) && err != nil {
				t.Fatalf("whole write err = %v", err)
			}

			if s, ok := b.(interface{ SetPosition(int) error }); ok {
				s.SetPosition(0) // Bits reads from the position its Write left behind
			}
			out := make([]byte, n)
			if _, err := b.Read(out); err != nil && err != io.EOF {
				t.Fatal(err)
			}
			if !bytes.Equal(out, in[:n]) {
				t.Fatalf("read back %v, wrote %v", out, in[:n])
			}
		})
	}
}
