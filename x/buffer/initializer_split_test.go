package buffer

import "testing"

// A consumer that only empties a buffer asks for a Resetter, one that only sizes it for a Resizer; Initializer is both
// and Cap.
var (
	_ Resetter    = (*Values[byte])(nil)
	_ Resetter    = (*Ring[byte])(nil)
	_ Resetter    = (*Bits)(nil)
	_ Resetter    = (*BitRing)(nil)
	_ Resizer     = (*Values[byte])(nil)
	_ Resizer     = (*Ring[byte])(nil)
	_ Resizer     = (*Bits)(nil)
	_ Resizer     = (*BitRing)(nil)
	_ Initializer = (*Values[byte])(nil)
)

// Reset through the Resetter alone empties every buffer kind.
func TestResetterEmpties(t *testing.T) {
	v := New([]byte{1, 2, 3})
	r := NewRing(make([]byte, 4))
	r.Write([]byte{1, 2})
	br, err := NewBitRing(4, 4)
	if err != nil {
		t.Fatal(err)
	}
	br.Write([]byte{1, 2})
	for name, c := range map[string]interface {
		Resetter
		Len() int
	}{"Values": v, "Ring": r, "BitRing": br} {
		var rs Resetter = c
		rs.Reset()
		if c.Len() != 0 {
			t.Errorf("%s: Len after Reset = %d, want 0", name, c.Len())
		}
	}
}
