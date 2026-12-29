package four5b

import (
	"crypto/sha256"
	"encoding/hex"
	"testing"

	"github.com/itohio/EasyRobot/x/buffer"
)

func decodeAll(d *Decoder, in []byte) []byte {
	out := buffer.New(make([]byte, 0, len(in)+16))
	d.Process(out, buffer.New(in))
	return append([]byte(nil), out.Items()...)
}

// The decoder skips invalid symbols as it did before Errors existed: the SHA-256 of its output for every pair of
// input bytes was taken from the code before the change.
func TestDecoderOutputIsUnchanged(t *testing.T) {
	pairs := make([]byte, 0, 2*65536)
	for a := 0; a < 256; a++ {
		for b := 0; b < 256; b++ {
			pairs = append(pairs, byte(a), byte(b))
		}
	}
	d := NewDecoder()
	got := decodeAll(d, pairs)
	sum := sha256.Sum256(got)
	if want := "333fdb0e2b6e9bb49622cc368db01f97768736c9515dccc53fc0588c2bfcaf0e"; hex.EncodeToString(sum[:]) != want || len(got) != 16384 {
		t.Errorf("decoded %d bytes, sha256 %x; want 16384 bytes, %s", len(got), sum, want)
	}
	// Every byte whose low 5 bits are not a data symbol is one invalid symbol, in both halves of each pair.
	var invalid int
	for _, b := range pairs {
		if decodeTable[b&0x1F] == 0xFF {
			invalid++
		}
	}
	if d.Errors() != invalid || invalid != 65536 {
		t.Errorf("Errors() = %d, want %d (the invalid symbols in the input, 65536)", d.Errors(), invalid)
	}
}

func TestDecoderCountsTheInvalidSymbolsItSkips(t *testing.T) {
	good := []byte{0x12, 0x34, 0x56}
	enc := buffer.New(make([]byte, 0, 16))
	NewEncoder().Process(enc, buffer.New(good))
	stream := enc.Items() // 6 bytes, 3 pairs
	// Inject, between the pairs: one pair with one invalid symbol (the byte 0x00), and one with two (0x00, 0x01).
	in := append([]byte(nil), stream[:2]...)
	in = append(in, 0x00, stream[0])
	in = append(in, stream[2:4]...)
	in = append(in, 0x00, 0x01)
	in = append(in, stream[4:]...)

	d := NewDecoder()
	if got := decodeAll(d, in); string(got) != string(good) {
		t.Fatalf("decoded %x, want %x: the invalid pairs must be skipped as before", got, good)
	}
	if d.Errors() != 3 {
		t.Fatalf("Errors() = %d, want 3 (1 + 2)", d.Errors())
	}

	// Reset clears the count; the count is cumulative over Process calls, and a pair split between two calls is
	// decoded or skipped, and counted, once.
	d.Reset()
	if d.Errors() != 0 {
		t.Fatalf("Errors() after Reset = %d, want 0", d.Errors())
	}
	var all []byte
	for _, part := range [][]byte{in[:5], in[5:]} {
		all = append(all, decodeAll(d, part)...)
	}
	if string(all) != string(good) || d.Errors() != 3 {
		t.Fatalf("split stream: decoded %x, Errors() %d; want %x, 3", all, d.Errors(), good)
	}
}

// A size query decodes nothing and counts nothing.
func TestDecoderSizeQueryDoesNotCount(t *testing.T) {
	d := NewDecoder()
	d.Process(nil, buffer.New([]byte{0x00, 0x00, 0x00, 0x00}))
	if d.Errors() != 0 {
		t.Errorf("Errors() = %d after a size query, want 0", d.Errors())
	}
}
