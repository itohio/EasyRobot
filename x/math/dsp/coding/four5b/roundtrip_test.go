package four5b

import (
	"bytes"
	"testing"

	"github.com/itohio/EasyRobot/x/math/dsp/coding/internal/codectest"
)

// standardData is the data half of the 4B/5B table of ANSI X3.263 (FDDI TP-PMD) and IEEE 802.3 clause 24 (100BASE-TX),
// indexed by the 4-bit data value, written out here independently of the codec's own table.
var standardData = [16]byte{
	0b11110, 0b01001, 0b10100, 0b10101, // 0 1 2 3
	0b01010, 0b01011, 0b01110, 0b01111, // 4 5 6 7
	0b10010, 0b10011, 0b10110, 0b10111, // 8 9 A B
	0b11010, 0b11011, 0b11100, 0b11101, // C D E F
}

// standardControl are the five-bit control symbols of the same table: Idle, J, K, T, R, S, Q, H. They carry no data
// nibble, and no data symbol equals any of them.
var standardControl = []byte{0b11111, 0b11000, 0b10001, 0b01101, 0b00111, 0b11001, 0b00000, 0b00100}

func TestTableIsTheStandardDataTable(t *testing.T) {
	if encodeTable != standardData {
		t.Errorf("encodeTable = %05b, want the standard data symbols %05b", encodeTable, standardData)
	}
	for _, c := range standardControl {
		for nibble, sym := range encodeTable {
			if sym == c {
				t.Errorf("data nibble %#x is encoded as the control symbol %05b", nibble, c)
			}
		}
		if decodeTable[c] != 0xFF {
			t.Errorf("control symbol %05b decodes to nibble %#x, want it invalid", c, decodeTable[c])
		}
	}
}

// TestEncoderSendsTheLowNibbleFirst: a byte is sent as two symbols, the low-order nibble's first (the order of the MII
// and of 100BASE-TX, and the order the Decoder reads them in). The Encoder used to send the high nibble's first, so
// every byte whose nibbles differ came back from the Decoder with its nibbles swapped (0x01 came back 0x10).
func TestEncoderSendsTheLowNibbleFirst(t *testing.T) {
	var out codectest.Sink
	got := codectest.Run(NewEncoder(), []byte{0x01, 0xA5}, 0, &out)
	want := []byte{standardData[0x1], standardData[0x0], standardData[0x5], standardData[0xA]}
	if !bytes.Equal(got, want) {
		t.Errorf("encoding 01 a5: %05b, want %05b", got, want)
	}
}

// TestRoundTripEveryByte: every byte alone, and all 256 in one frame, come back as they went in.
func TestRoundTripEveryByte(t *testing.T) {
	var coded, out codectest.Sink
	enc, dec := NewEncoder(), NewDecoder()
	for b := 0; b < 256; b++ {
		dec.Reset()
		encoded := codectest.Run(enc, []byte{byte(b)}, 0, &coded)
		if got := codectest.Run(dec, encoded, 0, &out); !bytes.Equal(got, []byte{byte(b)}) {
			t.Fatalf("byte %#x: encoded %05b, decoded %#x", b, encoded, got)
		}
	}
	all := make([]byte, 256)
	for i := range all {
		all[i] = byte(i)
	}
	dec.Reset()
	if got := codectest.Run(dec, codectest.Run(enc, all, 0, &coded), 0, &out); !bytes.Equal(got, all) {
		t.Errorf("a frame of all 256 bytes did not round-trip")
	}
}

// TestRoundTripRandomFramesSplitAtRandomCuts: 3,000 random frames of 0 to 300 bytes round-trip when the encoder and
// the decoder each read them in pieces of 1 to 40 bytes.
func TestRoundTripRandomFramesSplitAtRandomCuts(t *testing.T) {
	var coded, out codectest.Sink
	enc, dec := NewEncoder(), NewDecoder()
	state := uint64(0x2545F4914F6CDD1D)
	next := func() uint64 { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state }
	for i := 0; i < 3000; i++ {
		frame := make([]byte, next()%301)
		for j := range frame {
			frame[j] = byte(next())
		}
		dec.Reset()
		encoded := codectest.Run(enc, frame, 1+int(next()%40), &coded)
		if got := codectest.Run(dec, encoded, 1+int(next()%40), &out); !bytes.Equal(got, frame) {
			t.Fatalf("frame %d of %d bytes did not round-trip", i, len(frame))
		}
	}
}

// TestDecoderSkipsInvalidSymbols pins what the Decoder's type doc says: a pair holding a symbol that is not a data
// symbol (here each control symbol in turn, in either position) gives no output byte, and the pairs around it decode.
func TestDecoderSkipsInvalidSymbols(t *testing.T) {
	var out codectest.Sink
	for _, c := range standardControl {
		for pos := 0; pos < 2; pos++ {
			pair := []byte{standardData[0x3], standardData[0xA]} // decodes to 0xA3
			pair[pos] = c
			in := append(append(append([]byte(nil), standardData[0x1], standardData[0x2]), pair...), standardData[0x5], standardData[0x6])
			dec := NewDecoder()
			if got := codectest.Run(dec, in, 0, &out); !bytes.Equal(got, []byte{0x21, 0x65}) {
				t.Errorf("control symbol %05b in position %d: decoded %#x, want 21 65 (the bad pair skipped)", c, pos, got)
			}
		}
	}
}
