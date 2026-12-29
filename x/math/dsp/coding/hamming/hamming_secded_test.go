package hamming

import (
	"crypto/sha256"
	"encoding/hex"
	"math/bits"
	"testing"

	"github.com/itohio/EasyRobot/x/buffer"
)

// run decodes or encodes in through p and returns what p wrote.
func run(p interface {
	Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int
}, in []byte) []byte {
	out := buffer.New(make([]byte, 0, 4*len(in)+16))
	p.Process(out, buffer.New(in))
	return append([]byte(nil), out.Items()...)
}

func hexSum(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

// The Hamming(7,4) Encoder and Decoder are what they were before the SECDED code was added: these are the SHA-256 of
// their output for every input byte (Encoder) and for every pair of codeword bytes, with and without bit 7 and with
// invalid codewords (Decoder), taken from the code before the change.
func TestHamming74OutputIsUnchanged(t *testing.T) {
	all := make([]byte, 256)
	for i := range all {
		all[i] = byte(i)
	}
	pairs := make([]byte, 0, 2*65536)
	for a := 0; a < 256; a++ {
		for b := 0; b < 256; b++ {
			pairs = append(pairs, byte(a), byte(b))
		}
	}
	if got, want := hexSum(run(NewEncoder(), all)), "bdcebcc5f9f4c0a2e30a2dd4f6b55d96d9874285daecada231c00ac20fe66456"; got != want {
		t.Errorf("Encoder output over all bytes: sha256 %s, want %s", got, want)
	}
	if got, want := hexSum(run(NewDecoder(), pairs)), "6001d3dc24cf104425f54a1f309e4c18c6cf70e4770a4884b4336448386dc3ab"; got != want {
		t.Errorf("Decoder output over all pairs: sha256 %s, want %s", got, want)
	}
}

// The low seven bits of a SECDED codeword are the Hamming(7,4) codeword, and bit 7 makes the parity of the byte even.
func TestEncodeSECDEDExtendsTheHamming74Codeword(t *testing.T) {
	var old Encoder
	for n := uint8(0); n < 16; n++ {
		cw := EncodeSECDED(n)
		if cw&0x7F != old.encodeNibble(n) {
			t.Errorf("nibble %x: low 7 bits %07b, Hamming(7,4) gives %07b", n, cw&0x7F, old.encodeNibble(n))
		}
		if bits.OnesCount8(cw)&1 != 0 {
			t.Errorf("nibble %x: codeword %08b has odd parity", n, cw)
		}
	}
}

// Every codeword with no flip decodes as valid, with each single flip as corrected to the same nibble, and with each
// double flip as detected: all 16 codewords, 8 single and 28 double flips.
func TestDecodeSECDEDCorrectsEverySingleErrorAndDetectsEveryDoubleError(t *testing.T) {
	var singles, doubles int
	for n := uint8(0); n < 16; n++ {
		cw := EncodeSECDED(n)
		if got, st := DecodeSECDED(cw); got != n || st != SECDEDValid {
			t.Errorf("nibble %x clean: got %x, %v", n, got, st)
		}
		for i := 0; i < 8; i++ {
			got, st := DecodeSECDED(cw ^ 1<<i)
			singles++
			if got != n || st != SECDEDCorrected {
				t.Errorf("nibble %x, bit %d flipped: got %x, %v; want %x, corrected", n, i, got, st, n)
			}
			for j := i + 1; j < 8; j++ {
				_, st := DecodeSECDED(cw ^ 1<<i ^ 1<<j)
				doubles++
				if st != SECDEDUncorrectable {
					t.Errorf("nibble %x, bits %d and %d flipped: status %v, want uncorrectable", n, i, j, st)
				}
			}
		}
	}
	if singles != 128 || doubles != 448 {
		t.Fatalf("covered %d single and %d double flips, want 128 and 448", singles, doubles)
	}
}

func TestSECDEDRoundTripAndCounters(t *testing.T) {
	data := make([]byte, 256)
	for i := range data {
		data[i] = byte(i)
	}
	enc := run(NewSECDEDEncoder(), data)
	if len(enc) != 512 {
		t.Fatalf("encoded %d bytes, want 512", len(enc))
	}
	for i, cw := range enc {
		if bits.OnesCount8(cw)&1 != 0 {
			t.Fatalf("codeword byte %d = %08b has odd parity", i, cw)
		}
	}

	dec := NewSECDEDDecoder()
	if got := run(dec, enc); string(got) != string(data) || dec.Corrected() != 0 || dec.Uncorrectable() != 0 {
		t.Fatalf("clean round trip: equal %v, corrected %d, uncorrectable %d", string(got) == string(data), dec.Corrected(), dec.Uncorrectable())
	}

	// One flipped bit in every codeword: all corrected, data intact.
	single := append([]byte(nil), enc...)
	for i := range single {
		single[i] ^= 1 << (i % 8)
	}
	dec.Reset()
	if got := run(dec, single); string(got) != string(data) || dec.Corrected() != 512 || dec.Uncorrectable() != 0 {
		t.Fatalf("single errors: equal %v, corrected %d, uncorrectable %d", string(got) == string(data), dec.Corrected(), dec.Uncorrectable())
	}

	// Two flipped bits in codeword bytes 6 and 7 (the same output byte 3): flagged, nothing else counted, the output
	// has as many bytes as the input says.
	double := append([]byte(nil), enc...)
	double[6] ^= 0x03
	double[7] ^= 0x90
	dec.Reset()
	got := run(dec, double)
	if len(got) != 256 || dec.Uncorrectable() != 2 || dec.Corrected() != 0 {
		t.Fatalf("double errors: %d bytes out, corrected %d, uncorrectable %d; want 256, 0, 2", len(got), dec.Corrected(), dec.Uncorrectable())
	}
	for i := range got {
		if i != 3 && got[i] != data[i] {
			t.Errorf("output byte %d = %x, want %x", i, got[i], data[i])
		}
	}

	// Reset clears the counters.
	dec.Reset()
	if dec.Corrected() != 0 || dec.Uncorrectable() != 0 {
		t.Errorf("after Reset: corrected %d, uncorrectable %d", dec.Corrected(), dec.Uncorrectable())
	}
}

// A codeword split across Process calls is decoded and counted once.
func TestSECDEDDecoderKeepsAnOddByteAndCountsOnce(t *testing.T) {
	enc := run(NewSECDEDEncoder(), []byte{0xA5, 0x3C})
	enc[1] ^= 0x04 // one flipped bit in the second codeword
	dec := NewSECDEDDecoder()
	var got []byte
	for _, part := range [][]byte{enc[:1], enc[1:3], enc[3:]} {
		got = append(got, run(dec, part)...)
	}
	if string(got) != "\xA5\x3C" || dec.Corrected() != 1 {
		t.Fatalf("got %x, corrected %d; want a53c, 1", got, dec.Corrected())
	}
}
