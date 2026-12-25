package rs

import (
	"bytes"
	"testing"

	"github.com/itohio/EasyRobot/x/math/dsp/coding/internal/codectest"
)

// rng is a fixed pseudo-random sequence, the same on every machine.
type rng uint64

func (x *rng) next() uint64 {
	*x ^= *x << 13
	*x ^= *x >> 7
	*x ^= *x << 17
	return uint64(*x)
}

// corrupt returns a copy of block with e distinct bytes, anywhere in the block (data or parity), changed by a nonzero
// value.
func corrupt(r *rng, block []byte, e int) []byte {
	bad := append([]byte(nil), block...)
	hit := make(map[int]bool)
	for len(hit) < e {
		pos := int(r.next() % uint64(len(block)))
		if hit[pos] {
			continue
		}
		hit[pos] = true
		bad[pos] ^= byte(1 + r.next()%255)
	}
	return bad
}

var codes = []struct{ n, k int }{{32, 16}, {20, 10}, {255, 223}, {15, 9}, {255, 251}}

// TestCorrectsUpToTErrors: random blocks with 0 to t = (n-k)/2 random byte errors, in the data and in the parity,
// come back as the message sent. 400 blocks per error count.
func TestCorrectsUpToTErrors(t *testing.T) {
	defer deadline(t)()
	var coded, out codectest.Sink
	r := rng(0x9E3779B97F4A7C15)
	for _, c := range codes {
		enc, dec := NewEncoder(c.n, c.k), NewDecoder(c.n, c.k)
		for e := 0; e <= (c.n-c.k)/2; e++ {
			for i := 0; i < 400; i++ {
				msg := make([]byte, c.k)
				for j := range msg {
					msg[j] = byte(r.next())
				}
				block := append([]byte(nil), codectest.Run(enc, msg, 0, &coded)...)
				dec.Reset()
				if got := codectest.Run(dec, corrupt(&r, block, e), 0, &out); !bytes.Equal(got, msg) {
					t.Fatalf("RS(%d,%d), %d errors, block %d: decoded %x, want %x", c.n, c.k, e, i, got, msg)
				}
			}
		}
	}
}

// TestMoreThanTErrorsAreReported: with more than t byte errors the Decoder does not hand back data as if it had been
// corrected. A random block is within t errors of some other codeword with probability about 1e-12 for RS(32,16) and
// 1e-8 for RS(20,10), so in these trials every block with t+1 to 2t errors must be dropped (Process writes nothing),
// not decoded.
func TestMoreThanTErrorsAreReported(t *testing.T) {
	defer deadline(t)()
	var coded, out codectest.Sink
	r := rng(0x2545F4914F6CDD1D)
	for _, c := range []struct{ n, k int }{{32, 16}, {20, 10}} {
		enc, dec := NewEncoder(c.n, c.k), NewDecoder(c.n, c.k)
		for e := (c.n-c.k)/2 + 1; e <= c.n-c.k; e++ {
			for i := 0; i < 1000; i++ {
				msg := make([]byte, c.k)
				for j := range msg {
					msg[j] = byte(r.next())
				}
				block := append([]byte(nil), codectest.Run(enc, msg, 0, &coded)...)
				dec.Reset()
				if got := codectest.Run(dec, corrupt(&r, block, e), 0, &out); len(got) != 0 {
					t.Fatalf("RS(%d,%d), %d errors, block %d: decoded %x, want the block dropped", c.n, c.k, e, i, got)
				}
			}
		}
	}
}

// TestUncorrectableBlockDoesNotCostItsNeighbours: in a stream of aligned blocks a block with more than t errors is
// dropped and the blocks before and after it are decoded.
func TestUncorrectableBlockDoesNotCostItsNeighbours(t *testing.T) {
	var coded, out codectest.Sink
	r := rng(7)
	enc, dec := NewEncoder(32, 16), NewDecoder(32, 16)
	msg := codectest.Frame(16 * 5)
	stream := append([]byte(nil), codectest.Run(enc, msg, 0, &coded)...)
	copy(stream[2*32:3*32], corrupt(&r, stream[2*32:3*32], 12)) // block 2 of 5
	got := codectest.Run(dec, stream, 0, &out)
	want := append(append([]byte(nil), msg[:32]...), msg[48:]...) // blocks 0, 1, 3, 4
	if !bytes.Equal(got, want) {
		t.Errorf("decoded %d bytes, want the 64 bytes of blocks 0, 1 and the 32 of 3, 4 (%d bytes)", len(got), len(want))
	}
}

// TestUncorrectableFirstBlock: the same when the dropped block is the first one of the read.
func TestUncorrectableFirstBlock(t *testing.T) {
	var coded, out codectest.Sink
	r := rng(11)
	enc, dec := NewEncoder(32, 16), NewDecoder(32, 16)
	msg := codectest.Frame(16 * 5)
	stream := append([]byte(nil), codectest.Run(enc, msg, 0, &coded)...)
	copy(stream[:32], corrupt(&r, stream[:32], 12))
	if got := codectest.Run(dec, stream, 0, &out); !bytes.Equal(got, msg[16:]) {
		t.Errorf("decoded %d bytes, want the 64 of blocks 1 to 4", len(got))
	}
}
