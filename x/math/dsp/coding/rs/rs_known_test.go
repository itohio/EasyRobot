package rs

import (
	"bytes"
	"encoding/hex"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/math/dsp/coding/internal/codectest"
)

// The vectors below come from the Python package reedsolo 1.7.0 (`pip show reedsolo`), an implementation independent
// of this one, run with RSCodec(nsym) and its defaults: field polynomial 0x11d, generator 2, first consecutive root
// alpha^0. The parity of a vector is reedsolo.RSCodec(nsym).encode(msg)[len(msg):]; for example
//
//	python -c "import reedsolo; print(reedsolo.RSCodec(16).encode(bytes(range(16))).hex())"
//
// prints the message and the parity of the "ascending" row. The correction vector is reedsolo's decode of the corrupted
// block. A message shorter than 255-nsym is the shortened code, which is the RS(len+nsym, len) of this package.
// "hello world" is the example in reedsolo's README.
var knownVectors = []struct {
	name   string
	msg    string // hex
	parity string // hex
}{
	{"zeros", "00000000000000000000000000000000", "00000000000000000000000000000000"},
	{"ascending", "000102030405060708090a0b0c0d0e0f", "17c11f84f45319a5ef8793a14baa57ba"},
	{"ascii", "30313233343536373839616263646566", "4a8ff7cfb198be11e1e52f15bb62bc26"},
	{"ones", "ffffffffffffffffffffffffffffffff", "9cf7e27ad41a3ba45b9fc01c17aaa5a2"},
	{"random16", "a81d0a9128005a7e89ddba8927d0fac7", "f199780ede7c3ace634c1793fd6b49b3"},
	{"rs20_10", "b0ca7cc8553ffe68965e", "c5b0385bf5a6c474e2ed"},
	{"hello world (nsym 10)", "68656c6c6f20776f726c64", "ed2554c4fdfd89f3a8aa"},
	{"rs255_223", "fba65601c5fd466fd5be6afd831278ec97e72b789a68555a207abfde08c2b2fa57812b32e86b72b54b475c2bf28d8f9701991e9911fe28c03c99d2c05f8aa5664690e6db36593940ed9e9be61057c4281ba77dfd7cb631d8b948b8b79d38eed7d5d6cc2e50b5540f2680244a3be432fb0a0ad820dacf57c737fd78d402780d5a58c1e0cb8f4829d0be06d95902a2a5446136fe2bc2762a984b097052a097aec888049dc9f8d94dc42be51ea60e5b56eaec6cad4a204e6fd4a8cb32c0af5bdc8437e4819cbd3fbe15242966f9f3aeb3379095b7bb701ce11aff5f543ed27fef", "94ef5e6dd5cee8e7390c6659d76136247bc08aeb5c3c9ecf2be9c9ed8b441487"},
}

func mustHex(t *testing.T, s string) []byte {
	t.Helper()
	b, err := hex.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// TestKnownAnswers: the Encoder's blocks equal reedsolo's, and the Decoder gives the message back with no change.
func TestKnownAnswers(t *testing.T) {
	var out codectest.Sink
	for _, v := range knownVectors {
		msg, parity := mustHex(t, v.msg), mustHex(t, v.parity)
		n, k := len(msg)+len(parity), len(msg)
		want := append(append([]byte(nil), msg...), parity...)
		if got := codectest.Run(NewEncoder(n, k), msg, 0, &out); !bytes.Equal(got, want) {
			t.Errorf("%s: RS(%d,%d) encoded to %x, want %x", v.name, n, k, got, want)
		}
		if got := codectest.Run(NewDecoder(n, k), want, 0, &out); !bytes.Equal(got, msg) {
			t.Errorf("%s: decoded %x, want %x", v.name, got, msg)
		}
	}
}

// TestKnownCorrection: reedsolo's own decoder recovers "0123456789abcdef" from this block with 5 byte errors (positions 0, 5,
// 13, 20, 31, in data and parity); so must this one.
func TestKnownCorrection(t *testing.T) {
	bad := mustHex(t, "9a3132333435363738396162639b65664a8ff7cfa398be11e1e52f15bb62bc51")
	var out codectest.Sink
	if got := codectest.Run(NewDecoder(32, 16), bad, 0, &out); string(got) != "0123456789abcdef" {
		t.Errorf("decoded %q, want 0123456789abcdef", got)
	}
}

// deadline fails the whole run if the calling test is still going after 20 s; call it as `defer deadline(t)()`.
func deadline(t *testing.T) func() {
	timer := time.AfterFunc(20*time.Second, func() { panic(t.Name() + ": did not finish within 20s") })
	return func() { timer.Stop() }
}
