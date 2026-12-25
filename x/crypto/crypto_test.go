package crypto

import (
	"bytes"
	"crypto/ed25519"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"testing"
	"testing/iotest"

	b58 "github.com/mr-tron/base58/base58"
)

// secretKey is a private key with recognisable bytes, read through FromReader so the test does not depend on the
// generator.
func secretKey(t *testing.T) (PubKey, PrivKey) {
	t.Helper()
	raw := make([]byte, 96)
	for i := range raw {
		raw[i] = byte(0xA0 + i%0x40)
	}
	pub, priv, err := FromReader(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("FromReader: %v", err)
	}
	return pub, priv
}

// leaks reports which spelling of the secret out contains: its base58, hex, raw bytes, decimal list or Go literal.
func leaks(out string, secret []byte) string {
	switch {
	case strings.Contains(out, b58.Encode(secret)):
		return "base58 of the whole key"
	case strings.Contains(out, hex.EncodeToString(secret[:8])):
		return "hex of the key's first 8 bytes"
	case strings.Contains(out, string(secret[:8])):
		return "the key's first 8 raw bytes"
	case strings.Contains(out, fmt.Sprint(secret[:4])[1:len(fmt.Sprint(secret[:4]))-1]):
		return "the key's first 4 bytes as decimal numbers"
	case strings.Contains(strings.ToLower(out), hex.EncodeToString([]byte(b58.Encode(secret)))[:32]):
		return "hex of the base58 text"
	case strings.Contains(out, "0xa0, 0xa1, 0xa2"):
		return "the key's first bytes as Go hex literals"
	}
	return ""
}

func TestPrivKeyNeverPrintsTheSecret(t *testing.T) {
	_, priv := secretKey(t)
	type holder struct{ K PrivKey } // a field the fmt package reaches by reflection
	ptr := &priv
	for _, c := range []struct {
		name string
		out  string
	}{
		{"String()", priv.String()},
		{"%v", fmt.Sprintf("%v", priv)},
		{"%+v", fmt.Sprintf("%+v", priv)},
		{"%#v", fmt.Sprintf("%#v", priv)},
		{"%s", fmt.Sprintf("%s", priv)},
		{"%q", fmt.Sprintf("%q", priv)},
		{"%x", fmt.Sprintf("%x", priv)},
		{"%X", fmt.Sprintf("%X", priv)},
		{"%d", fmt.Sprintf("%d", priv)},
		{"%v of a pointer", fmt.Sprintf("%v", ptr)},
		{"%+v of an exported field", fmt.Sprintf("%+v", holder{priv})},
		{"Sprint", fmt.Sprint(priv)},
		{"Sprintln", fmt.Sprintln(priv)},
		{"%v of a slice of keys", fmt.Sprintf("%v", []PrivKey{priv})},
	} {
		if what := leaks(c.out, priv); what != "" {
			t.Errorf("%s prints %s: %q", c.name, what, c.out)
		}
	}
}

func TestPrivKeyStringNamesTheTypeAndHoldsNoKeyBytes(t *testing.T) {
	_, priv := secretKey(t)
	if got, want := priv.String(), "PrivKey(redacted, 64 bytes)"; got != want {
		t.Errorf("String() = %q, want %q", got, want)
	}
	if got, want := PrivKey(nil).String(), "PrivKey(redacted, 0 bytes)"; got != want {
		t.Errorf("String() of a nil key = %q, want %q", got, want)
	}
}

func TestPubKeyStringIsBase58(t *testing.T) {
	pub, _ := secretKey(t)
	if got := pub.String(); got != b58.Encode(pub) {
		t.Errorf("String() = %q, want the base58 of the key", got)
	}
}

func TestFromSeedReturnsTheKeyPairTheSourceGenerates(t *testing.T) {
	seed := bytes.Repeat([]byte{7}, ed25519.SeedSize)
	pub, priv, err := FromSeed(bytes.NewReader(seed))
	if err != nil {
		t.Fatalf("FromSeed: %v", err)
	}
	want := ed25519.NewKeyFromSeed(seed)
	if !bytes.Equal(priv, want) || !bytes.Equal(pub, want.Public().(ed25519.PublicKey)) {
		t.Errorf("FromSeed = (%d-byte pub, %d-byte priv), want the key ed25519.NewKeyFromSeed gives for the same 32 bytes",
			len(pub), len(priv))
	}
}

func TestFromSeedReturnsTheSourcesError(t *testing.T) {
	pub, priv, err := FromSeed(iotest.ErrReader(errors.New("no entropy")))
	if err == nil {
		t.Fatal("FromSeed with a failing source returned no error")
	}
	if len(pub) != 0 || len(priv) != 0 {
		t.Errorf("FromSeed with a failing source returned keys of %d and %d bytes", len(pub), len(priv))
	}
}

func TestNewReturnsAWorkingKeyPair(t *testing.T) {
	pub, priv := New()
	if len(pub) != PublicKeySize || len(priv) != ed25519.PrivateKeySize {
		t.Fatalf("New returned keys of %d and %d bytes, want %d and %d", len(pub), len(priv), PublicKeySize, ed25519.PrivateKeySize)
	}
	msg := []byte("message")
	if !ed25519.Verify(ed25519.PublicKey(pub), msg, ed25519.Sign(ed25519.PrivateKey(priv), msg)) {
		t.Error("a signature made with New's private key does not verify under its public key")
	}
	pub2, _ := New()
	if bytes.Equal(pub, pub2) {
		t.Error("two calls of New returned the same public key")
	}
}
