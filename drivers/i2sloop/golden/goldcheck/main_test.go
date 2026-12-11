package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/drivers/i2sloop/golden/gold"
)

func write(t *testing.T, name string, flipRX int, counters string) string {
	t.Helper()
	c := gold.Capture{First: 1024, Lag: 258}
	for k := uint32(0); k < 2*128; k++ {
		c.TX = append(c.TX, gold.Word(2*c.First+k))
		c.RX = append(c.RX, gold.Word(2*c.First+k-258))
	}
	if flipRX >= 0 {
		c.RX[flipRX] ^= 0x100
	}
	var b bytes.Buffer
	b.WriteString("i2sloop golden: banner\n")
	if err := c.Write(&b); err != nil {
		t.Fatal(err)
	}
	b.WriteString(counters)
	p := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(p, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

const clean = "GOLD blocks=900 lag=258 checked=100000 bad=0 firstbad=none skips=0 drops=0 skewodd=0 rxbad=0 late=0 busy=0 txstall=0 rxstall=0 hazards=0\n"

func TestGoldcheckIdenticalPairAndOneWordFlipped(t *testing.T) {
	a, b := write(t, "a.txt", -1, clean), write(t, "b.txt", -1, clean)
	var out bytes.Buffer
	if code := run([]string{a, b}, &out); code != 0 || !strings.HasSuffix(out.String(), "bit-identical\n") {
		t.Errorf("identical: exit %d: %s", code, out.String())
	}
	out.Reset()
	if code := run([]string{a}, &out); code != 0 {
		t.Errorf("single: exit %d: %s", code, out.String())
	}
	f := write(t, "f.txt", 77, clean) // received word 77 flipped
	out.Reset()
	code := run([]string{a, f}, &out)
	if code != 1 || !strings.Contains(out.String(), "received word 2125 (frame 1062, right)") {
		t.Errorf("flipped: exit %d: %s", code, out.String())
	}
}

func TestGoldcheckFailsOnANonZeroCounter(t *testing.T) {
	p := write(t, "c.txt", -1, strings.Replace(clean, "drops=0", "drops=2", 1))
	var out bytes.Buffer
	if code := run([]string{p}, &out); code != 1 || !strings.Contains(out.String(), "counter drops=2, want 0") {
		t.Errorf("exit %d: %s", code, out.String())
	}
}
