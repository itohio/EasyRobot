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

const cleanLine = "GOLD blocks=900 lag=258 checked=100000 bad=0 firstbad=none skips=0 drops=0 skewodd=0 rxbad=0 late=0 busy=0 txstall=0 rxstall=0 hazards=0\n"

func TestGoldcheckIdenticalPairAndOneWordFlipped(t *testing.T) {
	a, b := write(t, "a.txt", -1, cleanLine), write(t, "b.txt", -1, cleanLine)
	var out bytes.Buffer
	if code := run([]string{a, b}, &out); code != 0 || !strings.HasSuffix(out.String(), "bit-identical\n") {
		t.Errorf("identical: exit %d: %s", code, out.String())
	}
	out.Reset()
	if code := run([]string{a}, &out); code != 0 {
		t.Errorf("single: exit %d: %s", code, out.String())
	}
	f := write(t, "f.txt", 77, cleanLine) // received word 77 flipped
	out.Reset()
	code := run([]string{a, f}, &out)
	if code != 1 || !strings.Contains(out.String(), "received word 2125 (frame 1062, right)") {
		t.Errorf("flipped: exit %d: %s", code, out.String())
	}
}

func TestGoldcheckFailsOnANonZeroCounter(t *testing.T) {
	p := write(t, "c.txt", -1, strings.Replace(cleanLine, "drops=0", "drops=2", 1))
	var out bytes.Buffer
	if code := run([]string{p}, &out); code != 1 || !strings.Contains(out.String(), "counter drops=2, want 0") {
		t.Errorf("exit %d: %s", code, out.String())
	}
}

// The real captures of the board batch (the baseline image bcf9414e and the image of the last step, 00db3bd2): the lag search of the golden
// image makes one late release and one hazard in every one of them, in every boot, and both must be accepted, alone and as a pair.
const (
	realBaseline = "testdata/baseline-bcf9414e.txt"
	realStep5    = "testdata/step5-00db3bd2.txt"
)

// mutated writes the real capture at path with every occurrence of old replaced by new in the text.
func mutated(t *testing.T, path, old, new string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), old) {
		t.Fatalf("%s does not contain %q", path, old)
	}
	p := filepath.Join(t.TempDir(), filepath.Base(path))
	if err := os.WriteFile(p, []byte(strings.ReplaceAll(string(b), old, new)), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestGoldcheckAcceptsTheRealBaselineAndStepCaptures(t *testing.T) {
	for _, p := range []string{realBaseline, realStep5} {
		var out bytes.Buffer
		if code := run([]string{p}, &out); code != 0 || !strings.HasSuffix(out.String(), "bit-identical to the stream\n") {
			t.Errorf("%s alone: exit %d: %s", p, code, out.String())
		}
	}
	var out bytes.Buffer
	if code := run([]string{realBaseline, realStep5}, &out); code != 0 || !strings.HasSuffix(out.String(), "bit-identical\n") {
		t.Errorf("the pair: exit %d: %s", code, out.String())
	}
}

// Two late releases is not the one of the lag search: refused alone and in a pair (whichever side carries it).
func TestGoldcheckRefusesALateCountOfTwo(t *testing.T) {
	two := mutated(t, realStep5, "late=1", "late=2")
	var out bytes.Buffer
	if code := run([]string{two}, &out); code != 1 || !strings.Contains(out.String(), "counter late=2, want at most 1") {
		t.Errorf("alone: exit %d: %s", code, out.String())
	}
	for _, pair := range [][]string{{realBaseline, two}, {two, realBaseline}} {
		out.Reset()
		if code := run(pair, &out); code != 1 || !strings.Contains(out.String(), "counter late=2") {
			t.Errorf("pair %v: exit %d: %s", pair, code, out.String())
		}
	}
	hz := mutated(t, realStep5, "hazards=1", "hazards=2")
	out.Reset()
	if code := run([]string{hz}, &out); code != 1 || !strings.Contains(out.String(), "counter hazards=2, want at most 1") {
		t.Errorf("hazards=2: exit %d: %s", code, out.String())
	}
	other := mutated(t, realStep5, "skips=0", "skips=1")
	out.Reset()
	if code := run([]string{other}, &out); code != 1 || !strings.Contains(out.String(), "counter skips=1, want 0") {
		t.Errorf("skips=1: exit %d: %s", code, out.String())
	}
}

// A pair is the same only if every port counter is: a step that had no late release where the baseline had one differs, and so does a counter
// that is 1 on both sides' allowed list but not equal.
func TestGoldcheckPairCountersMustEqual(t *testing.T) {
	zero := mutated(t, mutated(t, realStep5, "late=1", "late=0"), "hazards=1", "hazards=0")
	var out bytes.Buffer
	if code := run([]string{realBaseline, zero}, &out); code != 1 || !strings.Contains(out.String(), "counters differ: counter late: 1 against 0") {
		t.Errorf("exit %d: %s", code, out.String())
	}
}

// One word of the real capture flipped is refused, alone (it is not the stream) and in a pair, naming the word.
func TestGoldcheckRefusesOneFlippedWordOfARealCapture(t *testing.T) {
	// frame 5's received right word: 85768000 -> 85768100 (bit 8, the lowest bit of the sample)
	bad := mutated(t, realStep5, "D 5 2a49e800 5f65e200 be20c100 85768000", "D 5 2a49e800 5f65e200 be20c100 85768100")
	var out bytes.Buffer
	if code := run([]string{bad}, &out); code != 1 || !strings.Contains(out.String(), "not the stream: received word 2059 (frame 1029, right)") {
		t.Errorf("alone: exit %d: %s", code, out.String())
	}
	out.Reset()
	if code := run([]string{realBaseline, bad}, &out); code != 1 || !strings.Contains(out.String(), "received word 2059 (frame 1029, right)") {
		t.Errorf("pair: exit %d: %s", code, out.String())
	}
}

// A different lag is refused: in the header alone it contradicts the words, and a capture whose words really have another lag (and whose
// counters say so) is a different capture from the baseline.
func TestGoldcheckRefusesALagChange(t *testing.T) {
	var out bytes.Buffer
	header := mutated(t, realStep5, "GOLDEN frames=4096 first=1024 lag=256", "GOLDEN frames=4096 first=1024 lag=258")
	if code := run([]string{header}, &out); code != 1 {
		t.Errorf("header lag 258 over words of lag 256: exit %d: %s", code, out.String())
	}
	f, err := os.Open(realStep5)
	if err != nil {
		t.Fatal(err)
	}
	c, _, err := gold.Parse(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	c.Lag = 258 // a loop that is two words later
	for k := range c.RX {
		c.RX[k] = gold.Word(2*c.First + uint32(k) - 258)
	}
	var b bytes.Buffer
	c.Write(&b)
	b.WriteString("GOLD blocks=3150 lag=258 checked=401152 bad=0 firstbad=none skips=0 drops=0 skewodd=0 rxbad=0 late=1 busy=0 txstall=0 rxstall=0 hazards=1\n")
	p := filepath.Join(t.TempDir(), "lag258.txt")
	os.WriteFile(p, b.Bytes(), 0o644)
	out.Reset()
	if code := run([]string{p}, &out); code != 0 {
		t.Fatalf("a consistent capture of lag 258 is good on its own: exit %d: %s", code, out.String())
	}
	out.Reset()
	if code := run([]string{realBaseline, p}, &out); code != 1 || !strings.Contains(out.String(), "lag 256") {
		t.Errorf("baseline against lag 258: exit %d: %s", code, out.String())
	}
}
