package gold

import (
	"bytes"
	"strings"
	"testing"
)

// run drives a Runner over a loop with the given lag in words for n blocks, flipping the received word at index flip (-1: none). The loop gives
// back the word sent lag words earlier, and junk before the stream has been going that long.
func run(lag, n int, flip int64) *Runner {
	r := NewRunner()
	rx, tx := make([]uint32, 2*BlockFrames), make([]uint32, 2*BlockFrames)
	for b := range n {
		g0 := int64(b) * int64(len(tx))
		for i := range rx {
			g := g0 + int64(i)
			rx[i] = 0xDEADBE00
			if g >= int64(lag) {
				rx[i] = Word(uint32(g - int64(lag)))
			}
			if g == flip {
				rx[i] ^= 0x100
			}
		}
		r.Block(rx, tx)
	}
	return r
}

func TestRunnerFindsTheLagAndSeesAWholeRunClean(t *testing.T) {
	for _, lag := range []int{0, 1, 2, 130, 257, MaxLag} {
		r := run(lag, 300, -1)
		if !r.Ready() || r.Lag() != lag {
			t.Fatalf("lag %d: ready %v, found %d", lag, r.Ready(), r.Lag())
		}
		if r.Bad() != 0 || r.Checked() != uint32(2*WindowFrames)+uint32(300-WindowStart-WindowBlocks)*2*BlockFrames {
			t.Errorf("lag %d: %d bad of %d checked", lag, r.Bad(), r.Checked())
		}
		c := r.Capture()
		if msg := c.Verify(); msg != "" {
			t.Errorf("lag %d: capture not the stream: %s", lag, msg)
		}
	}
}

func TestRunnerCountsAWordThatChangedAfterTheWindowAndNamesIt(t *testing.T) {
	flip := int64(2*BlockFrames*(WindowStart+WindowBlocks+5) + 17)
	r := run(258, 300, flip)
	if r.Bad() != 1 || int64(r.FirstBad()) != flip {
		t.Errorf("bad %d first %d, want 1 at %d", r.Bad(), r.FirstBad(), flip)
	}
}

func TestRunnerFindsNoLagInAStreamThatIsNotTheStream(t *testing.T) {
	r := run(258, 300, int64(2*BlockFrames*(WindowStart+3)+5)) // a word flipped inside the window: no lag fits the window
	if r.Lag() != -1 {
		t.Errorf("found lag %d in a window with a bad word", r.Lag())
	}
}

func TestWordIsFullRangeAndLowByteClear(t *testing.T) {
	var or, and uint32 = 0, 0xFFFFFFFF
	pos, neg := 0, 0
	for g := uint32(0); g < 1<<16; g++ {
		w := Word(g)
		if w&0xFF != 0 {
			t.Fatalf("word %d has the low byte %#x", g, w&0xFF)
		}
		or |= w
		and &= w
		if int32(w) >= 0 {
			pos++
		} else {
			neg++
		}
	}
	if or != 0xFFFFFF00 || and != 0 || pos < 30000 || neg < 30000 {
		t.Errorf("or %#x and %#x pos %d neg %d", or, and, pos, neg)
	}
}

func goodCapture() Capture {
	c := Capture{First: 2048, Lag: 258}
	for g := uint32(0); g < 2*256; g++ {
		c.TX = append(c.TX, Word(2*c.First+g))
		c.RX = append(c.RX, Word(2*c.First+g-258))
	}
	return c
}

func text(c Capture) string {
	var b bytes.Buffer
	c.Write(&b)
	return b.String()
}

func TestSyntheticPairIdenticalAndOneWordFlipped(t *testing.T) {
	a, b := goodCapture(), goodCapture()
	// through the text form, with serial noise around it
	pa, _, err := Parse(strings.NewReader("boot banner\n" + text(a) + "GOLD blocks=100 bad=0\n"))
	if err != nil {
		t.Fatal(err)
	}
	pb, _, err := Parse(strings.NewReader(text(b)))
	if err != nil {
		t.Fatal(err)
	}
	if msg := pa.Verify(); msg != "" {
		t.Errorf("good capture: %s", msg)
	}
	if msg := Compare(&pa, &pb); msg != "" {
		t.Errorf("identical pair: %s", msg)
	}
	// one received word flipped (bit 8, the lowest of the sample)
	b.RX[301] ^= 0x100
	pb, _, _ = Parse(strings.NewReader(text(b)))
	msg := Compare(&pa, &pb)
	want := "received word 4397 (frame 2198, right): 0x"
	if !strings.HasPrefix(msg, want) {
		t.Errorf("flipped pair: %q, want it to start %q", msg, want)
	}
	if v := pb.Verify(); !strings.Contains(v, "received word 4397") {
		t.Errorf("flipped capture verifies: %q", v)
	}
	// one sent word flipped
	b = goodCapture()
	b.TX[10] ^= 0x100
	pb, _, _ = Parse(strings.NewReader(text(b)))
	if msg := Compare(&pa, &pb); !strings.HasPrefix(msg, "sent word 4106 (frame 2053, left)") {
		t.Errorf("sent word flipped: %q", msg)
	}
}

func TestParseRefusesALogThatLostALine(t *testing.T) {
	lines := strings.Split(text(goodCapture()), "\n")
	cut := append(append([]string{}, lines[:50]...), lines[51:]...)
	if _, _, err := Parse(strings.NewReader(strings.Join(cut, "\n"))); err == nil || !strings.Contains(err.Error(), "missing") {
		t.Errorf("a missing line: err %v", err)
	}
	trunc := strings.Join(lines[:len(lines)-2], "\n")
	if _, _, err := Parse(strings.NewReader(trunc)); err == nil {
		t.Error("a capture without its end line parsed")
	}
}
