// Package gold is the golden capture of the i2s port's digital loop (drivers/i2sloop/golden): the pseudo-random word stream the port sends, the
// text form of a capture, and the host checks of it. It has no hardware in it: the firmware and the host tool (goldcheck) both use it.
//
// The port sends Word(g) as its g-th word since the stream started (frame g/2, left when g is even), and a digital loop (the receive line on the
// transmit pin) gives every word back Lag words later, whole. A capture records Frames frames of what was sent and what came back from the frame
// First on. Because the stream is a function of g alone and the capture starts at a fixed block, two captures of the same firmware are the same
// text, bit for bit; the checks here say whether one capture is what the stream and the loop demand (Verify) and whether two are the same
// (Compare), and name the first word that is not.
package gold

import (
	"bufio"
	"fmt"
	"io"
	"strconv"
	"strings"
)

// Word is the g-th word of the stream: 24 random bits in the top of the slot and a clear low byte, as a converter's sample sits in it. It is a
// 32-bit finalizer (murmur3's) of the index, so every bit of the sample is exercised, both signs and the extremes come up, and no two
// neighbouring words relate.
func Word(g uint32) uint32 {
	x := g*0x9E3779B1 + 0x7F4A7C15
	x ^= x >> 16
	x *= 0x85EBCA6B
	x ^= x >> 13
	x *= 0xC2B2AE35
	x ^= x >> 16
	return x &^ 0xFF
}

// Capture is a window of the stream: TX and RX are the words sent and received, interleaved left then right, for len(TX)/2 frames from frame
// First on; Lag is how many words late the received stream is. A capture is complete once the firmware has recorded it.
type Capture struct {
	First uint32   // the stream's frame number of the window's first frame
	Lag   int      // words: the word received at stream index g is Word(g-Lag)
	TX    []uint32 // len = 2 x frames
	RX    []uint32
}

// Write prints the capture as the firmware does: a header, then a line per frame, then an end line.
//
//	GOLDEN frames=<n> first=<frame> lag=<words>
//	D <i> <txL> <txR> <rxL> <rxR>           (8 hex digits each)
//	GOLDEN end
func (c *Capture) Write(w io.Writer) error {
	b := bufio.NewWriter(w)
	fmt.Fprintf(b, "GOLDEN frames=%d first=%d lag=%d\n", len(c.TX)/2, c.First, c.Lag)
	for i := 0; i+1 < len(c.TX); i += 2 {
		fmt.Fprintf(b, "D %d %08x %08x %08x %08x\n", i/2, c.TX[i], c.TX[i+1], c.RX[i], c.RX[i+1])
	}
	b.WriteString("GOLDEN end\n")
	return b.Flush()
}

// Parse reads a capture from text that may have other lines around it (a serial log): the first GOLDEN header, the D lines after it up to
// GOLDEN end. The last line starting GOLD (a counters line) is returned as counters, "" if there was none. A capture whose frames are not
// numbered 0, 1, 2 ... in order, or that has no end line, is an error: a log that lost a line must not pass as a capture.
func Parse(r io.Reader) (c Capture, counters string, err error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 1<<16), 1<<20)
	in, ended, frames := false, false, 0
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		switch {
		case strings.HasPrefix(line, "GOLD ") && !in:
			counters = line
		case strings.HasPrefix(line, "GOLDEN end"):
			if in {
				ended, in = true, false
			}
		case strings.HasPrefix(line, "GOLDEN ") && !in && !ended:
			var first uint32
			var lag int
			if _, err = fmt.Sscanf(line, "GOLDEN frames=%d first=%d lag=%d", &frames, &first, &lag); err != nil || frames < 1 {
				return c, counters, fmt.Errorf("bad header %q", line)
			}
			c = Capture{First: first, Lag: lag, TX: make([]uint32, 0, 2*frames), RX: make([]uint32, 0, 2*frames)}
			in = true
		case in && strings.HasPrefix(line, "D "):
			f := strings.Fields(line)
			if len(f) != 6 {
				return c, counters, fmt.Errorf("bad line %q", line)
			}
			if n, e := strconv.Atoi(f[1]); e != nil || n != len(c.TX)/2 {
				return c, counters, fmt.Errorf("line %q: frame %s, want %d: a line is missing or out of order", line, f[1], len(c.TX)/2)
			}
			var w [4]uint32
			for i := range w {
				v, e := strconv.ParseUint(f[2+i], 16, 32)
				if e != nil {
					return c, counters, fmt.Errorf("line %q: %v", line, e)
				}
				w[i] = uint32(v)
			}
			c.TX = append(c.TX, w[0], w[1])
			c.RX = append(c.RX, w[2], w[3])
		}
	}
	if err = sc.Err(); err != nil {
		return c, counters, err
	}
	if frames == 0 {
		return c, counters, fmt.Errorf("no GOLDEN header")
	}
	if !ended {
		return c, counters, fmt.Errorf("no GOLDEN end line")
	}
	if len(c.TX)/2 != frames {
		return c, counters, fmt.Errorf("header says %d frames, %d lines", frames, len(c.TX)/2)
	}
	return c, counters, nil
}

// Verify checks the capture against the stream and the loop: every word sent is Word of its index, and every word received is the word sent
// Lag words before it, bit for bit. It returns "" when both hold, else a description of the first word that does not.
func (c *Capture) Verify() string {
	for k := range c.TX {
		g := 2*c.First + uint32(k)
		if want := Word(g); c.TX[k] != want {
			return fmt.Sprintf("sent word %d (frame %d, %s): %#08x, the stream has %#08x", g, g/2, side(g), c.TX[k], want)
		}
	}
	if c.Lag < 0 {
		return fmt.Sprintf("lag %d: the loop gave no stream back", c.Lag)
	}
	for k := range c.RX {
		g := 2*c.First + uint32(k)
		if uint32(c.Lag) > g {
			return fmt.Sprintf("received word %d: lag %d reaches before the stream starts", g, c.Lag)
		}
		if want := Word(g - uint32(c.Lag)); c.RX[k] != want {
			return fmt.Sprintf("received word %d (frame %d, %s): %#08x, sent %d words earlier it was %#08x", g, g/2, side(g), c.RX[k], c.Lag, want)
		}
	}
	return ""
}

func side(g uint32) string {
	if g%2 == 0 {
		return "left"
	}
	return "right"
}

// Compare says whether two captures are the same, bit for bit (window, lag and every word), and if not names the first difference: "" when
// they are the same.
func Compare(a, b *Capture) string {
	if a.First != b.First || a.Lag != b.Lag || len(a.TX) != len(b.TX) {
		return fmt.Sprintf("windows differ: first %d lag %d frames %d against first %d lag %d frames %d", a.First, a.Lag, len(a.TX)/2, b.First, b.Lag, len(b.TX)/2)
	}
	for k := range a.TX {
		g := 2*a.First + uint32(k)
		if a.TX[k] != b.TX[k] {
			return fmt.Sprintf("sent word %d (frame %d, %s): %#08x against %#08x", g, g/2, side(g), a.TX[k], b.TX[k])
		}
		if a.RX[k] != b.RX[k] {
			return fmt.Sprintf("received word %d (frame %d, %s): %#08x against %#08x", g, g/2, side(g), a.RX[k], b.RX[k])
		}
	}
	return ""
}

// FindLag returns the smallest lag in 0..max words for which every received word in rx (the words at stream index first, first+1, ...) is
// the word sent lag words earlier, or -1 when none is. first must be at least max.
func FindLag(first uint32, rx []uint32, max int) int {
	for lag := 0; lag <= max; lag++ {
		ok := true
		for k, w := range rx {
			if w != Word(first+uint32(k)-uint32(lag)) {
				ok = false
				break
			}
		}
		if ok {
			return lag
		}
	}
	return -1
}
