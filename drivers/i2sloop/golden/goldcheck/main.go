// Command goldcheck checks and compares the golden captures of drivers/i2sloop/golden. The captures are the serial log of the firmware's
// 'dump' command (other lines in the log are ignored).
//
//	goldcheck capture.txt              every word sent is the stream's, every word received is the word sent lag words before, bit for bit;
//	                                   the GOLD counters line after the capture agrees on the lag, and every counter is 0 except late and
//	                                   hazards, which may be 1: the one late release of the image's own lag search (allowedLate)
//	goldcheck before.txt after.txt     both captures are good, and they are the same: the same words, and the same lag and port counters
//
// It prints "bit-identical" or the first word or counter that differs, and exits 0 only for the former.
package main

import (
	"fmt"
	"io"
	"os"

	"github.com/itohio/EasyRobot/drivers/i2sloop/golden/gold"
)

func load(out io.Writer, path string) (gold.Capture, counters, bool) {
	f, err := os.Open(path)
	if err != nil {
		fmt.Fprintln(out, err)
		return gold.Capture{}, nil, false
	}
	defer f.Close()
	c, line, err := gold.Parse(f)
	if err != nil {
		fmt.Fprintf(out, "%s: %v\n", path, err)
		return c, nil, false
	}
	if msg := c.Verify(); msg != "" {
		fmt.Fprintf(out, "%s: not the stream: %s\n", path, msg)
		return c, nil, false
	}
	fmt.Fprintf(out, "%s: %d frames from frame %d, lag %d words: every word sent is the stream's and every word received is the word sent %d words before\n", path, len(c.TX)/2, c.First, c.Lag, c.Lag)
	if line == "" {
		fmt.Fprintf(out, "%s: no GOLD counters line after the capture\n", path)
		return c, nil, false
	}
	fmt.Fprintln(out, line)
	cs := parseCounters(line)
	if int(cs["lag"]) != c.Lag {
		fmt.Fprintf(out, "%s: the counters say lag %d, the capture's header lag %d\n", path, cs["lag"], c.Lag)
		return c, cs, false
	}
	return c, cs, true
}

// run is the command: it returns the exit status. One file is checked on its own: its words, and its counters against the rule (all 0 but the
// one late release and hazard of the golden image's lag search). Two files are each checked, then compared: the same words and the same
// counters (every port counter, and the lag), bit for bit.
func run(args []string, out io.Writer) int {
	switch len(args) {
	case 1:
		_, cs, ok := load(out, args[0])
		if ok {
			for _, msg := range cs.check() {
				fmt.Fprintf(out, "%s: %s\n", args[0], msg)
				ok = false
			}
		}
		if !ok {
			return 1
		}
		fmt.Fprintln(out, "bit-identical to the stream")
	case 2:
		a, ca, okA := load(out, args[0])
		b, cb, okB := load(out, args[1])
		for i, c := range []counters{ca, cb} {
			if c == nil {
				continue
			}
			for _, msg := range c.check() {
				fmt.Fprintf(out, "%s: %s\n", args[i], msg)
				okA, okB = false, false
			}
		}
		if !okA || !okB {
			return 1
		}
		if msg := gold.Compare(&a, &b); msg != "" {
			fmt.Fprintln(out, "captures differ: "+msg)
			return 1
		}
		if d := ca.differences(cb); len(d) > 0 {
			for _, msg := range d {
				fmt.Fprintln(out, "counters differ: "+msg)
			}
			return 1
		}
		fmt.Fprintln(out, "bit-identical")
	default:
		fmt.Fprintln(out, "usage: goldcheck capture.txt | goldcheck before.txt after.txt\n  counters: all 0 except late and hazards, which may be 1 (the golden image's own lag search, once per run); two captures must have equal counters")
		return 2
	}
	return 0
}

func main() { os.Exit(run(os.Args[1:], os.Stdout)) }
