// Command goldcheck checks and compares the golden captures of drivers/i2sloop/golden. The captures are the serial log of the firmware's
// 'dump' command (other lines in the log are ignored).
//
//	goldcheck capture.txt              the capture is what the stream and the digital loop demand: every word sent is the stream's, every
//	                                   word received is the word sent lag words before, bit for bit; the counters line, if any, is all zero
//	goldcheck before.txt after.txt     both captures are good, and they are the same, bit for bit
//
// It prints "bit-identical" or the first word that differs, and exits 0 only for the former.
package main

import (
	"fmt"
	"io"
	"os"
	"regexp"

	"github.com/itohio/EasyRobot/drivers/i2sloop/golden/gold"
)

var field = regexp.MustCompile(`(\w+)=(\d+)`)

func load(out io.Writer, path string) (gold.Capture, bool) {
	f, err := os.Open(path)
	if err != nil {
		fmt.Fprintln(out, err)
		return gold.Capture{}, false
	}
	defer f.Close()
	c, counters, err := gold.Parse(f)
	if err != nil {
		fmt.Fprintf(out, "%s: %v\n", path, err)
		return c, false
	}
	if msg := c.Verify(); msg != "" {
		fmt.Fprintf(out, "%s: not the stream: %s\n", path, msg)
		return c, false
	}
	fmt.Fprintf(out, "%s: %d frames from frame %d, lag %d words: every word sent is the stream's and every word received is the word sent %d words before\n", path, len(c.TX)/2, c.First, c.Lag, c.Lag)
	ok := true
	if counters != "" {
		fmt.Fprintln(out, counters)
		for _, m := range field.FindAllStringSubmatch(counters, -1) {
			switch m[1] {
			case "bad", "skips", "drops", "skewodd", "rxbad", "late", "busy", "txstall", "rxstall", "hazards":
				if m[2] != "0" {
					fmt.Fprintf(out, "%s: counter %s=%s, want 0\n", path, m[1], m[2])
					ok = false
				}
			}
		}
	}
	return c, ok
}

// run is the command: it returns the exit status.
func run(args []string, out io.Writer) int {
	switch len(args) {
	case 1:
		if _, ok := load(out, args[0]); !ok {
			return 1
		}
		fmt.Fprintln(out, "bit-identical to the stream")
	case 2:
		a, okA := load(out, args[0])
		b, okB := load(out, args[1])
		if !okA || !okB {
			return 1
		}
		if msg := gold.Compare(&a, &b); msg != "" {
			fmt.Fprintln(out, "captures differ: "+msg)
			return 1
		}
		fmt.Fprintln(out, "bit-identical")
	default:
		fmt.Fprintln(out, "usage: goldcheck capture.txt | goldcheck before.txt after.txt")
		return 2
	}
	return 0
}

func main() { os.Exit(run(os.Args[1:], os.Stdout)) }
