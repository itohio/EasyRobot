package main

import (
	"fmt"
	"regexp"
	"sort"
	"strconv"
)

// The GOLD line's counters, and the rule a capture's counters must satisfy.
//
// Every counter of the port must be 0 in a good run, with one exception that comes from this image and not from the port: the audio core
// of the golden image searches the lag once, when its window of 64 blocks is complete (Runner.Block, FindLag), and that search compares
// the window's 8192 words with the stream at the true lag, about 330,000 cycles from flash, longer than the 262,144 cycles of a 64-frame block
// at 196.8 MHz. The block in which it runs is released after the DMA has started on its halves again: the port counts one LateRelease, and
// Stats.Hazards (skips + busy + late + txstall + rxstall) is that one. The search runs once, at block WindowStart+WindowBlocks-1, so the
// exception is at most one late release and at most one hazard (it could come again only if the 32-bit block counter wrapped, after
// 66 days of running). Every other counter must be 0.
const (
	// allowedLate is the late releases the window's lag search causes, at most.
	allowedLate = 1
	// allowedHazards is the hazards those late releases make, at most.
	allowedHazards = 1
)

var counterField = regexp.MustCompile(`(\w+)=(-?\d+)`)

// counters are the numbers of a GOLD line, by name.
type counters map[string]int64

// parseCounters reads the name=number fields of a GOLD line. firstbad=none is left out (it is not a number).
func parseCounters(line string) counters {
	c := counters{}
	for _, m := range counterField.FindAllStringSubmatch(line, -1) {
		v, err := strconv.ParseInt(m[2], 10, 64)
		if err == nil {
			c[m[1]] = v
		}
	}
	return c
}

// portCounters are the counters of the port and of the check, which a capture must match a reference in; blocks and checked count the run's
// length, which differs between runs, and are left out.
var portCounters = []string{"lag", "bad", "skips", "drops", "skewodd", "rxbad", "late", "busy", "txstall", "rxstall", "hazards"}

// check returns what is wrong with one capture's counters, one line each: every port counter 0 except late and hazards, which may be up to
// allowedLate and allowedHazards (the lag search above); a counter missing from the line is wrong too.
func (c counters) check() []string {
	var bad []string
	for _, k := range portCounters {
		v, ok := c[k]
		switch {
		case !ok:
			bad = append(bad, fmt.Sprintf("counter %s is missing", k))
		case k == "lag":
			// the lag is the capture's, checked against its words
		case k == "late" && v > allowedLate, k == "hazards" && v > allowedHazards:
			bad = append(bad, fmt.Sprintf("counter %s=%d, want at most %d (the one late release of the lag search)", k, v, map[string]int{"late": allowedLate, "hazards": allowedHazards}[k]))
		case k != "late" && k != "hazards" && v != 0:
			bad = append(bad, fmt.Sprintf("counter %s=%d, want 0", k, v))
		}
	}
	return bad
}

// differences returns where two captures' counters differ, one line each: every port counter and the lag must be equal.
func (c counters) differences(ref counters) []string {
	var d []string
	names := append([]string(nil), portCounters...)
	sort.Strings(names)
	for _, k := range names {
		a, okA := c[k]
		b, okB := ref[k]
		if okA != okB || a != b {
			d = append(d, fmt.Sprintf("counter %s: %s against %s", k, show(a, okA), show(b, okB)))
		}
	}
	return d
}

func show(v int64, ok bool) string {
	if !ok {
		return "missing"
	}
	return strconv.FormatInt(v, 10)
}
