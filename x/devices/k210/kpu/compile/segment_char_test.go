package compile

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/math/nn/qnet"
)

// segmentLines describes gi.segment(i) for every layer i of g: nil, or the layers, groups (with their mode and
// whether they are widened) and the maps at the ends.
func segmentLines(g *qnet.Graph, widen bool) string {
	gi := newGraphInfo(g)
	gi.widen = widen
	var b strings.Builder
	for i := range g.Layers {
		s := gi.segment(i)
		if s == nil {
			fmt.Fprintf(&b, "  layer %d: no segment\n", i)
			continue
		}
		fmt.Fprintf(&b, "  layer %d: First %d Count %d Widened %v pad %d in %v out %v kin %v kout %v\n", i, s.First, s.Count, s.Widened, s.pad, s.in, s.out, s.kin, s.kout)
		for _, gr := range s.Groups {
			fmt.Fprintf(&b, "    group %d+%d mode %+v wide %v\n", gr.First, gr.Count, gr.Mode, gr.Wide)
		}
	}
	return b.String()
}

// segmentDeadline is generous for the milliseconds a graph takes: it only turns a planner that stops advancing into a
// failure instead of a hang until go test's own timeout.
const segmentDeadline = 10 * time.Second

func segmentsWithin(t *testing.T, g *qnet.Graph, widen bool) string {
	t.Helper()
	done := make(chan string, 1)
	go func() { done <- segmentLines(g, widen) }()
	select {
	case s := <-done:
		return s
	case <-time.After(segmentDeadline):
		t.Fatalf("segment did not finish within %v (does it advance past each group?)", segmentDeadline)
		return ""
	}
}

// TestSegmentCharacterisation pins segment on the test graphs (plain chains and forks, stride-2 layers that need a
// sampling reader, a scheduled graph; with and without Options.Widen on small maps) against testdata/segment.golden (set
// SEGMENT_GOLDEN_UPDATE=1 to rewrite it after an intended change).
func TestSegmentCharacterisation(t *testing.T) {
	sched := func(g *qnet.Graph) *qnet.Graph {
		s, _, err := Schedule(g)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	var b strings.Builder
	for _, c := range []struct {
		name string
		g    *qnet.Graph
	}{
		{"fork1", forkGraph(t, 1)},
		{"fork3", forkGraph(t, 3)},
		{"fork3 scheduled", sched(forkGraph(t, 3))},
		{"stride chain 8", strideChain(t, 8)},
		{"stride chain 16", strideChain(t, 16)},
		{"stride chain 64", strideChain(t, 64)},
		{"ssd heads 8x8", ssdHeads(t, 8, 8)},
		{"ssd heads 16x24", ssdHeads(t, 16, 24)},
		{"tail", tailGraph(t)},
	} {
		for _, widen := range []bool{false, true} {
			fmt.Fprintf(&b, "%s widen=%v:\n%s", c.name, widen, segmentsWithin(t, c.g, widen))
		}
	}
	got := b.String()
	if os.Getenv("SEGMENT_GOLDEN_UPDATE") != "" {
		if err := os.WriteFile("testdata/segment.golden", []byte(got), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/segment.golden")
	if err != nil {
		t.Fatal(err)
	}
	if g, w := strings.Split(got, "\n"), strings.Split(string(want), "\n"); !slices.Equal(g, w) {
		t.Errorf("segments differ from testdata/segment.golden:\n--- got ---\n%s--- want ---\n%s", got, want)
	}
}
