package compile

import (
	"fmt"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nn/qnet"
)

// placeOf runs the segmentation of compileWith and planPlacement on g and describes the result: per segment, its layers,
// whether it stays resident / is kept, and its placement.
func placeOf(g *qnet.Graph, chain bool) string {
	gi := newGraphInfo(g)
	var segs []*Segment
	for i := 0; i < len(g.Layers); {
		s := gi.segment(i)
		if s == nil {
			i++
			continue
		}
		segs = append(segs, s)
		i = s.First + s.Count
	}
	pls := gi.planPlacement(segs, chain)
	var sb strings.Builder
	for k, s := range segs {
		fmt.Fprintf(&sb, "seg %d layers %d+%d resident=%v kept=%v in=%d inTop=%v dst=%v outTop=%v\n",
			k, s.First, s.Count, s.Resident, s.Kept, pls[k].in, pls[k].inTop, pls[k].dst, pls[k].outTop)
	}
	return sb.String()
}

// TestPlanPlacementCharacterisation pins the segments and their placement (KPU memory lines) that planPlacement gives
// for the test graphs, with and without chaining; "fork3 chain=true" is the overwritten-map fallback and the scheduled
// ones keep the feature map in KPU memory.
func TestPlanPlacementCharacterisation(t *testing.T) {
	sched := func(g *qnet.Graph) *qnet.Graph {
		s, _, err := Schedule(g)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	want := map[string]string{
		"fork3 chain=false": `seg 0 layers 0+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 1 layers 1+3 resident=false kept=false in=32752 inTop=true dst=[0 32752 0] outTop=false
seg 2 layers 4+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
`,
		"fork3 chain=true": `seg 0 layers 0+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 1 layers 1+3 resident=false kept=false in=32752 inTop=true dst=[0 32752 0] outTop=false
seg 2 layers 4+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
`,
		"fork3 scheduled chain=false": `seg 0 layers 0+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 1 layers 1+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 2 layers 2+3 resident=false kept=false in=32752 inTop=true dst=[0 32752 0] outTop=false
`,
		"fork3 scheduled chain=true": `seg 0 layers 0+1 resident=false kept=true in=32752 inTop=true dst=[0] outTop=false
seg 1 layers 1+1 resident=true kept=false in=0 inTop=false dst=[32736] outTop=true
seg 2 layers 2+3 resident=true kept=false in=0 inTop=false dst=[32752 0 32752] outTop=true
`,
		"fork1 scheduled chain=false": `seg 0 layers 0+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 1 layers 1+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 2 layers 2+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
`,
		"fork1 scheduled chain=true": `seg 0 layers 0+1 resident=false kept=true in=32752 inTop=true dst=[0] outTop=false
seg 1 layers 1+1 resident=true kept=false in=0 inTop=false dst=[32736] outTop=true
seg 2 layers 2+1 resident=true kept=false in=0 inTop=false dst=[32752] outTop=true
`,
		"fork5 scheduled chain=false": `seg 0 layers 0+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 1 layers 1+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 2 layers 2+5 resident=false kept=false in=32752 inTop=true dst=[0 32752 0 32752 0] outTop=false
`,
		"fork5 scheduled chain=true": `seg 0 layers 0+1 resident=false kept=true in=32752 inTop=true dst=[0] outTop=false
seg 1 layers 1+1 resident=true kept=false in=0 inTop=false dst=[32736] outTop=true
seg 2 layers 2+5 resident=true kept=false in=0 inTop=false dst=[32752 0 32752 0 32752] outTop=true
`,
		"ssd heads chain=false": `seg 0 layers 0+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 1 layers 1+1 resident=false kept=false in=32752 inTop=true dst=[0 32760] outTop=true
seg 2 layers 2+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 3 layers 4+1 resident=false kept=false in=32760 inTop=true dst=[0] outTop=false
seg 4 layers 6+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 5 layers 8+1 resident=false kept=false in=32760 inTop=true dst=[0] outTop=false
`,
		"ssd heads chain=true": `seg 0 layers 0+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 1 layers 1+1 resident=false kept=false in=32752 inTop=true dst=[0 32760] outTop=true
seg 2 layers 2+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 3 layers 4+1 resident=false kept=false in=32760 inTop=true dst=[0] outTop=false
seg 4 layers 6+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 5 layers 8+1 resident=false kept=false in=32760 inTop=true dst=[0] outTop=false
`,
		"ssd heads scheduled chain=false": `seg 0 layers 0+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 1 layers 1+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 2 layers 3+1 resident=false kept=false in=32752 inTop=true dst=[0] outTop=false
seg 3 layers 4+1 resident=false kept=false in=32752 inTop=true dst=[0 32760] outTop=true
seg 4 layers 5+1 resident=false kept=false in=32760 inTop=true dst=[0] outTop=false
seg 5 layers 8+1 resident=false kept=false in=32760 inTop=true dst=[0] outTop=false
`,
		"ssd heads scheduled chain=true": `seg 0 layers 0+1 resident=false kept=true in=32752 inTop=true dst=[0] outTop=false
seg 1 layers 1+1 resident=true kept=false in=0 inTop=false dst=[32736] outTop=true
seg 2 layers 3+1 resident=true kept=false in=0 inTop=false dst=[32736] outTop=true
seg 3 layers 4+1 resident=true kept=true in=0 inTop=false dst=[32751 0] outTop=false
seg 4 layers 5+1 resident=true kept=false in=0 inTop=false dst=[32752] outTop=true
seg 5 layers 8+1 resident=true kept=false in=0 inTop=false dst=[32752] outTop=true
`,
		"stride chain chain=false": ``,
		"stride chain chain=true":  ``,
		"mobilenet chain=false": `seg 0 layers 0+14 resident=false kept=false in=32704 inTop=true dst=[0 32736 0 32704 0 32704 0 32704 0 32704 0] outTop=false
`,
		"mobilenet chain=true": `seg 0 layers 0+14 resident=false kept=false in=32704 inTop=true dst=[0 32736 0 32704 0 32704 0 32704 0 32704 0] outTop=false
`,
	}
	for _, c := range []struct {
		name string
		g    *qnet.Graph
	}{
		{"fork3", forkGraph(t, 3)},
		{"fork3 scheduled", sched(forkGraph(t, 3))},
		{"fork1 scheduled", sched(forkGraph(t, 1))},
		{"fork5 scheduled", sched(forkGraph(t, 5))},
		{"ssd heads", ssdHeads(t, 16, 16)},
		{"ssd heads scheduled", sched(ssdHeads(t, 16, 16))},
		{"stride chain", strideChain(t, 3)},
		{"mobilenet", mobileNetPad(t, 0.25, 32)},
	} {
		for _, chain := range []bool{false, true} {
			key := fmt.Sprintf("%s chain=%v", c.name, chain)
			if got := placeOf(c.g, chain); got != want[key] {
				t.Errorf("%s:\n got\n%s want\n%s", key, got, want[key])
			}
		}
	}
}
