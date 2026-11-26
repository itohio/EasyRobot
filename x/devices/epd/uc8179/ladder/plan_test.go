package ladder

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
)

// The order of the firmware (PANEL-LADDER-3 item 2): a retention block, the
// gate run (n = 1 alone), the probe at the five FRS each followed by a white
// clear, the rest of the sweep, P3 followed by a white clear, a retention block
// again (the final one); no vendor reference run.
func TestLadderPlanIsTheOrderOfTheBrief(t *testing.T) {
	retention := func(final bool) []Step {
		return []Step{{Kind: StepClearBlack, Final: final}, {Kind: StepClearWhite, Final: final}, {Kind: StepHoldWhite, Final: final}, {Kind: StepHoldBlack, Final: final}, {Kind: StepClearWhite, Final: final}}
	}
	var want []Step
	want = append(want, retention(false)...)
	want = append(want, Step{Kind: StepLadder, Run: LadderRuns[0]}) // the gate: n = 1
	for _, frs := range RateFRS {
		want = append(want, Step{Kind: StepRate, FRS: frs}, Step{Kind: StepClearWhite})
	}
	for _, r := range LadderRuns[1:] {
		want = append(want, Step{Kind: StepLadder, Run: r})
	}
	want = append(want, Step{Kind: StepP3}, Step{Kind: StepClearWhite})
	want = append(want, retention(true)...)
	got := LadderPlan()
	if len(got) != len(want) {
		t.Fatalf("%d steps, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("step %d = %+v, want %+v", i, got[i], want[i])
		}
	}
	if LadderRuns[0].N != 1 {
		t.Fatalf("the gate run is n = %d, want 1", LadderRuns[0].N)
	}
	// Every probe run is followed by its clear, every P3 too.
	for i, s := range got {
		if (s.Kind == StepRate || s.Kind == StepP3) && (i+1 >= len(got) || got[i+1].Kind != StepClearWhite) {
			t.Fatalf("step %d (%+v) is not followed by a white clear", i, s)
		}
	}
	for _, s := range got {
		if s.Kind > StepP3 {
			t.Fatalf("step kind %d: no vendor reference step exists in the plan", s.Kind)
		}
	}
}

// fakeRun runs RunPlan with a board that answers each drive step with low(step)
// and records what ran and every abort line.
func fakeRun(low func(Step) (int, error)) (ran []Step, aborts []int) {
	RunPlan(LadderPlan(), func(s Step) (int, error) {
		ran = append(ran, s)
		return low(s)
	}, func(lowMs int) { aborts = append(aborts, lowMs) })
	return
}

// The drive guard: a run before P3 that takes more than 2000 ms or fails stops
// every later drive run (the rest of the probe, the sweep, P3) and goes straight
// to the final retention block; the gate run is how the wrong reading of byte 0
// is caught after one run.
func TestDriveGuardStopsTheDriveAndGoesToTheFinalRetentionBlock(t *testing.T) {
	// The gate hits the 15 s timeout.
	ran, aborts := fakeRun(func(s Step) (int, error) {
		if s.Kind == StepLadder {
			return 15000, uc8179.ErrBusy
		}
		return 0, nil
	})
	if len(aborts) != 1 || aborts[0] != 15000 {
		t.Fatalf("aborts %v, want one with low_ms 15000", aborts)
	}
	for _, s := range ran {
		if s.Kind == StepRate || s.Kind == StepP3 || (s.Kind == StepLadder && s.Run != LadderRuns[0]) {
			t.Fatalf("after the gate failed, %+v still ran", s)
		}
	}
	finals := 0
	for _, s := range ran {
		if s.Final {
			finals++
		}
	}
	if finals != 5 || !ran[len(ran)-1].Final {
		t.Fatalf("%d final retention steps ran, last final %v, want all 5, last", finals, ran[len(ran)-1].Final)
	}

	// A slow run later: 2001 ms in the sweep.
	ran, aborts = fakeRun(func(s Step) (int, error) {
		if s.Kind == StepLadder && s.Run.N == 12 {
			return 2001, nil
		}
		return 300, nil
	})
	if len(aborts) != 1 || aborts[0] != 2001 {
		t.Fatalf("aborts %v, want one with 2001", aborts)
	}
	for _, s := range ran {
		if s.Kind == StepP3 || (s.Kind == StepLadder && s.Run.N > 12) {
			t.Fatalf("after the abort at n = 12, %+v still ran", s)
		}
	}

	// The limit is exclusive: exactly 2000 ms is fine; and a probe run that fails.
	ran, aborts = fakeRun(func(s Step) (int, error) { return 2000, nil })
	if len(aborts) != 0 {
		t.Fatalf("2000 ms aborted: %v", aborts)
	}
	ran, aborts = fakeRun(func(s Step) (int, error) {
		if s.Kind == StepRate && s.FRS == 0x07 {
			return 15000, uc8179.ErrBusy
		}
		return 300, nil
	})
	if len(aborts) != 1 {
		t.Fatalf("a failed probe run: aborts %v, want one", aborts)
	}
	for _, s := range ran {
		if s.Kind == StepRate && s.FRS > 0x07 {
			t.Fatalf("the probe went on after its failure: %+v", s)
		}
	}
}

// P3 is exempt: it may run long by design (about 7.7 s), and it runs last, so
// its time aborts nothing and the final retention block follows it.
func TestP3IsExemptFromTheGuard(t *testing.T) {
	ran, aborts := fakeRun(func(s Step) (int, error) {
		if s.Kind == StepP3 {
			return 7700, nil
		}
		return 300, nil
	})
	if len(aborts) != 0 {
		t.Fatalf("P3 at 7700 ms aborted: %v", aborts)
	}
	if !ran[len(ran)-1].Final || len(ran) != len(LadderPlan()) {
		t.Fatalf("%d steps ran of %d, last final %v: want the whole plan", len(ran), len(LadderPlan()), ran[len(ran)-1].Final)
	}
	if got := string(AppendAbort(nil, 15000)); got != "ladder abort low_ms=15000\n" {
		t.Fatalf("abort line %q", got)
	}
}

// P3 is one run of the group form at n = 6 with byte 0 = 0x41.
func TestP3IsByte0x41AtN6(t *testing.T) {
	if P3Byte0 != 0x41 || P3Run != (LadderRun{6, [3]int{2, 4, 6}}) {
		t.Fatalf("P3 = byte 0 %#x, run %+v, want 0x41 and n=6 d=2,4,6", P3Byte0, P3Run)
	}
}

// The guard's table: an error aborts whatever low_ms came with it (the `err busy`
// arm the board has hit twice: a timeout, or a failure before any refresh), and a
// slow refresh without an error aborts above 2000 ms only.
func TestDriveAbortsTable(t *testing.T) {
	for _, c := range []struct {
		low   int
		err   error
		abort bool
		why   string
	}{
		{183, nil, false, "the gate run of the board"},
		{756, nil, false, "the longest sweep run"},
		{2000, nil, false, "exactly the limit"},
		{2001, nil, true, "one over the limit"},
		{15000, nil, true, "a long refresh"},
		{15000, uc8179.ErrBusy, true, "the 15 s timeout"},
		{500, uc8179.ErrBusy, true, "an error with a short low_ms must abort"},
		{0, uc8179.ErrBusy, true, "an error before any refresh (low_ms 0)"},
		{0, ErrGreyTest, true, "any error, not only uc8179.ErrBusy"},
	} {
		if got := DriveAborts(c.low, c.err); got != c.abort {
			t.Errorf("DriveAborts(%d, %v) = %v, want %v (%s)", c.low, c.err, got, c.abort, c.why)
		}
	}
}

var ErrGreyTest = errors.New("a table error")

// RunPlan stops the drive on an error whose low_ms is small, too.
func TestRunPlanAbortsOnAShortFailedRun(t *testing.T) {
	ran, aborts := fakeRun(func(s Step) (int, error) {
		if s.Kind == StepLadder && s.Run.N == 6 {
			return 400, uc8179.ErrBusy
		}
		return 300, nil
	})
	if len(aborts) != 1 || aborts[0] != 400 {
		t.Fatalf("aborts %v, want one with 400", aborts)
	}
	for _, s := range ran {
		if s.Kind == StepP3 || (s.Kind == StepLadder && s.Run.N > 6) {
			t.Fatalf("after a failed run at n = 6, %+v still ran", s)
		}
	}
}
