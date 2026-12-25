package ladder

// The order the ladder firmware runs (PANEL-LADDER-3), as data, so that a test
// pins it and cmd/ladder only executes it.

// StepKind is one thing the firmware does.
type StepKind uint8

const (
	// StepClearBlack is a step: a GC full refresh to black. It is the zero StepKind.
	StepClearBlack StepKind = iota // a GC full refresh to black
	// StepClearWhite is a step: a GC full refresh to white.
	StepClearWhite // a GC full refresh to white
	// StepHoldWhite is a step: a white page held for the camera (the retention check); the firmware clears to white,
	// announces it and sleeps for its hold time (20 s in the plan's comment).
	StepHoldWhite // a white page held 20 s for the camera (retention)
	// StepHoldBlack is a step: a black page held for the camera (the retention check); the firmware clears to black,
	// announces it and sleeps for its hold time.
	StepHoldBlack // a black page held 20 s for the camera (retention)
	// StepRate is a step: one frame-rate probe run at the Step's FRS.
	StepRate // one frame-rate probe run at FRS
	// StepLadder is a step: one ladder run, the Step's Run: a base page, the update, a hold and a white clear.
	StepLadder // one ladder run: base page, update, hold, white clear
	// StepP3 is a step: one refresh of the group form with byte 0 set to P3Byte0, using P3Run.
	StepP3 // one refresh of the group form with byte 0 = P3Byte0
)

// Step is one step with its parameters.
type Step struct {
	Kind  StepKind
	FRS   byte      // StepRate
	Run   LadderRun // StepLadder
	Final bool      // a step of the final retention block, which an abort goes straight to
}

// P3Byte0 and P3Run are the P3 probe: the ladder's tables in the group form with
// a byte 0 of 0x41, at n = 6 (PANEL-GRAY-6, section 3).
const P3Byte0 = 0x41

// P3Run is the LadderRun of the P3 probe: 6 frames in all, with drive 2, 4 and 6 for bands B, C and D.
var P3Run = LadderRun{6, [3]int{2, 4, 6}}

// LadderPlan is the whole firmware run: a retention block (a black and a white
// GC clear, a white page held, a black page held, a white clear); the gate run,
// the sweep's n = 1 alone, which tells the two readings of byte 0 apart in one
// refresh; the probe at the five FRS, each followed by a white clear because its
// drive is one-way; the rest of the sweep; P3 and its white clear; the retention
// block again (Final). There is no vendor reference run.
func LadderPlan() []Step {
	retention := func(final bool) []Step {
		return []Step{{Kind: StepClearBlack, Final: final}, {Kind: StepClearWhite, Final: final}, {Kind: StepHoldWhite, Final: final}, {Kind: StepHoldBlack, Final: final}, {Kind: StepClearWhite, Final: final}}
	}
	plan := retention(false)
	plan = append(plan, Step{Kind: StepLadder, Run: LadderRuns[0]})
	for _, frs := range RateFRS {
		plan = append(plan, Step{Kind: StepRate, FRS: frs}, Step{Kind: StepClearWhite})
	}
	for _, r := range LadderRuns[1:] {
		plan = append(plan, Step{Kind: StepLadder, Run: r})
	}
	plan = append(plan, Step{Kind: StepP3}, Step{Kind: StepClearWhite})
	return append(plan, retention(true)...)
}

// AbortLowMs is the drive guard's limit: a probe or ladder run that takes
// longer (BUSY low for more than this many ms) or fails stops the drive.
const AbortLowMs = 2000

// DriveAborts reports whether a run's answer stops the drive: an error, or a
// refresh longer than AbortLowMs. The expected runs take 200 to 600 ms; a long
// one means a table is read in the long unit (PANEL-GRAY-6).
func DriveAborts(lowMs int, err error) bool { return err != nil || lowMs > AbortLowMs }

// RunPlan executes plan: run does one step and returns the BUSY low time and
// error of a refresh (zero for steps that have none). The drive guard: after a
// probe or ladder run for which DriveAborts is true, abort is called once with
// its low_ms and every later step is skipped except the Final retention block.
// P3 is exempt: its answer is never judged, and an abort before it skips it.
func RunPlan(plan []Step, run func(Step) (lowMs int, err error), abort func(lowMs int)) {
	aborted := false
	for _, s := range plan {
		if aborted && !s.Final {
			continue
		}
		low, err := run(s)
		if !aborted && (s.Kind == StepRate || s.Kind == StepLadder) && DriveAborts(low, err) {
			aborted = true
			abort(low)
		}
	}
}
