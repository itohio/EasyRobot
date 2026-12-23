package tx

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/crsf/tx/elrssim"
)

// A module that was told to start a mode in which it no longer speaks CRSF
// (an update or Wi-Fi mode) goes silent on purpose. Suspend keeps the port
// session and stops what would end it: RC frames, the silence check.

// readyRig is a running module that is ready and has sent its first RC frame,
// so the timer is armed for the RC grid.
func readyRig(t *testing.T, opts ...ModuleOption) *rig {
	t.Helper()
	r := newRig(t, nil, centered(), opts...)
	r.waitReady()
	r.rc()
	return r
}

func TestSuspendedModuleSurvivesALongSilenceAndResumes(t *testing.T) {
	const silence = 500 * time.Millisecond
	r := readyRig(t, WithSilenceTimeout(silence))
	errc := call(func() error { return r.m.RunCommand(context.Background(), elrssim.CommandUpdate) })
	if err, _ := r.drive(errc, 400); err != nil {
		t.Fatalf("RunCommand: %v", err)
	}
	r.sim.Mute() // the module is in its mode and says nothing more
	if err := r.m.Suspend(context.Background()); err != nil {
		t.Fatalf("Suspend: %v", err)
	}
	until(t, "suspended state", func() bool { return r.m.State() == StateSuspended })
	if r.m.Ready() {
		t.Error("a suspended module reports Ready")
	}
	rcBefore := r.sim.RCFrames()
	start := r.clock.Peek()
	for i := 0; i < 3; i++ {
		r.clock.Step(t)
		until(t, "iteration to finish", func() bool { return r.clock.isArmed() || r.ended.Load() })
	}
	if r.ended.Load() {
		t.Fatalf("Run ended while suspended: %v", r.err)
	}
	if elapsed := r.clock.Peek().Sub(start); elapsed < 2*silence {
		t.Fatalf("only %v passed, the test must outlast the silence timeout (%v)", elapsed, silence)
	}
	if got := r.sim.RCFrames(); got != rcBefore {
		t.Fatalf("%d RC frames sent while suspended", got-rcBefore)
	}

	// Resume: RC frames again, and the silence check runs again.
	if err := r.m.Resume(context.Background()); err != nil {
		t.Fatalf("Resume: %v", err)
	}
	until(t, "ready again", func() bool { return r.m.Ready() })
	r.stepRC()
	if err := r.runUntilEnd(400); !errors.Is(err, ErrSilent) {
		t.Fatalf("a resumed module that stays silent ended with %v, want ErrSilent", err)
	}
}

func TestCancelEndsASuspendedRun(t *testing.T) {
	r := readyRig(t)
	if err := r.m.Suspend(context.Background()); err != nil {
		t.Fatalf("Suspend: %v", err)
	}
	until(t, "suspended state", func() bool { return r.m.State() == StateSuspended })
	r.cancel()
	r.waitDone()
	if r.err != nil {
		t.Fatalf("Run returned %v, want nil on cancel", r.err)
	}
}

func TestSuspendAndResumeRules(t *testing.T) {
	// Not ready: refused, naming the device state.
	r := newRig(t, []elrssim.Option{elrssim.Muted()}, centered())
	until(t, "first ping", func() bool { return r.sim.Pings() >= 1 })
	if err := r.m.Suspend(context.Background()); !errors.Is(err, ErrNotReady) || !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("Suspend while connecting: %v", err)
	}

	r = readyRig(t)
	// Idempotent both ways.
	if err := r.m.Resume(context.Background()); err != nil {
		t.Fatalf("Resume of a running module: %v", err)
	}
	for range 2 {
		if err := r.m.Suspend(context.Background()); err != nil {
			t.Fatalf("Suspend: %v", err)
		}
	}
	// A request needs a ready module: a suspended one refuses it.
	if err := r.m.Bind(context.Background()); !errors.Is(err, ErrNotReady) {
		t.Fatalf("Bind while suspended: %v", err)
	}
	if err := r.m.Resume(context.Background()); err != nil {
		t.Fatalf("Resume: %v", err)
	}
	if err := r.m.Resume(context.Background()); err != nil {
		t.Fatalf("second Resume: %v", err)
	}

	// Not while a command is open.
	r.sim.MuteParams(true)
	first := call(func() error { return r.m.RunCommand(context.Background(), elrssim.CommandUpdate) })
	r.stepUntilRequestSent()
	if err := r.m.Suspend(context.Background()); !errors.Is(err, ErrBusy) {
		t.Fatalf("Suspend during a command: %v", err)
	}
	r.cancel()
	select {
	case <-first:
	case <-time.After(guard):
		t.Fatal("pending command not released")
	}
	r.waitDone()
	if err := r.m.Suspend(context.Background()); !errors.Is(err, ErrNotRunning) {
		t.Fatalf("Suspend after Run ended: %v", err)
	}
}

// ExpressLRS names its Wi-Fi command differently across firmware versions; the
// caller lists every name it accepts and the first command in the module's
// parameter order that matches runs.
func TestRunCommandMatchesTheFirstOfSeveralNames(t *testing.T) {
	r := readyRig(t)
	names := []string{"No Such Command", elrssim.CommandUpdate, "Also Missing"}
	errc := call(func() error { return r.m.RunCommand(context.Background(), names...) })
	if err, _ := r.drive(errc, 600); err != nil {
		t.Fatalf("RunCommand: %v", err)
	}
	if r.sim.Clicks(elrssim.CommandUpdate) != 1 {
		t.Fatalf("Update Mode clicked %d times, want the second name to match", r.sim.Clicks(elrssim.CommandUpdate))
	}
}

func TestRunCommandTreeOrderDecidesWhenSeveralNamesMatch(t *testing.T) {
	r := readyRig(t)
	// Update Mode is listed first but Reboot Rx comes first in the tree.
	errc := call(func() error {
		return r.m.RunCommand(context.Background(), elrssim.CommandUpdate, elrssim.CommandReboot)
	})
	if err, _ := r.drive(errc, 600); err != nil {
		t.Fatalf("RunCommand: %v", err)
	}
	if r.sim.Clicks(elrssim.CommandReboot) != 1 || r.sim.Clicks(elrssim.CommandUpdate) != 0 {
		t.Fatalf("clicks: reboot %d, update %d; the command earliest in the tree must win", r.sim.Clicks(elrssim.CommandReboot), r.sim.Clicks(elrssim.CommandUpdate))
	}
}

func TestRunCommandNeedsAName(t *testing.T) {
	r := readyRig(t)
	// The call must fail at once; the deadline only keeps a broken one from
	// waiting for a clock nobody steps.
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	err := r.m.RunCommand(ctx)
	if !errors.Is(err, devices.ErrInvalidValue) {
		t.Fatalf("no name: %v, want a wrapped devices.ErrInvalidValue", err)
	}
	if n := len(r.sim.ParamReads()); n != 0 {
		t.Fatalf("%d parameter reads for a call with no name", n)
	}
}

func TestRunCommandNoneOfSeveralNamesIsNotFound(t *testing.T) {
	r := readyRig(t)
	errc := call(func() error { return r.m.RunCommand(context.Background(), "One", "Two") })
	err, _ := r.drive(errc, 600)
	if !errors.Is(err, ErrCommandNotFound) {
		t.Fatalf("got %v, want ErrCommandNotFound", err)
	}
}
