package tx

import (
	"bytes"
	"context"
	"encoding/hex"
	"errors"
	"net"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/crsf"
	"github.com/itohio/EasyRobot/x/devices/crsf/tx/elrssim"
)

// call runs f in a goroutine and returns the channel its error arrives on.
func call(f func() error) <-chan error {
	ch := make(chan error, 1)
	go func() { ch <- f() }()
	return ch
}

// maxIdleSteps and maxIdlePolls are counts, not times: how many steps a call
// may wait for the module to take its request, and how many polls the finished
// call may need to hand over its error. They only catch a rig that is stuck.
const (
	maxIdleSteps = 20000
	maxIdlePolls = 1_000_000
)

// drive steps the clock until the call finished and returns its error and the
// number of steps taken. Every step is one RC period (a request frame takes the
// RC slot when there is one to send); drive fails if two steps are not exactly
// one default period apart, which would mean the pacing stalled or burst.
// After each step it waits for the simulator to answer, so the number of steps
// a call takes does not depend on how fast the simulator's goroutines run.
// The call runs in its own goroutine and the module takes its request whenever
// that goroutine gets to run: steps before the module sends its first control
// frame are only waiting for that and do not count towards max, which bounds
// the steps of the exchange itself.
func (r *rig) drive(errc <-chan error, max int) (error, int) {
	r.t.Helper()
	steps, exchange := 0, 0
	taken := false
	ctrl := r.m.Stats().CtrlSent
	prev := r.clock.Peek()
	for taken && exchange < max || !taken && steps < maxIdleSteps {
		select {
		case err := <-errc:
			return err, steps
		default:
		}
		now := r.clock.Step(r.t)
		steps++
		if gap := now.Sub(prev); gap != DefaultPeriod && gap != 0 {
			r.t.Fatalf("step %d: %v after the previous one, want the %v period", steps, gap, DefaultPeriod)
		}
		prev = now
		until(r.t, "iteration to finish", func() bool { return r.clock.isArmed() || r.ended.Load() })
		r.settle()
		if !taken && r.m.Stats().CtrlSent != ctrl {
			taken = true
		}
		if taken {
			exchange++
		}
		for {
			select {
			case <-r.sim.RC():
				continue
			default:
			}
			break
		}
	}
	// The simulator has answered everything, so a call that can finish has
	// finished; its error only has to cross one goroutine.
	for i := 0; i < maxIdlePolls; i++ {
		select {
		case err := <-errc:
			return err, steps
		default:
			runtime.Gosched()
		}
	}
	if !taken {
		r.t.Fatalf("the module did not take the request in %d steps", steps)
	}
	r.t.Fatalf("call still running after %d steps of the exchange", max)
	return nil, steps
}

// stepUntilRequestSent steps the clock until the module has sent its first
// parameter read, which proves the loop took the pending request.
func (r *rig) stepUntilRequestSent() {
	r.t.Helper()
	for i := 0; len(r.sim.ParamReads()) == 0; i++ {
		if i == maxIdleSteps {
			r.t.Fatalf("no parameter read after %d steps", i)
		}
		r.clock.Step(r.t)
		until(r.t, "iteration to finish", func() bool { return r.clock.isArmed() || r.ended.Load() })
		r.settle()
		select {
		case <-r.sim.RC():
		default:
		}
	}
}

func TestBindSendsTheGoldenFrameInTheNextSlot(t *testing.T) {
	r := newRig(t, nil, centered())
	r.waitReady()
	r.rc()
	prev := r.clock.Peek()
	errc := call(func() error { return r.m.Bind(context.Background()) })
	if err, _ := r.drive(errc, 50); err != nil {
		t.Fatalf("Bind: %v", err)
	}
	until(t, "bind frame at the module", func() bool { return len(r.sim.BindFrames()) == 1 })
	if got := hex.EncodeToString(r.sim.BindFrames()[0]); got != "ee0632eeea10018e" {
		t.Fatalf("bind frame %s, want ee0632eeea10018e", got)
	}
	// The control frame takes one RC slot; the schedule does not move.
	now, _ := r.stepRC()
	if now.Sub(prev)%(4*time.Millisecond) != 0 {
		t.Fatalf("RC frame at %v after the first, not on the 4 ms grid", now.Sub(prev))
	}
}

func TestBindNeedsAReadyRunningModule(t *testing.T) {
	// Not running at all.
	a, b := net.Pipe()
	defer a.Close()
	defer b.Close()
	m := NewModule(&connPort{Conn: a}, centered(), nil)
	err := m.Bind(context.Background())
	if !errors.Is(err, ErrNotRunning) || !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("Bind before Run: %v", err)
	}

	// Running but the module never answered.
	r := newRig(t, []elrssim.Option{elrssim.Muted()}, centered())
	until(t, "first ping", func() bool { return r.sim.Pings() >= 1 })
	err = r.m.Bind(context.Background())
	if !errors.Is(err, ErrNotReady) || !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("Bind while connecting: %v", err)
	}
	if len(r.sim.BindFrames()) != 0 {
		t.Fatal("bind frame sent to a module that never answered")
	}
}

func TestRunCommandWalksTheTreeConfirmsAndCompletes(t *testing.T) {
	r := newRig(t, nil, centered())
	r.waitReady()
	r.rc()
	until(t, "first RC frame counted", func() bool { return r.m.Stats().RCSent >= 1 })
	before := r.m.Stats()
	errc := call(func() error { return r.m.RunCommand(context.Background(), elrssim.CommandUpdate) })
	err, steps := r.drive(errc, 400)
	if err != nil {
		t.Fatalf("RunCommand: %v", err)
	}
	if r.sim.Clicks(elrssim.CommandUpdate) != 1 || r.sim.Confirms(elrssim.CommandUpdate) != 1 {
		t.Fatalf("clicks %d confirms %d, want 1 and 1", r.sim.Clicks(elrssim.CommandUpdate), r.sim.Confirms(elrssim.CommandUpdate))
	}
	if r.sim.Clicks(elrssim.CommandBind) != 0 || r.sim.Clicks(elrssim.CommandReboot) != 0 {
		t.Fatal("a different command was clicked")
	}
	// The walk read fields 1..5 in order and both chunks of the two-chunk
	// entry (field 2).
	var seq []elrssim.ParamRead
	for _, pr := range r.sim.ParamReads() {
		if len(seq) == 0 || seq[len(seq)-1] != pr {
			seq = append(seq, pr)
		}
	}
	pr := func(f, c uint8) elrssim.ParamRead { return elrssim.ParamRead{Field: f, Chunk: c} }
	want := []elrssim.ParamRead{pr(1, 0), pr(2, 0), pr(2, 1), pr(3, 0), pr(4, 0), pr(5, 0)}
	if len(seq) < len(want) {
		t.Fatalf("reads %v, want to start with %v", seq, want)
	}
	for i, w := range want {
		if seq[i] != w {
			t.Fatalf("read %d = %v, want %v (all %v)", i, seq[i], w, seq)
		}
	}
	// RC pacing continues during the walk: every period is a slot, filled by
	// the request when there is one and by an RC frame otherwise. Nothing is
	// skipped and nothing is added.
	until(t, "stats published", func() bool {
		st := r.m.Stats()
		return st.RCSent+st.CtrlSent >= before.RCSent+before.CtrlSent+uint32(steps)
	})
	st := r.m.Stats()
	if got := st.RCSent + st.CtrlSent - before.RCSent - before.CtrlSent; got != uint32(steps) {
		t.Errorf("%d frames written in %d periods", got, steps)
	}
	if st.CtrlSent-before.CtrlSent < 8 {
		t.Errorf("only %d control frames for a walk of 6 fields, 7 reads, click and confirm", st.CtrlSent-before.CtrlSent)
	}
}

// The simulator answers later than the clock is stepped: the call must still
// complete, because the test waits on the simulator and not on a step count.
func TestRunCommandWithASlowSimulator(t *testing.T) {
	r := newRigLagged(t, 5*time.Millisecond, nil, centered())
	r.waitReady()
	r.rc()
	errc := call(func() error { return r.m.RunCommand(context.Background(), elrssim.CommandUpdate) })
	if err, _ := r.drive(errc, 400); err != nil {
		t.Fatalf("RunCommand: %v", err)
	}
	if r.sim.Clicks(elrssim.CommandUpdate) != 1 || r.sim.Confirms(elrssim.CommandUpdate) != 1 {
		t.Fatalf("clicks %d confirms %d, want 1 and 1", r.sim.Clicks(elrssim.CommandUpdate), r.sim.Confirms(elrssim.CommandUpdate))
	}
}

func TestRunCommandWithoutConfirmation(t *testing.T) {
	r := newRig(t, nil, centered())
	r.waitReady()
	r.rc()
	errc := call(func() error { return r.m.RunCommand(context.Background(), elrssim.CommandReboot) })
	if err, _ := r.drive(errc, 400); err != nil {
		t.Fatalf("RunCommand: %v", err)
	}
	if r.sim.Clicks(elrssim.CommandReboot) != 1 || r.sim.Confirms(elrssim.CommandReboot) != 0 {
		t.Fatalf("clicks %d confirms %d, want 1 and 0", r.sim.Clicks(elrssim.CommandReboot), r.sim.Confirms(elrssim.CommandReboot))
	}
}

// The confirmation question does not fit one frame: the module sends the rest
// when the handset queries for it.
func TestRunCommandReadsAMultiChunkStatus(t *testing.T) {
	r := newRig(t, nil, centered())
	r.waitReady()
	r.rc()
	errc := call(func() error { return r.m.RunCommand(context.Background(), elrssim.CommandLongConfirm) })
	if err, _ := r.drive(errc, 600); err != nil {
		t.Fatalf("RunCommand: %v", err)
	}
	if r.sim.Confirms(elrssim.CommandLongConfirm) != 1 {
		t.Fatalf("confirms %d, want 1", r.sim.Confirms(elrssim.CommandLongConfirm))
	}
}

func TestRunCommandUnknownNameIsNotFound(t *testing.T) {
	r := newRig(t, nil, centered())
	r.waitReady()
	r.rc()
	errc := call(func() error { return r.m.RunCommand(context.Background(), "No Such Command") })
	err, _ := r.drive(errc, 600)
	if !errors.Is(err, ErrCommandNotFound) || !errors.Is(err, devices.ErrInvalidValue) {
		t.Fatalf("got %v, want ErrCommandNotFound wrapping devices.ErrInvalidValue", err)
	}
	if msg := err.Error(); !strings.Contains(msg, "ELRS TX") || !strings.Contains(msg, "No Such Command") {
		t.Errorf("error %q does not name the device and the command", msg)
	}
	for _, name := range []string{elrssim.CommandBind, elrssim.CommandReboot, elrssim.CommandUpdate, elrssim.CommandLongConfirm} {
		if r.sim.Clicks(name) != 0 {
			t.Errorf("%s clicked during a failed lookup", name)
		}
	}
	// A folder or info entry of the same name is not a command.
	errc = call(func() error { return r.m.RunCommand(context.Background(), "Notes") })
	if err, _ := r.drive(errc, 600); !errors.Is(err, ErrCommandNotFound) {
		t.Fatalf("info entry run as a command: %v", err)
	}
}

func TestRunCommandTimesOutWhenTheModuleStopsAnswering(t *testing.T) {
	r := newRig(t, nil, centered(), WithCommandTimeout(time.Second), WithRetryInterval(100*time.Millisecond))
	r.waitReady()
	r.rc() // the first frame goes out at once; after it the timer is armed for the grid
	r.sim.MuteParams(true)
	errc := call(func() error { return r.m.RunCommand(context.Background(), elrssim.CommandUpdate) })
	err, _ := r.drive(errc, 600)
	if !errors.Is(err, ErrCommandTimeout) || !errors.Is(err, devices.ErrTimeout) {
		t.Fatalf("got %v, want ErrCommandTimeout wrapping devices.ErrTimeout", err)
	}
	if n := len(r.sim.ParamReads()); n < 3 {
		t.Errorf("%d reads, want the unanswered request to be resent", n)
	}
	// The module is usable afterwards.
	r.sim.MuteParams(false)
	errc = call(func() error { return r.m.RunCommand(context.Background(), elrssim.CommandReboot) })
	if err, _ := r.drive(errc, 600); err != nil {
		t.Fatalf("RunCommand after a timeout: %v", err)
	}
}

func TestOneRequestAtATimeAndCancel(t *testing.T) {
	r := newRig(t, nil, centered())
	r.waitReady()
	r.rc() // the first frame goes out at once; after it the timer is armed for the grid
	r.sim.MuteParams(true)
	ctx, cancel := context.WithCancel(context.Background())
	first := call(func() error { return r.m.RunCommand(ctx, elrssim.CommandUpdate) })
	r.stepUntilRequestSent()
	// The loop holds the request: a second one is refused.
	err := r.m.RunCommand(context.Background(), elrssim.CommandReboot)
	if !errors.Is(err, ErrBusy) || !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("busy error %v does not wrap devices.ErrInvalidState", err)
	}
	cancel()
	select {
	case err := <-first:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled call returned %v", err)
		}
	case <-time.After(guard):
		t.Fatal("cancelled call did not return")
	}
	// The slot is free again.
	r.sim.MuteParams(false)
	errc := call(func() error { return r.m.RunCommand(context.Background(), elrssim.CommandReboot) })
	if err, _ := r.drive(errc, 600); err != nil {
		t.Fatalf("RunCommand after cancel: %v", err)
	}
}

func TestPendingRequestFailsWhenRunEnds(t *testing.T) {
	r := newRig(t, nil, centered())
	r.waitReady()
	r.rc() // the first frame goes out at once; after it the timer is armed for the grid
	r.sim.MuteParams(true)
	errc := call(func() error { return r.m.RunCommand(context.Background(), elrssim.CommandUpdate) })
	r.stepUntilRequestSent()
	r.cancel()
	select {
	case err := <-errc:
		if !errors.Is(err, ErrNotRunning) {
			t.Fatalf("got %v, want ErrNotRunning", err)
		}
	case <-time.After(guard):
		t.Fatal("pending call not released when Run ended")
	}
}

func TestModuleProbeNeedsAFreshAnswer(t *testing.T) {
	r := newRig(t, nil, centered(), WithProbeTimeout(time.Second))
	r.waitReady()
	r.rc()
	// The info the module sent while connecting is not an answer.
	r.sim.Mute()
	errc := call(func() error { _, err := r.m.Probe(context.Background()); return err })
	err, _ := r.drive(errc, 600)
	if !errors.Is(err, devices.ErrTimeout) {
		t.Fatalf("probe of a silent module: %v, want a timeout", err)
	}
	r.sim.Unmute()
	type res struct {
		di  crsf.DeviceInfo
		err error
	}
	ch := make(chan res, 1)
	go func() { di, err := r.m.Probe(context.Background()); ch <- res{di, err} }()
	var got res
	for done := false; !done; {
		select {
		case got = <-ch:
			done = true
		default:
			r.clock.Step(t)
			until(t, "iteration", func() bool { return r.clock.isArmed() })
			r.settle()
			select {
			case <-r.sim.RC():
			default:
			}
		}
	}
	if got.err != nil || got.di.Name != "ELRS TX" || got.di.SoftwareVersionString() != "3.5.6" {
		t.Fatalf("probe %+v %v", got.di, got.err)
	}
}

type probeRig struct {
	clock *fakeClock
	sim   *elrssim.Module
	port  Port
	conns [2]net.Conn
}

func newProbeRig(t *testing.T, simOpts ...elrssim.Option) *probeRig {
	t.Helper()
	a, b := net.Pipe()
	p := &probeRig{clock: newFakeClock(), sim: elrssim.New("ELRS TX", simOpts...), port: &connPort{Conn: a}, conns: [2]net.Conn{a, b}}
	go p.sim.Serve(b)
	t.Cleanup(func() { a.Close(); b.Close() })
	return p
}

func TestProbeOfASilentModuleTimesOut(t *testing.T) {
	p := newProbeRig(t, elrssim.Muted())
	done := make(chan error, 1)
	go func() {
		_, err := Probe(context.Background(), p.port, WithClock(p.clock), WithReadPoll(time.Millisecond))
		done <- err
	}()
	var err error
	for i := 0; i < 40 && err == nil; i++ {
		select {
		case err = <-done:
			continue
		default:
		}
		p.clock.Step(t)
		until(t, "iteration", func() bool { return p.clock.isArmed() || len(done) > 0 })
	}
	if err == nil {
		select {
		case err = <-done:
		case <-time.After(guard):
			t.Fatal("Probe did not return")
		}
	}
	if !errors.Is(err, devices.ErrTimeout) || !errors.Is(err, ErrNoDevice) {
		t.Fatalf("got %v, want ErrNoDevice wrapping devices.ErrTimeout", err)
	}
	if p.sim.Pings() < 10 {
		t.Errorf("%d pings in 3 s of simulated time, want about 12", p.sim.Pings())
	}
	if p.sim.RCFrames() != 0 {
		t.Error("a probe sent RC frames")
	}
}

func TestProbeReturnsTheDeviceInfoWithItsVersion(t *testing.T) {
	p := newProbeRig(t)
	type res struct {
		di  crsf.DeviceInfo
		err error
	}
	ch := make(chan res, 1)
	go func() {
		di, err := Probe(context.Background(), p.port, WithClock(p.clock), WithReadPoll(time.Millisecond))
		ch <- res{di, err}
	}()
	var got res
	select {
	case got = <-ch:
	case <-time.After(guard):
		t.Fatal("Probe did not return")
	}
	if got.err != nil {
		t.Fatal(got.err)
	}
	if got.di.Name != "ELRS TX" || got.di.SoftwareVersionString() != "3.5.6" || got.di.ParamCount != elrssim.FieldCount {
		t.Fatalf("device info %+v", got.di)
	}
	if p.sim.RCFrames() != 0 || p.sim.Pings() != 1 {
		t.Errorf("rc %d pings %d, want 0 and 1", p.sim.RCFrames(), p.sim.Pings())
	}
	if !bytes.Equal([]byte(got.di.Name), []byte("ELRS TX")) {
		t.Fatal("name")
	}
}
