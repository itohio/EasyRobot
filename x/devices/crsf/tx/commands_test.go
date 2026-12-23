package tx

import (
	"bytes"
	"context"
	"encoding/hex"
	"errors"
	"net"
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

// drive steps the clock until the call finished and returns its error. Every
// step is one RC period: either an RC frame or the control frame that takes its
// slot. RC frames that arrive meanwhile are counted.
func (r *rig) drive(errc <-chan error, max int) (err error, rcFrames int) {
	r.t.Helper()
	for i := 0; i < max; i++ {
		select {
		case err := <-errc:
			return err, rcFrames
		default:
		}
		r.clock.Step(r.t)
		until(r.t, "iteration to finish", func() bool { return r.clock.isArmed() || r.ended.Load() })
		for {
			select {
			case <-r.sim.RC():
				rcFrames++
				continue
			default:
			}
			break
		}
	}
	select {
	case err := <-errc:
		return err, rcFrames
	case <-time.After(guard):
		r.t.Fatalf("call still running after %d steps", max)
		return nil, rcFrames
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
	errc := call(func() error { return r.m.RunCommand(context.Background(), elrssim.CommandUpdate) })
	err, rc := r.drive(errc, 400)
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
	// RC pacing continues during the walk: only the slots that carried a
	// request are not RC frames.
	if rc == 0 {
		t.Error("no RC frame between the walk's requests: pacing stopped")
	}
}

func TestRunCommandWithoutConfirmation(t *testing.T) {
	r := newRig(t, nil, centered())
	r.waitReady()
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
	r.sim.MuteParams(true)
	ctx, cancel := context.WithCancel(context.Background())
	first := call(func() error { return r.m.RunCommand(ctx, elrssim.CommandUpdate) })
	// Wait until the loop has taken the request: a second one is refused.
	var err error
	until(t, "second request refused", func() bool {
		err = r.m.RunCommand(context.Background(), elrssim.CommandReboot)
		return errors.Is(err, ErrBusy)
	})
	if !errors.Is(err, devices.ErrInvalidState) {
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
	r.sim.MuteParams(true)
	errc := call(func() error { return r.m.RunCommand(context.Background(), elrssim.CommandUpdate) })
	until(t, "request taken", func() bool { return errors.Is(r.m.Bind(context.Background()), ErrBusy) })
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
