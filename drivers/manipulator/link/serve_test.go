package link

import (
	"context"
	"errors"
	"io"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/protobuf/proto"

	types "github.com/itohio/EasyRobot/types/control"
)

const (
	// serveDeadline bounds every wait for Serve to return or for a handler to be called.
	serveDeadline = 5 * time.Second
	// servePoll is the polling period of those waits.
	servePoll = 2 * time.Millisecond
)

// recorder is a Handler that counts what it is given.
type recorder struct {
	configs, targets, ticks atomic.Int32
}

func (r *recorder) Config(*types.ManipulatorConfig) { r.configs.Add(1) }
func (r *recorder) Target(*types.ManipulatorTarget) { r.targets.Add(1) }
func (r *recorder) Tick()                           { r.ticks.Add(1) }

// serveResult is what Serve returned, or the panic it died of.
type serveResult struct {
	dropped uint32
	err     error
	panic   any
}

// startServe runs Serve on its own goroutine and reports how it ended.
func startServe(ctx context.Context, config, target <-chan proto.Message, tick <-chan time.Time, h Handler) <-chan serveResult {
	out := make(chan serveResult, 1)
	go func() {
		var r serveResult
		defer func() {
			r.panic = recover()
			out <- r
		}()
		r.dropped, r.err = Serve(ctx, config, target, tick, h)
	}()
	return out
}

// ends waits for Serve to end and fails the test if it panicked or did not end in time.
func ends(t *testing.T, res <-chan serveResult) serveResult {
	t.Helper()
	select {
	case r := <-res:
		if r.panic != nil {
			t.Fatalf("Serve panicked: %v", r.panic)
		}
		return r
	case <-time.After(serveDeadline):
		t.Fatalf("Serve did not end within %v", serveDeadline)
		return serveResult{}
	}
}

// deliver sends v on ch, and fails the test if Serve has ended first (a send to a dead loop would block for good).
func deliver[T any](t *testing.T, res <-chan serveResult, ch chan<- T, v T) {
	t.Helper()
	select {
	case ch <- v:
	case r := <-res:
		t.Fatalf("Serve ended before taking a message: %v (panic %v)", r.err, r.panic)
	case <-time.After(serveDeadline):
		t.Fatalf("Serve took no message within %v", serveDeadline)
	}
}

// waitUntil polls cond until it holds or serveDeadline passes.
func waitUntil(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(serveDeadline)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("%s did not happen within %v", what, serveDeadline)
		}
		time.Sleep(servePoll)
	}
}

// When the host unplugs or reboots, dndm/edge closes the arm's routes. A receive on a closed channel yields nil: the arm must
// end its loop with ErrClosed, not panic on the message.
func TestServeEndsWhenTheConfigRouteCloses(t *testing.T) {
	config := make(chan proto.Message)
	target := make(chan proto.Message)
	res := startServe(context.Background(), config, target, nil, &recorder{})
	close(config)
	if r := ends(t, res); !errors.Is(r.err, ErrClosed) {
		t.Fatalf("Serve ended with %v, want %v", r.err, ErrClosed)
	}
}

func TestServeEndsWhenTheTargetRouteCloses(t *testing.T) {
	config := make(chan proto.Message)
	target := make(chan proto.Message)
	res := startServe(context.Background(), config, target, nil, &recorder{})
	close(target)
	if r := ends(t, res); !errors.Is(r.err, ErrClosed) {
		t.Fatalf("Serve ended with %v, want %v", r.err, ErrClosed)
	}
}

// A message of the wrong type is dropped and counted; the loop carries on with the next message and with its ticks.
func TestServeDropsAndCountsAMessageOfTheWrongType(t *testing.T) {
	config := make(chan proto.Message)
	target := make(chan proto.Message)
	tick := make(chan time.Time)
	rec := &recorder{}
	ctx, cancel := context.WithCancel(context.Background())
	res := startServe(ctx, config, target, tick, rec)

	deliver[proto.Message](t, res, config, &types.ManipulatorTarget{}) // not a ManipulatorConfig
	deliver[proto.Message](t, res, target, &types.ManipulatorConfig{}) // not a ManipulatorTarget
	deliver[proto.Message](t, res, config, &types.ManipulatorConfig{})
	deliver[proto.Message](t, res, target, &types.ManipulatorTarget{})
	deliver(t, res, tick, time.Now())
	waitUntil(t, "the good messages and the tick", func() bool {
		return rec.configs.Load() == 1 && rec.targets.Load() == 1 && rec.ticks.Load() == 1
	})
	cancel()
	r := ends(t, res)
	if r.dropped != 2 {
		t.Errorf("dropped = %d, want 2", r.dropped)
	}
	if !errors.Is(r.err, context.Canceled) {
		t.Errorf("Serve ended with %v, want %v", r.err, context.Canceled)
	}
}

// Through the real edge: closing the node, as a failed link does, ends Serve with ErrClosed, and a message the host sent
// before that is delivered first.
func TestServeEndsWhenTheNodeCloses(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var arm *Arm
	h, _, _ := connect(t, ctx, false, func(rw io.ReadWriter) armEnd {
		a, err := Open(rw, "easyrobot.manipulator", armPath)
		if err != nil {
			t.Fatal(err)
		}
		arm = a
		return armEnd{close: func() { a.Node.Close() }}
	})
	rec := &recorder{}
	res := startServe(ctx, arm.Config.C(), arm.Target.C(), nil, rec)

	hostSendUntilLinked(t, ctx, h.target, armTarget())
	waitUntil(t, "the target to reach the handler", func() bool { return rec.targets.Load() == 1 })

	arm.Node.Close()
	if r := ends(t, res); !errors.Is(r.err, ErrClosed) {
		t.Fatalf("Serve ended with %v, want %v", r.err, ErrClosed)
	}
}
