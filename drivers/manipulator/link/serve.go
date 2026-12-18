package link

import (
	"context"
	"errors"
	"time"

	"google.golang.org/protobuf/proto"

	types "github.com/itohio/EasyRobot/types/control"
)

// ErrClosed is what Serve returns when the config or the target route closes: the node was closed or its link failed.
var ErrClosed = errors.New("link: the dndm link closed")

// Handler is what the arm does with what Serve delivers.
type Handler interface {
	// Config applies a configuration the host sent.
	Config(*types.ManipulatorConfig)
	// Target applies a target the host sent.
	Target(*types.ManipulatorTarget)
	// Tick runs the arm's control step.
	Tick()
}

// Serve delivers the host's config and target messages and the control ticks to h, one at a time, until ctx ends (it
// returns ctx's error) or a route closes (it returns ErrClosed: the receive yields nil on a closed channel). A message of
// the wrong type is dropped and counted in dropped; the loop carries on. Serve allocates nothing.
func Serve(ctx context.Context, config, target <-chan proto.Message, tick <-chan time.Time, h Handler) (dropped uint32, err error) {
	for {
		select {
		case <-ctx.Done():
			return dropped, ctx.Err()
		case m, ok := <-config:
			if !ok {
				return dropped, ErrClosed
			}
			if c, ok := m.(*types.ManipulatorConfig); ok {
				h.Config(c)
			} else {
				dropped++
			}
		case m, ok := <-target:
			if !ok {
				return dropped, ErrClosed
			}
			if g, ok := m.(*types.ManipulatorTarget); ok {
				h.Target(g)
			} else {
				dropped++
			}
		case <-tick:
			h.Tick()
		}
	}
}

// Serve delivers the arm's routes and the control ticks to h: see the package function.
func (a *Arm) Serve(ctx context.Context, tick <-chan time.Time, h Handler) (dropped uint32, err error) {
	return Serve(ctx, a.Config.C(), a.Target.C(), tick, h)
}
