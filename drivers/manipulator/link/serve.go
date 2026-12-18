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

// Serve delivers the host's config and target messages and the control ticks to h, one at a time, until ctx ends or a
// route closes. dropped counts messages of the wrong type.
func Serve(ctx context.Context, config, target <-chan proto.Message, tick <-chan time.Time, h Handler) (dropped uint32, err error) {
	for {
		select {
		case <-ctx.Done():
			return dropped, ctx.Err()
		case m := <-config:
			h.Config(m.(*types.ManipulatorConfig))
		case m := <-target:
			h.Target(m.(*types.ManipulatorTarget))
		case <-tick:
			h.Tick()
		}
	}
}

// Serve delivers the arm's routes and the control ticks to h: see the package function.
func (a *Arm) Serve(ctx context.Context, tick <-chan time.Time, h Handler) (dropped uint32, err error) {
	return Serve(ctx, a.Config.C(), a.Target.C(), tick, h)
}
