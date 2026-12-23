package tx

import (
	"context"
	"errors"

	"github.com/itohio/EasyRobot/x/devices/crsf"
)

// Red-commit stubs: signatures only, replaced by the implementations that
// follow. Nothing here is correct yet.

// StateSuspended is the state between Suspend and Resume.
const StateSuspended State = StateReady + 1

// EchoReplay is the extra capacity EchoFilter.Filter needs.
const EchoReplay = echoReplay

// EchoFilter is the exported echo filter.
type EchoFilter struct{ f echoFilter }

func (e *EchoFilter) Expect(frame []byte)          {}
func (e *EchoFilter) Reset()                       {}
func (e *EchoFilter) Pending() int                 { return 0 }
func (e *EchoFilter) Dropped() uint32              { return 0 }
func (e *EchoFilter) Filter(out, in []byte) []byte { return out }

var errStub = errors.New("not implemented")

func (m *Module) Suspend(ctx context.Context) error { return errStub }
func (m *Module) Resume(ctx context.Context) error  { return errStub }

var _ = crsf.MaxFrameSize
