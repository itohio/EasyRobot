package tx

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/crsf"
)

// Errors of the command API. Each wraps a sentinel of package devices, so
// callers can test either.
var (
	ErrNotRunning      = fmt.Errorf("crsf/tx: module not running: %w", devices.ErrInvalidState)
	ErrNotReady        = fmt.Errorf("crsf/tx: module not ready: %w", devices.ErrInvalidState)
	ErrBusy            = fmt.Errorf("crsf/tx: another request is in progress: %w", devices.ErrInvalidState)
	ErrCommandNotFound = fmt.Errorf("crsf/tx: command not found: %w", devices.ErrInvalidValue)
	ErrCommandTimeout  = fmt.Errorf("crsf/tx: command timed out: %w", devices.ErrTimeout)
)

var errNotImplemented = errors.New("not implemented")

// WithCommandTimeout bounds a whole RunCommand.
func WithCommandTimeout(d time.Duration) ModuleOption { return func(m *Module) {} }

// WithRetryInterval sets when an unanswered parameter request is resent.
func WithRetryInterval(d time.Duration) ModuleOption { return func(m *Module) {} }

// WithProbeTimeout bounds a Module.Probe and a standalone Probe.
func WithProbeTimeout(d time.Duration) ModuleOption { return func(m *Module) {} }

// Bind makes the TX module enter bind mode.
func (m *Module) Bind(ctx context.Context) error { return errNotImplemented }

// RunCommand runs the module's command parameter called name.
func (m *Module) RunCommand(ctx context.Context, name string) error { return errNotImplemented }

// Probe asks the running module for a fresh device info.
func (m *Module) Probe(ctx context.Context) (crsf.DeviceInfo, error) {
	return crsf.DeviceInfo{}, errNotImplemented
}

// Probe asks the module on port for its device info without running it.
func Probe(ctx context.Context, port Port, opts ...ModuleOption) (crsf.DeviceInfo, error) {
	return crsf.DeviceInfo{}, errNotImplemented
}
