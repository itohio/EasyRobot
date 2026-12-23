package tx

import (
	"context"
	"errors"
)

// Stubs until Suspend and Resume are implemented.

// StateSuspended is the state between Suspend and Resume.
const StateSuspended State = StateReady + 1

var errStub = errors.New("not implemented")

func (m *Module) Suspend(ctx context.Context) error { return errStub }
func (m *Module) Resume(ctx context.Context) error  { return errStub }
