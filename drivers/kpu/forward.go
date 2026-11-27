package kpu

import (
	newkpu "github.com/itohio/EasyRobot/x/devices/k210/kpu"

	"github.com/itohio/EasyRobot/drivers/kpu/kmodel"
)

// This package's runtime now lives in x/devices/k210/kpu (the kmodel, compile and
// kgraph subpackages are still here). These are the names it has always had,
// kept so that the code that imports the old path builds unchanged. The types are
// aliases and the error sentinels are the same values (the same pointers, so
// errors.Is works across the two paths); the four functions are wrappers. The
// K210 name is in forward_k210.go.

type (
	Runner    = newkpu.Runner
	LayerTime = newkpu.LayerTime
)

var (
	ErrNoKPU   = newkpu.ErrNoKPU
	ErrTimeout = newkpu.ErrTimeout
	ErrAlign   = newkpu.ErrAlign
	ErrInput   = newkpu.ErrInput
	ErrBusy    = newkpu.ErrBusy
)

// New is kpu.New.
func New(m *kmodel.Model, main []byte) (*Runner, error) { return newkpu.New(m, main) }

// NewEmulated is kpu.NewEmulated.
func NewEmulated(m *kmodel.Model, main []byte) (*Runner, error) { return newkpu.NewEmulated(m, main) }

// AlignedCopy is kpu.AlignedCopy.
func AlignedCopy(b []byte) []byte { return newkpu.AlignedCopy(b) }

// LendMemory is kpu.LendMemory.
func LendMemory() ([]byte, error) { return newkpu.LendMemory() }
