package kgraph

import (
	newkgraph "github.com/itohio/EasyRobot/x/devices/k210/kpu/kgraph"
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
)

// This package now lives in x/devices/k210/kpu/kgraph. These are the names it
// has always had, kept so that the code that imports the old path builds
// unchanged. The types are aliases (so are the methods on them); Align is the
// same constant; the six error sentinels are the same values (the same pointers,
// so errors.Is works across the two paths); the seven functions are wrappers.
// Nothing forwarded is a copy.

type (
	RunnerFunc = newkgraph.RunnerFunc
	Backend    = newkgraph.Backend
	Segment    = newkgraph.Segment
	Extra      = newkgraph.Extra
	File       = newkgraph.File
)

const Align = newkgraph.Align

var (
	ErrFormat      = newkgraph.ErrFormat
	ErrVersion     = newkgraph.ErrVersion
	ErrChecksum    = newkgraph.ErrChecksum
	ErrAlign       = newkgraph.ErrAlign
	ErrByteOrder   = newkgraph.ErrByteOrder
	ErrUnsupported = newkgraph.ErrUnsupported
)

// NewBackend is kgraph.NewBackend.
func NewBackend(f *File, newRunner RunnerFunc) (*Backend, error) {
	return newkgraph.NewBackend(f, newRunner)
}

// ToCHW is kgraph.ToCHW.
func ToCHW(chw []byte, src []int8, hw, c int) { newkgraph.ToCHW(chw, src, hw, c) }

// FromCHW is kgraph.FromCHW.
func FromCHW(dst []int8, chw []byte, hw, c int) { newkgraph.FromCHW(dst, chw, hw, c) }

// Encode is kgraph.Encode.
func Encode(g *qnet.Graph, segs []Segment, extras ...Extra) ([]byte, error) {
	return newkgraph.Encode(g, segs, extras...)
}

// Float32s is kgraph.Float32s.
func Float32s(v []float32) []byte { return newkgraph.Float32s(v) }

// ReadFloat32s is kgraph.ReadFloat32s.
func ReadFloat32s(b []byte) (v []float32, ok bool) { return newkgraph.ReadFloat32s(b) }

// Parse is kgraph.Parse.
func Parse(data []byte) (*File, error) { return newkgraph.Parse(data) }
