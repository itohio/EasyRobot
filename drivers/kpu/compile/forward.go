package compile

import (
	newcompile "github.com/itohio/EasyRobot/x/devices/k210/kpu/compile"
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
)

// This package now lives in x/devices/k210/kpu/compile. These are the names it
// has always had, kept so that the code that imports the old path builds
// unchanged. The types are aliases (so are the methods on them); MinSide is the
// same constant; the two error sentinels are the same values (the same pointers,
// so errors.Is works across the two paths); the nine functions are wrappers.
// Nothing forwarded is a copy.

type (
	RunnerFunc = newcompile.RunnerFunc
	Group      = newcompile.Group
	Mode       = newcompile.Mode
	Segment    = newcompile.Segment
	Backend    = newcompile.Backend
	Conv       = newcompile.Conv
	Fuse       = newcompile.Fuse
	Info       = newcompile.Info
)

const MinSide = newcompile.MinSide

var (
	ErrSegment     = newcompile.ErrSegment
	ErrUnsupported = newcompile.ErrUnsupported
)

// Compile is compile.Compile.
func Compile(g *qnet.Graph, newRunner RunnerFunc) (*Backend, error) {
	return newcompile.Compile(g, newRunner)
}

// Sampler is compile.Sampler.
func Sampler(l *qnet.Layer) qnet.Layer { return newcompile.Sampler(l) }

// LowerConv is compile.LowerConv.
func LowerConv(l *qnet.Layer, src, dst uint32) (Conv, error) {
	return newcompile.LowerConv(l, src, dst)
}

// Lower is compile.Lower.
func Lower(l *qnet.Layer, f Fuse, src, dst uint32) (Conv, error) {
	return newcompile.Lower(l, f, src, dst)
}

// Kmodel is compile.Kmodel.
func Kmodel(g *qnet.Graph) ([]byte, Info, error) { return newcompile.Kmodel(g) }

// Reason is compile.Reason.
func Reason(g *qnet.Graph, i int) error { return newcompile.Reason(g, i) }

// Cut is compile.Cut.
func Cut(g *qnet.Graph, last int) (*qnet.Graph, error) { return newcompile.Cut(g, last) }

// Resize is compile.Resize.
func Resize(g *qnet.Graph, h, w int) (*qnet.Graph, error) { return newcompile.Resize(g, h, w) }

// ResizeAligned is compile.ResizeAligned.
func ResizeAligned(g *qnet.Graph, h, w int) (*qnet.Graph, error) {
	return newcompile.ResizeAligned(g, h, w)
}
