package kmodel

import newkmodel "github.com/itohio/EasyRobot/x/devices/k210/kpu/kmodel"

// This package now lives in x/devices/k210/kpu/kmodel. These are the names it
// has always had, kept so that the code that imports the old path builds
// unchanged. The types are aliases (so are the methods on them); the constants
// are the same constants; the three error sentinels are the same values (the same
// pointers, so errors.Is works across the two paths); the seven functions are
// wrappers. Nothing forwarded is a copy.

type (
	Builder    = newkmodel.Builder
	BN         = newkmodel.BN
	ActSegment = newkmodel.ActSegment
	ConvParams = newkmodel.ConvParams
	LayerType  = newkmodel.LayerType
	Output     = newkmodel.Output
	Layer      = newkmodel.Layer
	Model      = newkmodel.Model
	Conv       = newkmodel.Conv
	Quant      = newkmodel.Quant
	GAP        = newkmodel.GAP
	Padding    = newkmodel.Padding
	Upload     = newkmodel.Upload
	Args       = newkmodel.Args
	Layout     = newkmodel.Layout
)

const (
	FlagMainMemOut      = newkmodel.FlagMainMemOut
	MaxInputRows        = newkmodel.MaxInputRows
	GlobalAveragePool2D = newkmodel.GlobalAveragePool2D
	Quantize            = newkmodel.Quantize
	Dequantize          = newkmodel.Dequantize
	K210Conv            = newkmodel.K210Conv
	K210AddPadding      = newkmodel.K210AddPadding
	K210RemovePadding   = newkmodel.K210RemovePadding
	K210Upload          = newkmodel.K210Upload
	RAMSize             = newkmodel.RAMSize
)

var (
	ErrFormat      = newkmodel.ErrFormat
	ErrVersion     = newkmodel.ErrVersion
	ErrUnsupported = newkmodel.ErrUnsupported
)

// NewBuilder is kmodel.NewBuilder.
func NewBuilder(eightBit bool, maxStart uint32) *Builder {
	return newkmodel.NewBuilder(eightBit, maxStart)
}

// EncodeBN is kmodel.EncodeBN.
func EncodeBN(bn []BN) ([]byte, error) { return newkmodel.EncodeBN(bn) }

// EncodeAct is kmodel.EncodeAct.
func EncodeAct(act [16]ActSegment) ([]byte, error) { return newkmodel.EncodeAct(act) }

// Parse is kmodel.Parse.
func Parse(data []byte) (*Model, error) { return newkmodel.Parse(data) }

// NewArgs is kmodel.NewArgs.
func NewArgs() Args { return newkmodel.NewArgs() }

// UploadLayout is kmodel.UploadLayout.
func UploadLayout(w, h int) Layout { return newkmodel.UploadLayout(w, h) }

// EncodeWeights is kmodel.EncodeWeights.
func EncodeWeights(w []uint16, k, ic, oc int, depthwise, eightBit bool) ([]byte, error) {
	return newkmodel.EncodeWeights(w, k, ic, oc, depthwise, eightBit)
}
