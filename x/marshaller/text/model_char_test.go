package text

import (
	"bytes"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/itohio/EasyRobot/x/marshaller/types"

	nntypes "github.com/itohio/EasyRobot/x/math/nn/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/eager"
)

type fakeLayer struct {
	nntypes.Layer
	name    string
	in, out tensor.Tensor
	params  map[nntypes.ParamIndex]nntypes.Parameter
}

func (l fakeLayer) Name() string                                         { return l.name }
func (l fakeLayer) Input() tensor.Tensor                                 { return l.in }
func (l fakeLayer) Output() tensor.Tensor                                { return l.out }
func (l fakeLayer) Parameters() map[nntypes.ParamIndex]nntypes.Parameter { return l.params }

// fakeModel reports the layers as they are, a nil one included.
type fakeModel struct {
	nntypes.Model
	name   string
	layers []nntypes.Layer
	params map[nntypes.ParamIndex]nntypes.Parameter
	learn  bool
}

func (m fakeModel) Name() string                                         { return m.name }
func (m fakeModel) LayerCount() int                                      { return len(m.layers) }
func (m fakeModel) GetLayer(i int) nntypes.Layer                         { return m.layers[i] }
func (m fakeModel) Parameters() map[nntypes.ParamIndex]nntypes.Parameter { return m.params }
func (m fakeModel) CanLearn() bool                                       { return m.learn }

func param(rows, cols int, grad bool) nntypes.Parameter {
	return nntypes.Parameter{Data: tensor.New(types.FP32, tensor.NewShape(rows, cols)), RequiresGrad: grad}
}

func testModel() fakeModel {
	return fakeModel{
		name:  "net",
		learn: true,
		params: map[nntypes.ParamIndex]nntypes.Parameter{
			0: param(2, 3, true),
			1: param(1, 2, false),
		},
		layers: []nntypes.Layer{
			fakeLayer{name: "dense", in: tensor.New(types.FP32, tensor.NewShape(1, 3)), out: tensor.New(types.FP32, tensor.NewShape(1, 2)),
				params: map[nntypes.ParamIndex]nntypes.Parameter{0: param(2, 3, true), 1: param(1, 2, true)}},
			nil,
			fakeLayer{name: "a layer name that is longer than forty characters", in: eager.Tensor{}, out: eager.Tensor{}},
		},
	}
}

type failAfter struct {
	n      int // writes that succeed before the failing one
	writes int
	buf    bytes.Buffer
}

var errBoom = errors.New("boom")

func (f *failAfter) Write(p []byte) (int, error) {
	if f.writes >= f.n {
		return 0, errBoom
	}
	f.writes++
	return f.buf.Write(p)
}

func TestMarshalModelCharacterisation(t *testing.T) {
	rule := strings.Repeat("=", 150) + "\n"
	want := "Model: net\n  Type: text.fakeModel\n  Layers: 3\n  Total parameters: 8 (trainable: 6)\n  Can learn: true\n\nLayers:\n" +
		fmt.Sprintf("%-40s %-30s %-20s %-20s %s\n", "Name", "Type", "Input Shape", "Output Shape", "Parameters") + rule +
		fmt.Sprintf("%-40s %-30s %-20s %-20s %d\n", "dense", "text.fakeLayer", "[1 3]", "[1 2]", 8) +
		// the nil layer is skipped; a name over 40 characters is cut to 37 and "..."; an empty tensor is N/A
		fmt.Sprintf("%-40s %-30s %-20s %-20s %d\n", "a layer name that is longer than fort...", "text.fakeLayer", "N/A", "N/A", 0) + rule

	var out bytes.Buffer
	require.NoError(t, NewMarshaller().Marshal(&out, testModel()))
	assert.Equal(t, want, out.String())
}

// Marshalling a model is 11 writes, and a failure of any of them is returned as it is.
func TestMarshalModelReturnsTheWriteError(t *testing.T) {
	ok := &failAfter{n: 1 << 20}
	require.NoError(t, NewMarshaller().Marshal(ok, testModel()))
	require.Equal(t, 11, ok.writes)
	for n := 0; n < 11; n++ {
		w := &failAfter{n: n}
		err := NewMarshaller().Marshal(w, testModel())
		assert.Equal(t, errBoom, err, "failing write %d", n)
		assert.Equal(t, n, w.writes)
	}
}

// learnerLayer is a fakeLayer that answers CanLearn, which a layer marshalled on its own is asked for.
type learnerLayer struct{ fakeLayer }

func (learnerLayer) CanLearn() bool { return false }

// A layer that has not run yet (a nil Input or Output, as every real layer is before its first forward) is listed like
// one with an empty tensor: N/A shapes in the model table.
func TestMarshalModelListsALayerWithNoTensorAsNA(t *testing.T) {
	m := testModel()
	m.layers = []nntypes.Layer{fakeLayer{name: "unbuilt"}}
	var buf bytes.Buffer
	require.NotPanics(t, func() { require.NoError(t, NewMarshaller().Marshal(&buf, m)) })
	var row string
	for _, l := range strings.Split(buf.String(), "\n") {
		if strings.HasPrefix(l, "unbuilt") {
			row = l
		}
	}
	require.NotEmpty(t, row, buf.String())
	assert.Equal(t, fmt.Sprintf("%-40s %-30s %-20s %-20s %d", "unbuilt", "text.fakeLayer", "N/A", "N/A", 0), row)
}

// The same for a layer marshalled on its own: the shape lines are left out, as they are for an empty tensor.
func TestMarshalLayerWithNoTensorOmitsTheShapes(t *testing.T) {
	var buf bytes.Buffer
	require.NotPanics(t, func() {
		require.NoError(t, NewMarshaller().Marshal(&buf, learnerLayer{fakeLayer{name: "unbuilt"}}))
	})
	out := buf.String()
	assert.Contains(t, out, "Layer: unbuilt\n")
	assert.NotContains(t, out, "shape")
	assert.Contains(t, out, "  Parameters: 0 (trainable: 0)\n")
}
