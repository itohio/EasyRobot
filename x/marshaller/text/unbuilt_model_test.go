package text

import (
	"bytes"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/itohio/EasyRobot/x/math/nn"
	"github.com/itohio/EasyRobot/x/math/nn/layers"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// A network built from the library's own layers and printed before any forward pass: their Input and Output are nil.
func TestMarshalAnUnbuiltRealNetwork(t *testing.T) {
	d, err := layers.NewDense(3, 2)
	require.NoError(t, err)
	model, err := nn.NewSequentialModelBuilder(shape.NewShape(1, 3)).AddLayer(d).Build()
	require.NoError(t, err)

	var buf bytes.Buffer
	require.NotPanics(t, func() { require.NoError(t, NewMarshaller().Marshal(&buf, model)) })
	out := buf.String()
	assert.Contains(t, out, "Layers: 1\n")
	var rows int
	for _, l := range strings.Split(out, "\n") {
		if strings.Contains(l, "layers.Dense") {
			rows++
			assert.Contains(t, l, " N/A ", l)
		}
	}
	assert.Equal(t, 1, rows, out)

	buf.Reset()
	require.NotPanics(t, func() { require.NoError(t, NewMarshaller().Marshal(&buf, d)) })
	assert.Contains(t, buf.String(), "Layer: ")
	assert.NotContains(t, buf.String(), "shape")
}
