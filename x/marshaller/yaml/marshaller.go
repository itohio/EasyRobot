package yaml

import (
	"io"
	"reflect"

	"gopkg.in/yaml.v3"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/graph"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// Marshaller implements YAML-based marshalling.
type Marshaller struct {
	opts types.Options
}

// NewMarshaller creates a new YAML marshaller.
func NewMarshaller(opts ...types.Option) *Marshaller {
	m := &Marshaller{
		opts: types.Options{},
	}
	for _, opt := range opts {
		opt.Apply(&m.opts)
	}
	return m
}

// Format returns the format name.
func (m *Marshaller) Format() string {
	return "yaml"
}

// Marshal encodes value to YAML format.
func (m *Marshaller) Marshal(w io.Writer, value any, opts ...types.Option) error {
	// Apply additional options
	localOpts := m.opts
	for _, opt := range opts {
		opt.Apply(&localOpts)
	}

	if value == nil {
		return types.NewError("marshal", "yaml", "nil value", nil)
	}

	encoder := yaml.NewEncoder(w)
	encoder.SetIndent(2)
	defer encoder.Close()

	// Convert value to yamlValue
	yv, err := m.valueToYAML(value)
	if err != nil {
		return types.NewError("marshal", "yaml", "value conversion", err)
	}

	// Encode yamlValue
	if err := encoder.Encode(yv); err != nil {
		return types.NewError("marshal", "yaml", "encoding", err)
	}

	return nil
}

func (m *Marshaller) valueToYAML(value any) (*yamlValue, error) {
	if value == nil || isNilPointer(value) {
		return nil, types.NewError("marshal", "yaml", "nil value", nil)
	}

	if v := netValue(value); v != nil {
		return v, nil
	}

	// Check for Graph
	if g, ok := value.(graph.Graph[any, any]); ok {
		yg, err := graphToYAML(g)
		if err != nil {
			return nil, types.NewError("marshal", "yaml", "graph conversion", err)
		}
		return graphValue(yg), nil
	}

	if v := sliceValue(value); v != nil {
		return v, nil
	}

	// Any other value is captured by reflection. The capture cannot fail for a
	// non-nil value (its only error source, captureGraphMetadata, always returns
	// nil), so there is no generic fallback to fall to.
	yg, err := graphToYAML(value)
	if err != nil {
		return nil, types.NewError("marshal", "yaml", "graph conversion", err)
	}
	return graphValue(yg), nil
}

// netValue wraps a model, a layer or a tensor; nil for any other value.
// A Model is also a Layer, so it is tested first.
func netValue(value any) *yamlValue {
	if model, ok := value.(types.Model); ok {
		ym := modelToYAML(model)
		ym.Type = reflect.TypeOf(value).String()
		return &yamlValue{
			Kind:  "model",
			Model: &ym,
		}
	}
	if layer, ok := value.(types.Layer); ok {
		yl := layerToYAML(layer)
		yl.Type = reflect.TypeOf(value).String()
		return &yamlValue{
			Kind:  "layer",
			Layer: &yl,
		}
	}
	if tensor, ok := value.(tensor.Tensor); ok {
		return &yamlValue{
			Kind:   "tensor",
			Tensor: tensorToYAML(tensor),
		}
	}
	return nil
}

// graphValue wraps a captured graph; its kind is the metadata kind, or
// "graph" without metadata.
func graphValue(yg *yamlGraph) *yamlValue {
	kind := "graph"
	if yg.Metadata != nil {
		kind = yg.Metadata.Kind
	}
	return &yamlValue{
		Kind:  kind,
		Graph: yg,
	}
}

// sliceValue wraps a slice or an array, keeping the value; nil for any other
// value.
func sliceValue(value any) *yamlValue {
	rv := reflect.ValueOf(value)
	if rv.Kind() != reflect.Slice && rv.Kind() != reflect.Array {
		return nil
	}
	return &yamlValue{
		Kind:      "slice",
		SliceType: rv.Type().String(),
		SliceData: value,
	}
}

// isNilPointer reports whether value is a nil pointer of some type, which has
// no content to encode and no usable methods.
func isNilPointer(value any) bool {
	rv := reflect.ValueOf(value)
	return rv.Kind() == reflect.Pointer && rv.IsNil()
}
