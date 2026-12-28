package json

import (
	"encoding/json"
	"io"
	"reflect"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/graph"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// Marshaller implements JSON-based marshalling.
type Marshaller struct {
	opts types.Options
}

// NewMarshaller creates a new JSON marshaller.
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
	return "json"
}

// Marshal encodes value to JSON format.
func (m *Marshaller) Marshal(w io.Writer, value any, opts ...types.Option) error {
	// Apply additional options
	localOpts := m.opts
	for _, opt := range opts {
		opt.Apply(&localOpts)
	}

	if value == nil {
		return types.NewError("marshal", "json", "nil value", nil)
	}

	encoder := json.NewEncoder(w)
	encoder.SetIndent("", "  ") // Pretty print

	// Convert value to jsonValue
	jv, err := m.valueToJSON(value)
	if err != nil {
		return types.NewError("marshal", "json", "value conversion", err)
	}

	// Encode jsonValue
	if err := encoder.Encode(jv); err != nil {
		return types.NewError("marshal", "json", "encoding", err)
	}

	return nil
}

func (m *Marshaller) valueToJSON(value any) (*jsonValue, error) {
	if value == nil || isNilPointer(value) {
		return nil, types.NewError("marshal", "json", "nil value", nil)
	}

	if v := netValue(value); v != nil {
		return v, nil
	}

	// Check for Graph
	if g, ok := value.(graph.Graph[any, any]); ok {
		jg, err := graphToJSON(g)
		if err != nil {
			return nil, types.NewError("marshal", "json", "graph conversion", err)
		}
		return graphValue(jg), nil
	}

	if v := sliceValue(value); v != nil {
		return v, nil
	}

	// Any other value is captured by reflection. The capture cannot fail for a
	// non-nil value (its only error source, captureGraphMetadata, always returns
	// nil), so there is no generic fallback to fall to.
	jg, err := graphToJSON(value)
	if err != nil {
		return nil, types.NewError("marshal", "json", "graph conversion", err)
	}
	return graphValue(jg), nil
}

// netValue wraps a model, a layer or a tensor; nil for any other value.
// A Model is also a Layer, so it is tested first.
func netValue(value any) *jsonValue {
	if model, ok := value.(types.Model); ok {
		jm := modelToJSON(model)
		jm.Type = reflect.TypeOf(value).String()
		return &jsonValue{
			Kind:  "model",
			Model: &jm,
		}
	}
	if layer, ok := value.(types.Layer); ok {
		jl := layerToJSON(layer)
		jl.Type = reflect.TypeOf(value).String()
		return &jsonValue{
			Kind:  "layer",
			Layer: &jl,
		}
	}
	if tensor, ok := value.(tensor.Tensor); ok {
		return &jsonValue{
			Kind:   "tensor",
			Tensor: tensorToJSON(tensor),
		}
	}
	return nil
}

// graphValue wraps a captured graph; its kind is the metadata kind, or
// "graph" without metadata.
func graphValue(jg *jsonGraph) *jsonValue {
	kind := "graph"
	if jg.Metadata != nil {
		kind = jg.Metadata.Kind
	}
	return &jsonValue{
		Kind:  kind,
		Graph: jg,
	}
}

// sliceValue wraps a slice or an array, keeping the value; nil for any other
// value.
func sliceValue(value any) *jsonValue {
	rv := reflect.ValueOf(value)
	if rv.Kind() != reflect.Slice && rv.Kind() != reflect.Array {
		return nil
	}
	return &jsonValue{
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
