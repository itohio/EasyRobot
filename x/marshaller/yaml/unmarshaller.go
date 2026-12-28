package yaml

import (
	"fmt"
	"io"
	"reflect"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	"gopkg.in/yaml.v3"
)

// Unmarshaller implements YAML-based unmarshalling.
type Unmarshaller struct {
	opts types.Options
}

// NewUnmarshaller creates a new YAML unmarshaller.
func NewUnmarshaller(opts ...types.Option) *Unmarshaller {
	u := &Unmarshaller{
		opts: types.Options{},
	}
	for _, opt := range opts {
		opt.Apply(&u.opts)
	}
	return u
}

// Format returns the format name.
func (u *Unmarshaller) Format() string {
	return "yaml"
}

// Unmarshal decodes value from YAML format.
func (u *Unmarshaller) Unmarshal(r io.Reader, dst any, opts ...types.Option) error {
	// Apply additional options
	localOpts := u.opts
	for _, opt := range opts {
		opt.Apply(&localOpts)
	}

	decoder := yaml.NewDecoder(r)

	// Decode yamlValue
	var yv yamlValue
	if err := decoder.Decode(&yv); err != nil {
		return types.NewError("unmarshal", "yaml", "decoding", err)
	}

	// Get destination type for graph unmarshalling
	var dstType reflect.Type
	if dst != nil {
		dstVal := reflect.ValueOf(dst)
		if dstVal.Kind() == reflect.Ptr && !dstVal.IsNil() {
			dstType = dstVal.Elem().Type()
		}
	}

	// Convert yamlValue to actual value
	value, err := u.yamlToValue(&yv, localOpts, dstType)
	if err != nil {
		return types.NewError("unmarshal", "yaml", "conversion", err)
	}

	// Assign to dst
	if err := u.assignToDst(dst, value); err != nil {
		return types.NewError("unmarshal", "yaml", "assignment", err)
	}

	return nil
}

func (u *Unmarshaller) yamlToValue(yv *yamlValue, opts types.Options, dstType reflect.Type) (any, error) {
	if yv == nil {
		return nil, fmt.Errorf("nil yamlValue")
	}

	// Get tensor factory from options, default to tensor.New wrapped
	tensorFactory := opts.TensorFactory
	if tensorFactory == nil {
		tensorFactory = func(dtype tensor.DataType, shape types.Shape) tensor.Tensor {
			return tensor.New(dtype, shape)
		}
	}

	switch yv.Kind {
	case "tensor":
		if yv.Tensor == nil {
			return nil, fmt.Errorf("nil tensor in yamlValue")
		}
		return yamlToTensor(yv.Tensor, opts.DestinationType, tensorFactory)

	case "layer":
		if yv.Layer == nil {
			return nil, fmt.Errorf("nil layer in yamlValue")
		}
		return *yv.Layer, nil

	case "model":
		if yv.Model == nil {
			return nil, fmt.Errorf("nil model in yamlValue")
		}
		return *yv.Model, nil

	case "graph", "tree", "decision_tree", "expression_graph", "generic":
		if yv.Graph == nil {
			return nil, fmt.Errorf("nil graph in yamlValue")
		}
		return yamlToGraph(yv.Graph, opts, dstType)

	case "slice":
		// For slices, YAML already decoded the data, but we need to convert types
		return convertSliceData(yv.SliceData, yv.SliceType)

	default:
		return nil, fmt.Errorf("unknown yamlValue kind: %s", yv.Kind)
	}
}

func (u *Unmarshaller) assignToDst(dst any, value any) error {
	if dst == nil {
		return fmt.Errorf("dst is nil")
	}

	dstVal := reflect.ValueOf(dst)
	if dstVal.Kind() != reflect.Ptr {
		return fmt.Errorf("dst must be a pointer, got %s", dstVal.Kind())
	}
	if dstVal.IsNil() {
		return fmt.Errorf("dst is a nil %s", dstVal.Type())
	}

	dstElem := dstVal.Elem()
	if !dstElem.CanSet() {
		return fmt.Errorf("dst element cannot be set")
	}

	valueVal := reflect.ValueOf(value)
	if !valueVal.Type().AssignableTo(dstElem.Type()) {
		return fmt.Errorf("cannot assign %s to %s", valueVal.Type(), dstElem.Type())
	}

	dstElem.Set(valueVal)
	return nil
}
