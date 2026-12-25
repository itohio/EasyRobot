package yaml

import (
	"github.com/itohio/EasyRobot/x/marshaller/types"
	"testing"

	"github.com/itohio/EasyRobot/x/math/graph"
	"github.com/itohio/EasyRobot/x/math/nn"
	"github.com/itohio/EasyRobot/x/math/nn/layers"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

func TestValueToYAMLKinds(t *testing.T) {
	model, err := nn.NewSequentialModelBuilder(tensor.NewShape(2)).AddLayer(layers.NewReLU("inner")).Build()
	if err != nil {
		t.Fatal(err)
	}
	if err := model.Init(tensor.NewShape(2)); err != nil {
		t.Fatal(err)
	}
	in := tensor.New(types.FP32, tensor.NewShape(2))
	if _, err := model.Forward(in); err != nil {
		t.Fatal(err)
	}
	relu := layers.NewReLU("relu")
	if err := relu.Init(tensor.NewShape(2)); err != nil {
		t.Fatal(err)
	}
	if _, err := relu.Forward(in); err != nil {
		t.Fatal(err)
	}
	ten := tensor.New(types.FP32, tensor.NewShape(2))
	var anyGraph graph.Graph[any, any] = graph.NewGenericGraph[any, any]()

	cases := []struct {
		name      string
		value     any
		kind      string
		sliceType string
		typ       string
	}{
		{"model", model, "model", "", "*models.Sequential"},
		{"layer", relu, "layer", "", "*layers.ReLU"},
		{"tensor", ten, "tensor", "", ""},
		{"generic graph through the interface", anyGraph, "graph", "", ""},
		{"slice", []float32{1, 2}, "slice", "[]float32", ""},
		{"array", [2]int{1, 2}, "slice", "[2]int", ""},
		{"plain reflected graph", plainGraph{}, "graph", "", ""},
		{"rooted reflected graph", rootedGraph{}, "tree", "", ""},
		{"decision reflected graph", decisionGraph{}, "decision_tree", "", ""},
		{"expression reflected graph", computeGraph{}, "expression_graph", "", ""},
		// Reflection accepts any value, so the "generic" fallback is never reached.
		{"struct", struct{ A int }{1}, "graph", "", ""},
		{"integer", 7, "graph", "", ""},
		{"string", "x", "graph", "", ""},
	}
	m := NewMarshaller()
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			jv, err := m.valueToYAML(c.value)
			if err != nil {
				t.Fatal(err)
			}
			if jv.Kind != c.kind {
				t.Fatalf("kind = %q, want %q", jv.Kind, c.kind)
			}
			if jv.SliceType != c.sliceType {
				t.Errorf("SliceType = %q, want %q", jv.SliceType, c.sliceType)
			}
			if got := jv.Model != nil; got != (c.kind == "model") {
				t.Errorf("Model set = %v", got)
			}
			if got := jv.Layer != nil; got != (c.kind == "layer") {
				t.Errorf("Layer set = %v", got)
			}
			if got := jv.Tensor != nil; got != (c.kind == "tensor") {
				t.Errorf("Tensor set = %v", got)
			}
			isGraph := c.kind == "graph" || c.kind == "tree" || c.kind == "decision_tree" || c.kind == "expression_graph"
			if got := jv.Graph != nil; got != isGraph {
				t.Errorf("Graph set = %v, want %v", got, isGraph)
			}
			if got := jv.SliceData != nil; got != (c.kind == "slice") {
				t.Errorf("SliceData set = %v", got)
			}
			if c.typ != "" {
				var got string
				if jv.Model != nil {
					got = jv.Model.Type
				} else if jv.Layer != nil {
					got = jv.Layer.Type
				}
				if got != c.typ {
					t.Errorf("Type = %q, want %q", got, c.typ)
				}
			}
		})
	}
}

func TestValueToYAMLNilIsAnError(t *testing.T) {
	jv, err := NewMarshaller().valueToYAML(nil)
	if err == nil || jv != nil {
		t.Fatalf("got %v, %v", jv, err)
	}
	if got := err.Error(); got != "marshaller: marshal(yaml): nil value: <nil>" {
		t.Errorf("error = %q", got)
	}
}

func TestValueToYAMLSliceKeepsTheValue(t *testing.T) {
	in := []int{4, 5}
	jv, err := NewMarshaller().valueToYAML(in)
	if err != nil {
		t.Fatal(err)
	}
	got, ok := jv.SliceData.([]int)
	if !ok || len(got) != 2 || got[0] != 4 || got[1] != 5 {
		t.Errorf("SliceData = %#v", jv.SliceData)
	}
}

// A layer that has not run yet has no Input tensor: its shape is left out, as
// the text marshaller does, instead of dereferencing nil.
func TestValueToYAMLLayerWithoutInputHasNoShape(t *testing.T) {
	v, err := NewMarshaller().valueToYAML(layers.NewReLU("relu"))
	if err != nil {
		t.Fatal(err)
	}
	if v.Kind != "layer" || v.Layer == nil || v.Layer.Name != "relu" || v.Layer.InputShape != nil {
		t.Errorf("layer = %+v", v.Layer)
	}
}

// A freshly built Dense has weights but no gradients yet: the parameter keeps
// its data and leaves the gradient out.
func TestValueToYAMLUnrunDenseKeepsDataAndOmitsGrad(t *testing.T) {
	dense, err := layers.NewDense(2, 3, layers.UseBias(true))
	if err != nil {
		t.Fatal(err)
	}
	v, err := NewMarshaller().valueToYAML(dense)
	if err != nil {
		t.Fatal(err)
	}
	if len(v.Layer.Parameters) == 0 {
		t.Fatal("no parameters")
	}
	for k, p := range v.Layer.Parameters {
		if p.Data == nil {
			t.Errorf("parameter %q lost its data", k)
		}
		if p.Grad != nil {
			t.Errorf("parameter %q has a gradient before any backward pass", k)
		}
	}
}

func TestValueToYAMLNilValueIsAnError(t *testing.T) {
	if _, err := NewMarshaller().valueToYAML(nil); err == nil {
		t.Fatal("nil value accepted")
	}
}
// A typed nil pointer has a type string, so the dropped reflect.TypeOf guard
// never protected it; it used to panic in the reflection capture (and, for a
// layer, in its methods). It is refused like a nil value.
func TestValueToYAMLTypedNilPointerIsAnError(t *testing.T) {
	var np *struct{ A int }
	var nl *layers.ReLU
	for name, v := range map[string]any{"struct pointer": np, "layer pointer": nl} {
		got, err := NewMarshaller().valueToYAML(v)
		if err == nil || got != nil {
			t.Errorf("%s: got %v, %v; want an error", name, got, err)
		}
	}
}
