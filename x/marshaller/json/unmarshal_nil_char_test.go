package json

import (
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/marshaller/types"
)

const validTensorJSON = `{"kind":"tensor","tensor":{"dtype":"fp32","shape":[2],"data":[1,2]}}`

// unmarshalSafely returns the error of Unmarshal, or a failure when it panics.
func unmarshalSafely(t *testing.T, src string, dst any) (err error) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("Unmarshal panicked: %v", r)
		}
	}()
	return NewUnmarshaller().Unmarshal(strings.NewReader(src), dst)
}

// A typed nil pointer as the destination is an error (it used to panic on
// reflect.Value.Elem().Type() of a nil pointer).
func TestUnmarshalTypedNilDestinationIsAnError(t *testing.T) {
	var tn *types.Tensor
	var ts *[]float32
	var ti *int
	for name, dst := range map[string]any{"tensor": tn, "slice": ts, "int": ti} {
		err := unmarshalSafely(t, validTensorJSON, dst)
		if err == nil || !strings.Contains(err.Error(), "dst is a nil") {
			t.Errorf("%s: error = %v, want one saying the destination is a nil pointer", name, err)
		}
	}
}

// Input without the content its kind needs, an unusable destination, or no
// input at all are errors, never a panic or a zero value (pinned).
func TestUnmarshalAbsentContentIsAnError(t *testing.T) {
	var tt types.Tensor
	for name, src := range map[string]string{
		"empty":           ``,
		"null":            `null`,
		"empty object":    `{}`,
		"unknown kind":    `{"kind":"zzz"}`,
		"tensor missing":  `{"kind":"tensor"}`,
		"layer missing":   `{"kind":"layer"}`,
		"model missing":   `{"kind":"model"}`,
		"graph missing":   `{"kind":"graph"}`,
		"slice no data":   `{"kind":"slice"}`,
		"tensor no shape": `{"kind":"tensor","tensor":{"dtype":"fp32","shape":[],"data":[]}}`,
	} {
		if err := unmarshalSafely(t, src, &tt); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	var sl []float32
	for name, dst := range map[string]any{"nil": nil, "not a pointer": sl} {
		if err := unmarshalSafely(t, validTensorJSON, dst); err == nil {
			t.Errorf("destination %s: no error", name)
		}
	}
}

// A tensor whose data does not hold exactly the shape's elements is an error
// (it used to load zeros for a short list, drop the excess of a long one, and
// accept missing or non-list data as an all-zero tensor).
func TestUnmarshalTensorDataMustMatchTheShape(t *testing.T) {
	var tt types.Tensor
	for name, data := range map[string]string{
		"short":    `[1]`,
		"long":     `[1,2,3]`,
		"empty":    `[]`,
		"missing":  ``,
		"null":     `null`,
		"a number": `7`,
		"a string": `"1,2"`,
	} {
		field := ""
		if data != "" {
			field = `,"data":` + data
		}
		src := `{"kind":"tensor","tensor":{"dtype":"fp32","shape":[2]` + field + `}}`
		if err := unmarshalSafely(t, src, &tt); err == nil {
			t.Errorf("%s data: no error", name)
		}
	}
	if err := unmarshalSafely(t, validTensorJSON, &tt); err != nil || tt.Size() != 2 || tt.At(1) != 2 {
		t.Fatalf("exact data: %v", err)
	}
}
