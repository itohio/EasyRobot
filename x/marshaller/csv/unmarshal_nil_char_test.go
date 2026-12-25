package csv

import (
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/marshaller/types"
)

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
		err := unmarshalSafely(t, "1,2\n3,4\n", dst)
		if err == nil || !strings.Contains(err.Error(), "non-nil pointer") {
			t.Errorf("%s: error = %v, want one saying the destination must be a non-nil pointer", name, err)
		}
	}
}

// Input without data, an unusable destination, or text where numbers are
// expected are errors, never a panic (pinned).
func TestUnmarshalAbsentContentIsAnError(t *testing.T) {
	var tt types.Tensor
	for name, src := range map[string]string{
		"empty":       "",
		"only header": "a,b\n",
		"text":        "x,y\nfoo,bar\n",
	} {
		if err := unmarshalSafely(t, src, &tt); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	var sl []float32
	for name, dst := range map[string]any{"nil": nil, "not a pointer": sl} {
		if err := unmarshalSafely(t, "1,2\n", dst); err == nil {
			t.Errorf("destination %s: no error", name)
		}
	}
}
