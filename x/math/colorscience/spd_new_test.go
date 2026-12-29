package colorscience

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// A length mismatch is bad input, not a bug in the caller: it must not panic.
func TestNewSPDLengthMismatchDoesNotPanic(t *testing.T) {
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("NewSPD panicked on mismatched lengths: %v", r)
		}
	}()
	NewSPD(vec.Vector{400, 500, 600}, vec.Vector{1, 2})
}
