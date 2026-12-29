package colorscience

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// mustSPD builds an SPD in a test from vectors that are of one length by construction; a mismatch is a bug in the test and panics.
func mustSPD(wavelengths, values vec.Vector) SPD {
	spd, err := NewSPD(wavelengths, values)
	if err != nil {
		panic(err)
	}
	return spd
}

// Written so that it compiles against both the old and the new signature: a mismatch must not panic.
func TestNewSPDLengthMismatchDoesNotPanic(t *testing.T) {
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("NewSPD panicked on mismatched lengths: %v", r)
		}
	}()
	NewSPD(vec.Vector{400, 500, 600}, vec.Vector{1, 2})
}

func TestNewSPDLengthMismatchIsANamedError(t *testing.T) {
	for _, c := range []struct{ wl, vals vec.Vector }{
		{vec.Vector{400, 500, 600}, vec.Vector{1, 2}},
		{vec.Vector{400}, vec.Vector{}},
		{vec.Vector{}, vec.Vector{1}},
	} {
		spd, err := NewSPD(c.wl, c.vals)
		if !errors.Is(err, ErrSPDLengthMismatch) {
			t.Fatalf("%d wavelengths, %d values: error %v, want ErrSPDLengthMismatch", len(c.wl), len(c.vals), err)
		}
		if spd.Matrix != nil {
			t.Fatal("a failed NewSPD returned a matrix")
		}
	}
}

func TestNewSPDEqualLengthsBuildTheTwoRowMatrix(t *testing.T) {
	wl, vals := vec.Vector{400, 450, 500}, vec.Vector{0.1, 0.9, 0.4}
	spd, err := NewSPD(wl, vals)
	if err != nil {
		t.Fatal(err)
	}
	if spd.Rows() != 2 || spd.Cols() != 3 || spd.Len() != 3 {
		t.Fatalf("shape %dx%d", spd.Rows(), spd.Cols())
	}
	for i := range wl {
		if spd.Wavelengths()[i] != wl[i] || spd.Values()[i] != vals[i] {
			t.Fatalf("column %d: (%v, %v), want (%v, %v)", i, spd.Wavelengths()[i], spd.Values()[i], wl[i], vals[i])
		}
	}
	empty, err := NewSPD(vec.Vector{}, vec.Vector{})
	if err != nil || empty.Cols() != 0 || empty.Rows() != 2 {
		t.Fatalf("empty SPD: %v %v", empty, err)
	}
}
