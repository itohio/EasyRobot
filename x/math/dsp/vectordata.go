package dsp

import (
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// vectorData returns v's samples as a slice. For a vec.Vector (or anything whose View is one) it is
// the vector's own storage, with no copy, and shared is true: writes to it reach v. For any other
// implementation of the interface it is a copy made through the interface's own Len and CopyTo,
// and shared is false.
func vectorData(v vecTypes.Vector) (data []float32, shared bool) {
	if view, ok := v.View().(vec.Vector); ok {
		return view, true
	}
	data = make([]float32, v.Len())
	v.CopyTo(0, vec.Vector(data))
	return data, false
}
