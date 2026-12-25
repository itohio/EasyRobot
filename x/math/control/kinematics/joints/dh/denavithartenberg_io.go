// Reading the state and effector matrices and the vector and column helpers.

package dh

import (
	"github.com/chewxy/math32"
	kintypes "github.com/itohio/EasyRobot/x/math/control/kinematics/types"
	"github.com/itohio/EasyRobot/x/math/mat"
	mattype "github.com/itohio/EasyRobot/x/math/mat/types"
)

func (p *DenavitHartenberg) loadState(state mattype.Matrix) error {
	if err := ensureColumn(state, len(p.params)); err != nil {
		return err
	}

	view := column(state)
	for i := range p.params {
		p.params[i] = view[i][0]
	}
	return nil
}

func (p *DenavitHartenberg) loadEffector(destination mattype.Matrix) error {
	if err := ensureColumn(destination, effectorSize); err != nil {
		return err
	}
	view := column(destination)
	for i := range effectorSize {
		p.pos[i] = view[i][0]
	}
	return nil
}

func finite(v []float32) bool {
	for _, x := range v {
		if math32.IsNaN(x) || math32.IsInf(x, 0) {
			return false
		}
	}
	return true
}

// column returns a row view of m without copying when m is already a
// mat.Matrix (Matrix.View allocates).
func column(m mattype.Matrix) mat.Matrix {
	if v, ok := m.(mat.Matrix); ok {
		return v
	}
	return m.View().(mat.Matrix)
}

func ensureColumn(m mattype.Matrix, rows int) error {
	if m == nil {
		return kintypes.ErrInvalidDimensions
	}
	if m.Rows() != rows || m.Cols() < 1 {
		return kintypes.ErrInvalidDimensions
	}
	return nil
}
