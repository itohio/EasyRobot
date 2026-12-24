package mat

import (
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

// Matrix3x4 Add, Sub and Transpose against their definitions, element by element, with the operand a value and a
// pointer. The elements differ in every position, so that a wrong index shows.
func TestMatrix3x4AddSubTransposeElementwise(t *testing.T) {
	var a, b Matrix3x4
	for i := range a {
		for j := range a[i] {
			a[i][j] = float32(1 + i*4 + j)
			b[i][j] = float32(100 * (1 + j + 3*i))
		}
	}
	for name, operand := range map[string]matTypes.Matrix{"value": b, "pointer": &b} {
		t.Run(name, func(t *testing.T) {
			sum, diff, tr := a.Add(operand).(Matrix3x4), a.Sub(operand).(Matrix3x4), a.Transpose(operand).(Matrix4x3)
			for i := range 3 {
				for j := range 4 {
					if sum[i][j] != a[i][j]+b[i][j] {
						t.Errorf("Add[%d][%d] = %v, want %v", i, j, sum[i][j], a[i][j]+b[i][j])
					}
					if diff[i][j] != a[i][j]-b[i][j] {
						t.Errorf("Sub[%d][%d] = %v, want %v", i, j, diff[i][j], a[i][j]-b[i][j])
					}
					// Transpose reads its argument, not the receiver: the transpose of b.
					if tr[j][i] != b[i][j] {
						t.Errorf("Transpose[%d][%d] = %v, want %v", j, i, tr[j][i], b[i][j])
					}
				}
			}
		})
	}
}
