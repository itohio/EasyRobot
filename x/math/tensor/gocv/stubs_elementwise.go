package gocv

import "github.com/itohio/EasyRobot/x/math/tensor/types"

// Add is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Add".
func (t Tensor) Add(dst types.Tensor, other types.Tensor) types.Tensor {
	panicUnsupported("Add")
	return nil
}

// Subtract is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Subtract".
func (t Tensor) Subtract(dst types.Tensor, other types.Tensor) types.Tensor {
	panicUnsupported("Subtract")
	return nil
}

// Multiply is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Multiply".
func (t Tensor) Multiply(dst types.Tensor, other types.Tensor) types.Tensor {
	panicUnsupported("Multiply")
	return nil
}

// Divide is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Divide".
func (t Tensor) Divide(dst types.Tensor, other types.Tensor) types.Tensor {
	panicUnsupported("Divide")
	return nil
}

// ScalarMul is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "ScalarMul".
func (t Tensor) ScalarMul(dst types.Tensor, scalar float64) types.Tensor {
	panicUnsupported("ScalarMul")
	return nil
}

// AddScalar is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "AddScalar".
func (t Tensor) AddScalar(dst types.Tensor, scalar float64) types.Tensor {
	panicUnsupported("AddScalar")
	return nil
}

// SubScalar is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "SubScalar".
func (t Tensor) SubScalar(dst types.Tensor, scalar float64) types.Tensor {
	panicUnsupported("SubScalar")
	return nil
}

// MulScalar is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "MulScalar".
func (t Tensor) MulScalar(dst types.Tensor, scalar float64) types.Tensor {
	panicUnsupported("MulScalar")
	return nil
}

// DivScalar is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "DivScalar".
func (t Tensor) DivScalar(dst types.Tensor, scalar float64) types.Tensor {
	panicUnsupported("DivScalar")
	return nil
}

// Square is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Square".
func (t Tensor) Square(dst types.Tensor) types.Tensor {
	panicUnsupported("Square")
	return nil
}

// Sqrt is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Sqrt".
func (t Tensor) Sqrt(dst types.Tensor) types.Tensor {
	panicUnsupported("Sqrt")
	return nil
}

// Exp is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Exp".
func (t Tensor) Exp(dst types.Tensor) types.Tensor {
	panicUnsupported("Exp")
	return nil
}

// Log is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Log".
func (t Tensor) Log(dst types.Tensor) types.Tensor {
	panicUnsupported("Log")
	return nil
}

// Pow is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Pow".
func (t Tensor) Pow(dst types.Tensor, power float64) types.Tensor {
	panicUnsupported("Pow")
	return nil
}

// Abs is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Abs".
func (t Tensor) Abs(dst types.Tensor) types.Tensor {
	panicUnsupported("Abs")
	return nil
}

// Sign is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Sign".
func (t Tensor) Sign(dst types.Tensor) types.Tensor {
	panicUnsupported("Sign")
	return nil
}

// Cos is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Cos".
func (t Tensor) Cos(dst types.Tensor) types.Tensor {
	panicUnsupported("Cos")
	return nil
}

// Sin is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Sin".
func (t Tensor) Sin(dst types.Tensor) types.Tensor {
	panicUnsupported("Sin")
	return nil
}

// Negative is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Negative".
func (t Tensor) Negative(dst types.Tensor) types.Tensor {
	panicUnsupported("Negative")
	return nil
}

// Equal is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Equal".
func (t Tensor) Equal(dst types.Tensor, other types.Tensor) types.Tensor {
	panicUnsupported("Equal")
	return nil
}

// Greater is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Greater".
func (t Tensor) Greater(dst types.Tensor, other types.Tensor) types.Tensor {
	panicUnsupported("Greater")
	return nil
}

// Less is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Less".
func (t Tensor) Less(dst types.Tensor, other types.Tensor) types.Tensor {
	panicUnsupported("Less")
	return nil
}

// NotEqual is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "NotEqual".
func (t Tensor) NotEqual(dst types.Tensor, other types.Tensor) types.Tensor {
	panicUnsupported("NotEqual")
	return nil
}

// GreaterEqual is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "GreaterEqual".
func (t Tensor) GreaterEqual(dst types.Tensor, other types.Tensor) types.Tensor {
	panicUnsupported("GreaterEqual")
	return nil
}

// LessEqual is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "LessEqual".
func (t Tensor) LessEqual(dst types.Tensor, other types.Tensor) types.Tensor {
	panicUnsupported("LessEqual")
	return nil
}

// EqualScalar is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "EqualScalar".
func (t Tensor) EqualScalar(dst types.Tensor, scalar float64) types.Tensor {
	panicUnsupported("EqualScalar")
	return nil
}

// NotEqualScalar is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "NotEqualScalar".
func (t Tensor) NotEqualScalar(dst types.Tensor, scalar float64) types.Tensor {
	panicUnsupported("NotEqualScalar")
	return nil
}

// GreaterScalar is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "GreaterScalar".
func (t Tensor) GreaterScalar(dst types.Tensor, scalar float64) types.Tensor {
	panicUnsupported("GreaterScalar")
	return nil
}

// LessScalar is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "LessScalar".
func (t Tensor) LessScalar(dst types.Tensor, scalar float64) types.Tensor {
	panicUnsupported("LessScalar")
	return nil
}

// GreaterEqualScalar is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "GreaterEqualScalar".
func (t Tensor) GreaterEqualScalar(dst types.Tensor, scalar float64) types.Tensor {
	panicUnsupported("GreaterEqualScalar")
	return nil
}

// LessEqualScalar is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "LessEqualScalar".
func (t Tensor) LessEqualScalar(dst types.Tensor, scalar float64) types.Tensor {
	panicUnsupported("LessEqualScalar")
	return nil
}

// Where is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Where".
func (t Tensor) Where(dst types.Tensor, condition, a, b types.Tensor) types.Tensor {
	panicUnsupported("Where")
	return nil
}
