package fast

// Exp is e^x by table and linear interpolation: a stub, to be replaced by the implementation commit.
type Exp struct{ t []float32 }

// NewExp builds an Exp of n entries.
func NewExp(n Size) *Exp { return &Exp{} }

// Call returns e^x.
func (e *Exp) Call(x float32) float32 { return 0 }

// Log is the natural logarithm by table and linear interpolation: a stub, to be replaced by the implementation commit.
type Log struct{ t []float32 }

// NewLog builds a Log of n entries.
func NewLog(n Size) *Log { return &Log{} }

// Call returns ln x.
func (l *Log) Call(x float32) float32 { return 0 }
