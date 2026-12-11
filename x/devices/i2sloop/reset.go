//go:build !tinygo

package i2sloop

// Reset starts a new window: every sum, count and peak is zero. (On TinyGo it is written as volatile stores: see reset_tinygo.go.)
func (m *Meter) Reset() { *m = Meter{} }

// CopyFrom makes m a copy of src. (On TinyGo it is written as volatile stores: see reset_tinygo.go.)
func (m *Meter) CopyFrom(src *Meter) { *m = *src }
