//go:build tinygo

package i2sloop

import (
	"runtime/volatile"
	"unsafe"
)

// meterWords is the Meter in 32-bit words. The two constants below fail to compile when the struct changes size.
const meterWords = 14

const (
	_ = uint(unsafe.Sizeof(Meter{}) - meterWords*4)
	_ = uint(meterWords*4 - unsafe.Sizeof(Meter{}))
)

// Reset starts a new window: every sum, count and peak is zero. It is written as volatile stores because a plain `*m = Meter{}` compiles to
// a call to memclr, which is in flash, and the audio core calls this once a second from RAM.
//
//go:section .ramfuncs
//go:noinline
func (m *Meter) Reset() {
	if m == nil { // explicit, so the compiler adds no nil-check panic call (a call into flash)
		return
	}
	w := (*[meterWords]volatile.Register32)(unsafe.Pointer(m))
	for i := range w {
		w[i].Set(0)
	}
}

// CopyFrom makes m a copy of src, the same way and for the same reason: a plain `*m = *src` of this size compiles to a call to memcpy, in
// flash.
//
//go:section .ramfuncs
//go:noinline
func (m *Meter) CopyFrom(src *Meter) {
	if m == nil || src == nil { // explicit, so the compiler adds no nil-check panic call (a call into flash)
		return
	}
	d := (*[meterWords]volatile.Register32)(unsafe.Pointer(m))
	s := (*[meterWords]volatile.Register32)(unsafe.Pointer(src))
	for i := range d {
		d[i].Set(s[i].Get())
	}
}
