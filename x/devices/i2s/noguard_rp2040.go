//go:build rp2040 && !i2sdebug

package i2s

// The default build has no guard words around the DMA buffers: i2sGuard has zero size, so the canaries take no RAM. Build with the tag i2sdebug to
// get them (guard_rp2040.go).

// i2sGuard is a canary area: empty in this build.
type i2sGuard [0]uint32

// armGuards does nothing: there is no guard word.
func (p *RP2040) armGuards() {}

// CheckGuards returns 0 in this build: there are no guard words to check (build with the tag i2sdebug for them). It exists so a caller that
// reports the guards compiles in both builds.
func (p *RP2040) CheckGuards() (hit int) { return 0 }
