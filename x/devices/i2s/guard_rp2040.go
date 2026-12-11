//go:build rp2040 && i2sdebug

package i2s

// The debug build (tag i2sdebug) puts four canary words in front of the transmit buffers, between the transmit and the receive buffers and behind the
// receive buffers, so a DMA transfer longer than its buffer or a stray write shows in CheckGuards. They cost 48 bytes of RAM, so the default build has
// none of it (noguard_rp2040.go).

const (
	i2sGuardWords   = 4
	i2sGuardPattern = 0xC0DEF00D
)

// i2sGuard is one canary area.
type i2sGuard [i2sGuardWords]uint32

// armGuards writes the canary pattern into every guard area (Configure).
func (p *RP2040) armGuards() {
	for i := range i2sGuardWords {
		p.guardBeforeTX[i] = i2sGuardPattern
		p.guardBetween[i] = i2sGuardPattern
		p.guardAfterRX[i] = i2sGuardPattern
	}
}

// CheckGuards returns which of the guard words around the DMA buffers were
// overwritten since Configure (a bit set of Guard...; 0 = all intact). A DMA
// transfer longer than its buffer, or a stray write, shows here.
func (p *RP2040) CheckGuards() (hit int) {
	for i := range i2sGuardWords {
		if p.guardBeforeTX[i] != i2sGuardPattern {
			hit |= GuardBeforeTX
		}
		if p.guardBetween[i] != i2sGuardPattern {
			hit |= GuardBetween
		}
		if p.guardAfterRX[i] != i2sGuardPattern {
			hit |= GuardAfterRX
		}
	}
	return hit
}
