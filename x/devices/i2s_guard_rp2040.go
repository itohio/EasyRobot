//go:build rp2040 && i2sdebug

package devices

// The debug build (tag i2sdebug) puts four canary words in front of the transmit buffers, between the transmit and the receive buffers and behind the
// receive buffers, so a DMA transfer longer than its buffer or a stray write shows in CheckGuards. They cost 48 bytes of RAM, so the default build has
// none of it (i2s_noguard_rp2040.go).

const (
	i2sGuardWords   = 4
	i2sGuardPattern = 0xC0DEF00D
)

// i2sGuard is one canary area.
type i2sGuard [i2sGuardWords]uint32

// armGuards writes the canary pattern into every guard area (Configure).
func (st *i2sStateType) armGuards() {
	for i := range i2sGuardWords {
		st.guardBeforeTX[i] = i2sGuardPattern
		st.guardBetween[i] = i2sGuardPattern
		st.guardAfterRX[i] = i2sGuardPattern
	}
}

// CheckGuards returns which of the guard words around the DMA buffers were
// overwritten since Configure (a bit set of Guard...; 0 = all intact). A DMA
// transfer longer than its buffer, or a stray write, shows here.
func (p *RP2040I2S) CheckGuards() (hit int) {
	st := &i2sState
	for i := range i2sGuardWords {
		if st.guardBeforeTX[i] != i2sGuardPattern {
			hit |= GuardBeforeTX
		}
		if st.guardBetween[i] != i2sGuardPattern {
			hit |= GuardBetween
		}
		if st.guardAfterRX[i] != i2sGuardPattern {
			hit |= GuardAfterRX
		}
	}
	return hit
}
