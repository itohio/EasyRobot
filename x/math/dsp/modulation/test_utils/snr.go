package test_utils

import "github.com/chewxy/math32"

// SNRLabelOffsetDb is how far the SNR label that Transmit takes is below the true per-sample SNR of the signal and
// noise it makes: the noise is uniform in +-sqrt(P) for a label of 0 dB signal power P, so its power is P/3 and the true
// per-sample SNR is the label plus 10*log10(3) = 4.77 dB (TestTransmitNoisePowerFollowsTheSNR measures it).
const SNRLabelOffsetDb = 4.771213

// PerSymbolSNR is the SNR a receiver that reports it per symbol after despreading or integration should read for a
// stream made at the SNR label labelDb: the true per-sample SNR (label + SNRLabelOffsetDb) plus the gain of integrating
// samplesPerSymbol samples coherently, 10*log10(samplesPerSymbol). It is the reference of the dsss and qam round-trip
// tests. The receivers estimate the noise from the symbols of one packet, so a reading scatters around it by a few dB
// (more for a packet of few symbols).
func PerSymbolSNR(labelDb float32, samplesPerSymbol int) float32 {
	return labelDb + SNRLabelOffsetDb + 10*math32.Log10(float32(samplesPerSymbol))
}
