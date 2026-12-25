package mask

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/dsp/modulation"
)

// Quality implements modulation.Receiver.
//
// QualityStats.SNR is 10*log10(S/B). S is the mean of the squared amplitudes the detector measures on the preamble's symbols (the lowest and the highest
// level, alternating: the amplitude of the carrier, not its mean power); B is the mean power per sample of the idle windows before the transmission
// started. It is 60 dB when the idle windows carried no power (a noise-free stream), and 0 when there was no idle window at all (the receiver was
// switched on at its first window). It is not a per-sample SNR. Measured on the roundtrip harness (22 kHz, 10 kHz carrier, 220 samples per
// symbol, raised cosine, noise injected by test_utils.Transmit): the reported SNR is the SNR label test_utils gives plus a constant (1 to 3 bits: the same from a label of 20 dB
// to 45 dB; 4 and 8 bits: at the 26 and 35 dB the test uses): +6.8 dB at 1 bit per symbol, +9.7 dB at 2, +8.8 dB at 3, +9.6 dB at 4 and +8.7 dB at 8. That label is 4.77 dB under the true per-sample SNR (the noise is uniform in +-sqrt(P),
// so its power is P/3; see test_utils TestTransmitNoisePowerFollowsTheSNR, which measures it; not re-measured on this stream), so the reported SNR is +2.0,
// +5.0, +4.1, +4.9 and +3.9 dB above the per-sample SNR. Method: inject at label X, run the stream through the demodulator and read Quality once the preamble has locked.
// The convention is not what limits low SNRs: at a label of 16 dB and under (10 to 16 measured) the noise alone is over the energy gate, the receiver is switched on at its first window, has no
// idle window to measure the noise in and reads 0 (and a SignalStrength far under the transmitter's, from the noise it took for a preamble), or does not lock at all. Owner
// question q31 decides whether this stays.
func (d *Demodulator) Quality() modulation.QualityStats {
	stats := modulation.QualityStats{}

	// Get signal power - use snapshot from preamble (calculated from preamble amplitudes)
	// After preamble is detected, signalEMASnapshot contains average power from preamble amplitudes
	signalPower := d.signalEMASnapshot

	// Get background power - use snapshot if available
	backgroundPower := d.backgroundEMASnapshot
	// If background snapshot is very small (< 1e-10), treat as zero (infinite SNR case)
	if backgroundPower > 0 && backgroundPower < 1e-10 {
		backgroundPower = 0
	}
	if backgroundPower <= 0 {
		if !d.active && d.powerTracker.Count() > 0 {
			// No snapshot yet, but we're in silence - use current EMA
			backgroundPower = d.powerTracker.EMA()
			// Treat very small values as zero (infinite SNR)
			if backgroundPower > 0 && backgroundPower < 1e-10 {
				backgroundPower = 0
			}
		}
	}

	// Calculate SNR from signal and background power
	// SNR = signal_power / background_power = (signal+noise) / noise
	if signalPower > 0 {
		if backgroundPower > 0 {
			// Normal case: both signal and background power available
			if signalPower > backgroundPower {
				snrLinear := signalPower / backgroundPower
				if snrLinear > 1.0 {
					stats.SNR = 10.0 * math32.Log10(snrLinear)
				} else {
					// Signal power <= background power is invalid
					stats.SNR = 0
				}
			}
		} else if d.idleSeen {
			// Infinite SNR case: idle windows were seen and carried no power (the power tracker does not count a window of zero)
			stats.SNR = 60.0
		}
		// else: no idle window was seen, so the noise was never measured: the SNR is 0, as for insufficient samples
	}

	// Calculate signal strength from signal power
	if signalPower > 0 {
		stats.SignalStrength = 10.0 * math32.Log10(signalPower)
	} else if d.rawSignalCount > 0 {
		// Fallback to raw signal calculation
		avgMagnitude := d.rawSignalSum / float32(d.rawSignalCount)
		power := avgMagnitude * avgMagnitude
		if power > 0 {
			stats.SignalStrength = 10.0 * math32.Log10(power)
		}
	}

	return stats
}

// Transmission implements modulation.Receiver.
func (d *Demodulator) Transmission() modulation.TransmissionStats {
	isLocked := d.preambleDetected && d.active && !d.lockLost
	return modulation.TransmissionStats{
		TransmissionStart: d.transmissionStartIdx,
		TransmissionEnd:   d.transmissionEndIdx,
		PacketStart:       d.packetStartIdx,
		PreambleStart:     d.preambleStartIdx,
		IsLocked:          isLocked,
		LockStart:         d.lockAcquiredIdx,
		LockEnd:           d.lockLostIdx,
		LockCount:         d.lockCount,
		UnlockCount:       d.unlockCount,
	}
}

// Params implements modulation.Receiver.
func (d *Demodulator) Params() modulation.TransmitterParams {
	power := d.cfg.Amplitude * d.cfg.Amplitude
	signalStrength := float32(0)
	if power > 0 {
		signalStrength = 10.0 * math32.Log10(power)
	}
	return modulation.TransmitterParams{
		BaudRate:         d.cfg.SymbolRate(),
		SampleRate:       d.cfg.SampleRate,
		SignalStrength:   signalStrength,
		Bandwidth:        d.cfg.RequiredBandwidth(),
		CarrierFrequency: d.cfg.CarrierHz,
	}
}
