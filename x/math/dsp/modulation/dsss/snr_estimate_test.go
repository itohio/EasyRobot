package dsss

import (
	"github.com/itohio/EasyRobot/x/buffer"
	"math"
	"math/rand"
	"testing"
)

// Reference: the despread amplitude of a symbol window is a = |sum_chips code*sum(samples)| / (samplesPerChip*spreadingFactor); the
// signal power of the estimate is the mean of a^2 and the noise power the mean squared deviation of a from its mean, in float64 over
// the same windows: SNR = 10*log10(mean(a)^2 / var(a)) (for a constant signal amplitude, mean(a^2) = mean(a)^2 + var(a)).
//
// The windows carry a signal of amplitude 0.43 (what the receiver's mixer and filter leave of a unit-amplitude transmission, not the
// configured 1.0) plus white noise of std 0.02 per sample, 5000 symbols; the estimate must follow the reference, whatever the amplitude
// the configuration says.
func TestQualitySNRIsTheAmplitudeSpreadOfTheDespreadSymbols(t *testing.T) {
	cfg := createTestConfig(1)
	d, err := NewDemodulator(cfg)
	if err != nil {
		t.Fatal(err)
	}
	n := cfg.SpreadingFactor * cfg.SamplesPerChip
	r := rand.New(rand.NewSource(44))
	norm := float64(cfg.SamplesPerChip * cfg.SpreadingFactor)
	var amps []float64
	win := make([]float32, n)
	for s := 0; s < 5000; s++ {
		for c := 0; c < cfg.SpreadingFactor; c++ {
			for k := 0; k < cfg.SamplesPerChip; k++ {
				win[c*cfg.SamplesPerChip+k] = float32(0.43*float64(cfg.Codes[0][c]) + 0.02*r.NormFloat64())
			}
		}
		var corr float64
		for c := 0; c < cfg.SpreadingFactor; c++ {
			var sum float64
			for k := 0; k < cfg.SamplesPerChip; k++ {
				sum += float64(win[c*cfg.SamplesPerChip+k])
			}
			corr += sum * float64(cfg.Codes[0][c])
		}
		amps = append(amps, math.Abs(corr)/norm)
		d.trackSymbolStatistics(win, 1)
	}
	var mean float64
	for _, a := range amps {
		mean += a
	}
	mean /= float64(len(amps))
	var v float64
	for _, a := range amps {
		v += (a - mean) * (a - mean)
	}
	v /= float64(len(amps))
	want := 10 * math.Log10(mean*mean/v)
	if got := float64(d.Quality().SNR); math.Abs(got-want) > 0.5 {
		t.Fatalf("SNR %.2f dB, reference %.2f dB", got, want)
	}
}

// The quiet windows of the timeout after a packet carry no signal: they do not enter the statistics (a despread amplitude of
// about 0 beside a mean of 0.43 would count as noise as large as the signal).
func TestQuietWindowsAfterAPacketDoNotChangeTheSNR(t *testing.T) {
	cfg := createTestConfig(1)
	d, err := NewDemodulator(cfg)
	if err != nil {
		t.Fatal(err)
	}
	n := cfg.SpreadingFactor * cfg.SamplesPerChip
	r := rand.New(rand.NewSource(45))
	win := make([]float32, n)
	for s := 0; s < 200; s++ {
		for c := 0; c < cfg.SpreadingFactor; c++ {
			for k := 0; k < cfg.SamplesPerChip; k++ {
				win[c*cfg.SamplesPerChip+k] = float32(0.43*float64(cfg.Codes[0][c]) + 0.02*r.NormFloat64())
			}
		}
		d.trackSymbolStatistics(win, 1)
	}
	before := d.Quality().SNR
	bits, err := buffer.NewBits(cfg.BitsPerSymbol)
	if err != nil {
		t.Fatal(err)
	}
	d.active = true
	quiet := make([]float32, n)
	for i := 0; i < cfg.TransmissionTimeout-1; i++ {
		d.processSymbol(bits, quiet)
	}
	if after := d.Quality().SNR; after != before {
		t.Fatalf("SNR %.2f dB before the quiet windows, %.2f dB after", before, after)
	}
}
