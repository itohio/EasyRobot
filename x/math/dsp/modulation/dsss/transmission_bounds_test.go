package dsss

import (
	"testing"

	"github.com/chewxy/math32"

	"github.com/stretchr/testify/require"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/math/dsp/modulation"
	test_utils "github.com/itohio/EasyRobot/x/math/dsp/modulation/test_utils"
)

// twoTransmissions renders two packets with silence between them, noise free, and returns the samples, where each packet's signal starts and ends, and a
// sample index in the silence between them that is a whole number of symbols in (the demodulator sees the cut at a symbol boundary).
func twoTransmissions(t *testing.T, cfg Config) (samples []float32, start, end [2]int, cut int) {
	t.Helper()
	mod, err := NewModulator(cfg)
	require.NoError(t, err)
	bytesToBits := func(data []byte) (buffer.Reader[byte], error) {
		bits, err := buffer.NewBits(cfg.BitsPerSymbol)
		if err != nil {
			return nil, err
		}
		if _, err = bits.Write(bytesToSymbols(data, cfg.BitsPerSymbol)); err != nil {
			return nil, err
		}
		bits.Reset()
		return bits, nil
	}
	n := 0
	opts := test_utils.DefaultTransmitOptions()
	opts.Inspect = func(_, _ int, startSampleIdx, endSampleIdx int, _ modulation.Transmitter) {
		if n < 2 {
			start[n], end[n] = startSampleIdx, endSampleIdx
		}
		n++
	}
	samples, _ = test_utils.Transmit(cfg.SampleRate, mod, [][]byte{test_utils.MakeData(7), test_utils.MakeData(9)}, 0.1, math32.Inf(1), bytesToBits, &opts)
	require.Equal(t, 2, n, "two packets were rendered")
	require.Greater(t, start[0], 0, "the first signal starts after a padding")
	require.Greater(t, start[1], end[0], "the second signal starts after the first one ends")
	sps := cfg.SamplesPerChip * cfg.SpreadingFactor
	cut = (end[0] + (start[1]-end[0])/2) / sps * sps
	return samples, start, end, cut
}

// feed gives the demodulator samples, in whole chunks, and returns what it reports afterwards.
func feed(t *testing.T, cfg Config, demod *Demodulator, samples []float32) modulation.TransmissionStats {
	t.Helper()
	out, err := buffer.NewBits(cfg.BitsPerSymbol)
	require.NoError(t, err)
	opts := test_utils.ReceiveOptions{ChunkParts: 1}
	test_utils.Receive(cfg.SampleRate, demod, out, samples, &opts)
	return demod.Transmission()
}

// Each transmission reports its own start: the second one used to keep the first one's.
func TestTransmissionStartIsThatOfEachTransmission(t *testing.T) {
	cfg := createTestConfig(1)
	samples, start, _, cut := twoTransmissions(t, cfg)
	sps := cfg.SamplesPerChip * cfg.SpreadingFactor
	demod, err := NewDemodulator(cfg)
	require.NoError(t, err)

	first := feed(t, cfg, demod, samples[:cut])
	require.InDelta(t, start[0], first.TransmissionStart, float64(sps), "start of the first transmission")
	second := feed(t, cfg, demod, samples[cut:])
	require.InDelta(t, start[1], second.TransmissionStart, float64(sps), "start of the second transmission, not the first one's %d", first.TransmissionStart)
}

// The transmission ends where its signal does, within a symbol: TransmissionEnd used to stay 0.
func TestTransmissionEndIsWhereTheSignalEnds(t *testing.T) {
	cfg := createTestConfig(1)
	samples, start, end, cut := twoTransmissions(t, cfg)
	sps := cfg.SamplesPerChip * cfg.SpreadingFactor
	demod, err := NewDemodulator(cfg)
	require.NoError(t, err)

	first := feed(t, cfg, demod, samples[:cut])
	require.Greater(t, first.TransmissionEnd, start[0], "the end is set, after the start")
	require.InDelta(t, end[0], first.TransmissionEnd, float64(sps), "end of the first transmission")
	second := feed(t, cfg, demod, samples[cut:])
	require.InDelta(t, end[1], second.TransmissionEnd, float64(sps), "end of the second transmission")
}
