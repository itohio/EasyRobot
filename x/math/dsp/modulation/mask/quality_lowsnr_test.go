package mask

import (
	"fmt"
	"testing"

	"github.com/chewxy/math32"
	"github.com/stretchr/testify/require"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/math/dsp/modulation"
	test_utils "github.com/itohio/EasyRobot/x/math/dsp/modulation/test_utils"
)

// qualityReadings transmits a 7-byte payload at the SNR label snrDb (test_utils.Transmit: 0.5 s of padding either side) and returns the
// SNR Quality reported at every chunk the receiver saw, and the last one read while it was locked (-1 if it never locked).
func qualityReadings(t *testing.T, snrDb float32) (all []float32, locked float32) {
	t.Helper()
	cfg := DefaultConfig()
	payload := test_utils.MakeData(7)
	mod, err := NewModulator(cfg)
	require.NoError(t, err)
	demod, err := NewDemodulator(cfg)
	require.NoError(t, err)
	bytesToBits := func(data []byte) (buffer.Reader[byte], error) {
		return buildBits(t, cfg.BitsPerSymbol, bytesToSymbols(data, cfg.BitsPerSymbol)), nil
	}
	opts := test_utils.DefaultTransmitOptions()
	opts.IQInterleaved = false
	opts.ChunkParts = 3
	samples, _ := test_utils.Transmit(cfg.SampleRate, mod, [][]byte{payload}, 0.5, snrDb, bytesToBits, &opts)
	require.NotEmpty(t, samples)

	demod.Reset()
	out, err := buffer.NewBits(cfg.BitsPerSymbol)
	require.NoError(t, err)
	ro := test_utils.DefaultReceiveOptions()
	ro.ChunkParts = 3
	locked = -1
	ro.Inspect = func(_, _, _, _ int, rx modulation.Receiver) {
		q := rx.Quality()
		all = append(all, q.SNR)
		if rx.Transmission().IsLocked {
			locked = q.SNR
		}
	}
	test_utils.Receive(cfg.SampleRate, demod, out, samples, &ro)
	return all, locked
}

// A stream with noise in it never reads as noise-free. Below a label of about 17 dB the noise alone is over the energy gate (set for a 35 dB
// target SNR), so the receiver is switched on at the first window, never sees an idle one and has no noise measurement: Quality read 60 dB,
// the value for a background measured as zero, for streams simulated at 10, 12 and 14 dB. Not measured is 0 (QualityStats: "0 if insufficient
// samples"); a measured SNR is the label plus the offset of Demodulator.Quality's doc.
func TestQualityNeverReadsNoiseFreeOnANoisyStream(t *testing.T) {
	defer deadline(t)()
	for _, label := range []float32{10, 12, 14, 16, 17, 19, 25} {
		t.Run(fmt.Sprintf("label=%.0f", label), func(t *testing.T) {
			all, locked := qualityReadings(t, label)
			for _, snr := range all {
				if snr >= 60 {
					t.Fatalf("Quality SNR %.2f, the noise-free value, on a stream with noise", snr)
				}
			}
			if locked < 0 {
				return // never locked: nothing to read
			}
			if offset := locked - label; locked != 0 && (offset < 5 || offset > 12) {
				t.Errorf("SNR %.2f (label %+.2f), want 0 (not measured) or the label plus 5 to 12 dB", locked, offset)
			}
		})
	}
}

// Where the noise is measured (idle windows before the packet) the figure is the label plus the documented offset, and a noise-free stream still reads 60.
func TestQualityIsMeasuredWhereTheNoiseIsSeen(t *testing.T) {
	defer deadline(t)()
	for _, label := range []float32{19, 25} {
		_, locked := qualityReadings(t, label)
		if offset := locked - label; locked <= 0 || offset < 9.2 || offset > 10.2 {
			t.Errorf("label %.0f dB: SNR %.2f (label %+.2f), want the label + 9.7", label, locked, offset)
		}
	}
	_, locked := qualityReadings(t, math32.Inf(1))
	if locked != 60 {
		t.Errorf("noise-free stream: SNR %.2f, want 60", locked)
	}
}
