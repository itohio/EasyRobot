package mfsk

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/chewxy/math32"
	"github.com/stretchr/testify/require"

	"github.com/itohio/EasyRobot/x/buffer"
)

// The golden test of the demodulator: a set of fixed, seeded streams (clean, noisy, gain, droop, a shifted frequency, silences of every length around
// the transmission gap, preambles that are damaged, short, long or absent, tones near the expected one, signals around the energy threshold in fine
// gain steps, magnitudes around the limits of the tone detection, noise only) is run through decodeSymbol one symbol window at a time, as Process does.
// After every window the symbol it returned and the whole state it touches are recorded. The record is compared with testdata/, which was written by
// the code before decodeSymbol was split into steps: the split is a refactor, so the record must not change.
//
// Two goldens:
//   - golden_discrete.txt: for EVERY window, the returned symbol and a hash of every integer and boolean of the state: exact, and the same on every
//     architecture.
//   - golden_float.txt: the floating-point state, every goldenFloatEvery-th window and the last, within a tolerance. Floating-point results are not
//     bit-for-bit the same across compilers' choices: a compiler may fuse a multiply and an add (arm64 does), and which operations it fuses depends on
//     what it inlines, so a refactor can move a result by one unit in the last place. The tolerance is sized from the worst difference between arm64
//     and amd64 over all 17468 windows: 2.6e-3 relative at worst (the SNR Quality reports for a stream with no noise, 116 dB: the "noise" there is the
//     rounding error of the tone detection), under 7e-5 absolute for the values below 0.01; the tolerance is about four times that. Recorded on
//     darwin/arm64; also passes on amd64.
//
// MFSK_GOLDEN_UPDATE=1 rewrites both files from the current code; MFSK_GOLDEN_DUMP=dir writes the full per-window text of every scenario there, for
// diffing two versions of the code; MFSK_GOLDEN_SEED_SHIFT=n adds n to every seed, so that two versions can be compared on streams the golden does
// not hold.

const (
	// goldenFloatEvery is the number of windows between the recorded rows of the floating-point state.
	goldenFloatEvery = 16
	// goldenFloatRelTol and goldenFloatAbsTol bound the difference allowed between a recorded floating-point value and the run's: |a-b| <= abs + rel*|b|.
	goldenFloatRelTol = 1e-2
	goldenFloatAbsTol = 2e-4
)

// rng is xorshift32: integer arithmetic only, so the noise is the same on every architecture.
type rng uint32

func (r *rng) next() uint32 {
	x := uint32(*r)
	x ^= x << 13
	x ^= x >> 17
	x ^= x << 5
	*r = rng(x)
	return x
}

// gauss is a roughly Gaussian value of unit variance: the sum of twelve uniforms on [0,1) less six, each an exact multiple of 2^-24.
func (r *rng) gauss() float32 {
	var s float32
	for range 12 {
		s += float32(r.next()>>8) * (1.0 / (1 << 24))
	}
	return s - 6
}

type goldenScenario struct {
	name string
	// cfg changes the default configuration.
	cfg func(*Config)
	// preambleDelta is added to the configured preamble length to give the number of preamble windows the stream has.
	preambleDelta int
	// preambleTone replaces the tone of the preamble window with that index (a negative tone is a silent window).
	preambleTone map[int]int
	// payload is the number of random data symbols after the preamble; second > 0 adds a second transmission of that many random symbols after gap
	// silent windows.
	payload, second, gap int
	// lead and tail are the silent windows before and after.
	lead, tail int
	// snr is the signal-to-noise ratio in dB of the noise added over everything (0: none).
	snr float32
	// gain scales the whole signal before the noise (0: 1).
	gain float32
	// quietNoise is the amplitude of noise in the silent windows (lead, gap, tail): a window between a tenth of the energy threshold and the threshold
	// is counted as silence; one below a tenth of it is dropped without a count.
	quietNoise float32
	// shiftHz moves every tone by that many Hz, as a carrier offset does.
	shiftHz float32
	// impair changes the samples of the whole stream; sps is samples per symbol; lead is the first signal window.
	impair func(s []float32, sps, lead int)
	// noiseOnly sends noise and no signal.
	noiseOnly bool
	// seed seeds the noise and the payload.
	seed uint32
	// prime, when set, is called before each window with the window's number (from 0, the first of the lead) and may set the demodulator's state: it
	// puts the decoder in states the stream cannot reach by itself.
	prime func(d *Demodulator, window int)
}

// tones configures an M-FSK of the given bits per symbol with short symbols (Validate lengthens them when the tones would not fit).
func tones(bits int) func(*Config) {
	return func(c *Config) { c.SampleRate = 96000; c.SamplesPerSymbol = 96; c.BitsPerSymbol = bits }
}

func with(bits int, f func(*Config)) func(*Config) {
	return func(c *Config) { tones(bits)(c); f(c) }
}

func zeroWindows(from, to int) func([]float32, int, int) {
	return func(s []float32, sps, lead int) {
		for i := (lead + from) * sps; i < (lead+to)*sps && i < len(s); i++ {
			s[i] = 0
		}
	}
}

func scaleWindows(from, to int, g float32) func([]float32, int, int) {
	return func(s []float32, sps, lead int) {
		for i := (lead + from) * sps; i < (lead+to)*sps && i < len(s); i++ {
			s[i] *= g
		}
	}
}

// droop scales the signal by a gain that falls linearly from 1 to end over n windows.
func droop(end float32, n int) func([]float32, int, int) {
	return func(s []float32, sps, lead int) {
		start := lead * sps
		total := n * sps
		for k := start; k < len(s); k++ {
			g := end
			if k-start < total {
				g = 1 + (end-1)*float32(k-start)/float32(total)
			}
			s[k] *= g
		}
	}
}

func goldenScenarios() []goldenScenario {
	var sc []goldenScenario
	add := func(s goldenScenario) { sc = append(sc, s) }

	// Clean, every order, the default configuration, the envelopes, the preamble lengths (0 means no preamble at all).
	add(goldenScenario{name: "default_4fsk_clean", cfg: func(c *Config) {}, payload: 8, lead: 5, tail: 6, seed: 1})
	add(goldenScenario{name: "default_4fsk_snr35", cfg: func(c *Config) {}, payload: 8, lead: 5, tail: 6, snr: 35, seed: 11})
	for i, bits := range []int{1, 2, 3, 4, 5, 6, 7, 8} {
		n := 40
		if bits >= 7 {
			n = 14
		}
		add(goldenScenario{name: fmt.Sprintf("clean_%dfsk", 1<<bits), cfg: tones(bits), payload: n, lead: 5, tail: 6, seed: uint32(2 + i)})
	}
	add(goldenScenario{name: "rect_envelope", cfg: with(2, func(c *Config) { c.Envelope = "rect" }), payload: 40, lead: 5, tail: 6, seed: 12})
	for i, pl := range []int{0, 1, 2, 3, 4, 5, 8, 20} {
		add(goldenScenario{name: fmt.Sprintf("preamble_%d", pl), cfg: with(2, func(c *Config) { c.PreambleLength = pl }), payload: 30, lead: 5, tail: 6, snr: 30, seed: uint32(15 + i)})
	}
	for i, pl := range []int{0, 3, 6} {
		add(goldenScenario{name: fmt.Sprintf("preamble_%d_8fsk", pl), cfg: with(3, func(c *Config) { c.PreambleLength = pl }), payload: 30, lead: 5, tail: 6, snr: 30, seed: uint32(25 + i)})
	}

	// Noise, from clean to hopeless.
	for i, snr := range []float32{45, 35, 30, 26, 22, 18, 14, 10, 6} {
		add(goldenScenario{name: fmt.Sprintf("4fsk_snr%d", int(snr)), cfg: tones(2), payload: 50, lead: 5, tail: 6, snr: snr, seed: uint32(30 + i)})
	}
	for i, snr := range []float32{40, 30, 24, 20, 16, 12} {
		add(goldenScenario{name: fmt.Sprintf("8fsk_snr%d", int(snr)), cfg: tones(3), payload: 50, lead: 5, tail: 6, snr: snr, seed: uint32(40 + i)})
	}
	for i, snr := range []float32{40, 30, 25, 20, 16} {
		add(goldenScenario{name: fmt.Sprintf("16fsk_snr%d", int(snr)), cfg: tones(4), payload: 50, lead: 5, tail: 6, snr: snr, seed: uint32(50 + i)})
	}
	for i, snr := range []float32{30, 22, 14} {
		add(goldenScenario{name: fmt.Sprintf("64fsk_snr%d", int(snr)), cfg: tones(6), payload: 24, lead: 5, tail: 6, snr: snr, seed: uint32(60 + i)})
	}
	for i, snr := range []float32{30, 20, 12} {
		add(goldenScenario{name: fmt.Sprintf("256fsk_snr%d", int(snr)), cfg: with(8, func(c *Config) { c.PreambleLength = 8 }), payload: 10, lead: 3, tail: 3, snr: snr, seed: uint32(65 + i)})
	}
	for i, snr := range []float32{35, 24, 16} {
		add(goldenScenario{name: fmt.Sprintf("2fsk_snr%d", int(snr)), cfg: tones(1), payload: 50, lead: 5, tail: 6, snr: snr, seed: uint32(70 + i)})
	}

	// Gain, droop, a shifted frequency, damage inside the stream.
	for i, g := range []float32{3.0, 1.6, 0.7, 0.4, 0.2} {
		add(goldenScenario{name: fmt.Sprintf("4fsk_gain_%g", g), cfg: tones(2), payload: 40, lead: 5, tail: 6, snr: 30, gain: g, seed: uint32(75 + i)})
	}
	add(goldenScenario{name: "4fsk_droop_to_half", cfg: tones(2), payload: 60, lead: 5, tail: 6, snr: 30, impair: droop(0.5, 50), seed: 80})
	add(goldenScenario{name: "4fsk_rise_to_double", cfg: tones(2), payload: 60, lead: 5, tail: 6, snr: 30, impair: droop(2.0, 50), seed: 81})
	for i, hz := range []float32{-300, -100, -30, 30, 100, 300, 480} {
		add(goldenScenario{name: fmt.Sprintf("4fsk_shift_%+g", hz), cfg: tones(2), payload: 40, lead: 5, tail: 6, snr: 35, shiftHz: hz, seed: uint32(85 + i)})
	}
	for i, hz := range []float32{-250, -60, 60, 250} {
		add(goldenScenario{name: fmt.Sprintf("8fsk_shift_%+g", hz), cfg: tones(3), payload: 40, lead: 5, tail: 6, snr: 35, shiftHz: hz, seed: uint32(95 + i)})
	}
	add(goldenScenario{name: "4fsk_payload_dropout", cfg: tones(2), payload: 50, lead: 5, tail: 6, snr: 35, impair: zeroWindows(30, 34), seed: 100})
	add(goldenScenario{name: "4fsk_payload_spike", cfg: tones(2), payload: 50, lead: 5, tail: 6, snr: 35, impair: scaleWindows(35, 37, 3.0), seed: 101})
	for j := 0; j <= 9; j++ { // a silent window inside the preamble
		add(goldenScenario{name: fmt.Sprintf("4fsk_silent_preamble_window_%d", j), cfg: with(2, func(c *Config) { c.PreambleLength = 8 }), payload: 24, lead: 5, tail: 4, snr: 35, impair: zeroWindows(j, j+1), seed: uint32(110 + j)})
	}
	for j := 0; j <= 7; j++ { // a weak window inside the preamble
		add(goldenScenario{name: fmt.Sprintf("4fsk_weak_preamble_window_%d", j), cfg: with(2, func(c *Config) { c.PreambleLength = 8 }), payload: 24, lead: 5, tail: 4, snr: 35, impair: scaleWindows(j, j+1, 0.15), seed: uint32(125 + j)})
	}

	// Preambles that are wrong: one tone off at every position (the preamble is tone 0, then the highest, alternating), runs of wrong tones around the
	// number of errors the receiver forgives (2, and 6 from 8 bits), short and long preambles.
	for j := 0; j < 8; j++ {
		add(goldenScenario{name: fmt.Sprintf("4fsk_preamble_wrong_tone_at_%d", j), cfg: with(2, func(c *Config) { c.PreambleLength = 8 }), payload: 24, lead: 5, tail: 4, snr: 35, preambleTone: map[int]int{j: 1}, seed: uint32(140 + j)})
	}
	for run := 1; run <= 5; run++ {
		wrong := map[int]int{}
		for k := 0; k < run; k++ {
			wrong[2+k] = 1
		}
		add(goldenScenario{name: fmt.Sprintf("4fsk_preamble_wrong_run_%d", run), cfg: with(2, func(c *Config) { c.PreambleLength = 8 }), payload: 24, lead: 5, tail: 4, snr: 35, preambleTone: wrong, seed: uint32(150 + run)})
	}
	for run := 1; run <= 9; run++ {
		wrong := map[int]int{}
		for k := 0; k < run; k++ {
			wrong[3+k] = 100 // the tones of the sweep below are made from this offset
		}
		add(goldenScenario{name: fmt.Sprintf("8bit_preamble_wrong_run_%d", run), cfg: with(8, func(c *Config) { c.PreambleLength = 14 }), payload: 6, lead: 3, tail: 2, snr: 35, preambleTone: wrong, seed: uint32(160 + run)})
	}
	for d := 0; d <= 5; d++ { // tones off by d from the expected one, in the preamble of an 8-bit receiver (tolerance 2) and of a 4-bit one
		near := map[int]int{}
		for k := 0; k < 14; k++ {
			if k&1 == 0 {
				near[k] = d
			} else {
				near[k] = 255 - d
			}
		}
		add(goldenScenario{name: fmt.Sprintf("8bit_preamble_tones_off_by_%d", d), cfg: with(8, func(c *Config) { c.PreambleLength = 14 }), payload: 6, lead: 3, tail: 2, snr: 35, preambleTone: near, seed: uint32(170 + d)})
	}
	for d := 0; d <= 3; d++ {
		near4 := map[int]int{}
		for k := 0; k < 8; k++ {
			if k&1 == 0 {
				near4[k] = d
			} else {
				near4[k] = 3 - d
			}
		}
		add(goldenScenario{name: fmt.Sprintf("2bit_preamble_tones_off_by_%d", d), cfg: with(2, func(c *Config) { c.PreambleLength = 8 }), payload: 20, lead: 3, tail: 2, snr: 35, preambleTone: near4, seed: uint32(180 + d)})
	}
	for d := 0; d <= 4; d++ { // one tone of an 8-bit preamble off by d, at both ends of the range
		add(goldenScenario{name: fmt.Sprintf("8bit_preamble_low_end_off_by_%d", d), cfg: with(8, func(c *Config) { c.PreambleLength = 8 }), payload: 6, lead: 3, tail: 2, snr: 35, preambleTone: map[int]int{0: d, 2: d, 4: d, 6: d}, seed: uint32(190 + d)})
		add(goldenScenario{name: fmt.Sprintf("8bit_preamble_high_end_off_by_%d", d), cfg: with(8, func(c *Config) { c.PreambleLength = 8 }), payload: 6, lead: 3, tail: 2, snr: 35, preambleTone: map[int]int{1: 255 - d, 3: 255 - d, 5: 255 - d, 7: 255 - d}, seed: uint32(195 + d)})
	}
	for _, d := range []int{-3, -2, -1, 1, 2, 3} { // the preamble windows of the middle of the range
		add(goldenScenario{name: fmt.Sprintf("8bit_preamble_mid_tone_off_by_%+d", d), cfg: with(8, func(c *Config) { c.PreambleLength = 8 }), payload: 6, lead: 3, tail: 2, snr: 35, preambleTone: map[int]int{0: 128 + d, 2: 128 + d, 4: 128 + d}, seed: uint32(200 + d + 3)})
	}
	for _, delta := range []int{-6, -3, -2, -1, 1, 2, 5} {
		add(goldenScenario{name: fmt.Sprintf("4fsk_preamble_delta_%+d", delta), cfg: with(2, func(c *Config) { c.PreambleLength = 8 }), preambleDelta: delta, payload: 24, lead: 5, tail: 4, snr: 35, seed: uint32(210 + delta + 6)})
	}
	add(goldenScenario{name: "4fsk_no_preamble", cfg: with(2, func(c *Config) { c.PreambleLength = 8 }), preambleDelta: -8, payload: 30, lead: 5, tail: 4, snr: 35, seed: 220})

	// Silences before the transmission of every length around the gap (4), and gaps of 7; two transmissions.
	for lead := 0; lead <= 8; lead++ {
		add(goldenScenario{name: fmt.Sprintf("4fsk_lead_%d", lead), cfg: tones(2), payload: 20, lead: lead, tail: 6, snr: 32, seed: uint32(230 + lead)})
	}
	for lead := 0; lead <= 9; lead += 3 {
		add(goldenScenario{name: fmt.Sprintf("4fsk_gap7_lead_%d", lead), cfg: with(2, func(c *Config) { c.TransmissionGap = 7 }), payload: 20, lead: lead, tail: 6, snr: 32, seed: uint32(245 + lead)})
	}
	for i, gap := range []int{1, 3, 5, 9, 25} {
		add(goldenScenario{name: fmt.Sprintf("4fsk_two_transmissions_gap%d", gap), cfg: tones(2), payload: 16, second: 16, gap: gap, lead: 5, tail: 6, snr: 32, seed: uint32(260 + i)})
	}

	// Signals around the energy threshold: the first window of the signal decides whether the transmission starts; fine gain steps put a window on each
	// side of the limits (the threshold at the target SNR, and a tenth of it for the coarse check).
	for i := 0; i < 36; i++ {
		g := 0.06 + 0.01*float32(i)
		add(goldenScenario{name: fmt.Sprintf("4fsk_threshold_sweep_gain_%02d", i), cfg: tones(2), payload: 10, lead: 6, tail: 3, gain: g, seed: uint32(270 + i)})
	}
	for i := 0; i < 24; i++ { // noise energy per window around the coarse threshold
		amp := 0.03 + 0.0025*float32(i)
		add(goldenScenario{name: fmt.Sprintf("noise_only_coarse_sweep_%02d", i), cfg: tones(2), noiseOnly: true, payload: 24, gain: amp, seed: uint32(310 + i)})
	}
	add(goldenScenario{name: "noise_only_weak", cfg: tones(2), noiseOnly: true, payload: 60, gain: 0.003, seed: 340})
	add(goldenScenario{name: "noise_only_strong", cfg: tones(2), noiseOnly: true, payload: 60, gain: 0.3, seed: 341})
	add(goldenScenario{name: "noise_only_strong_8fsk", cfg: tones(3), noiseOnly: true, payload: 60, gain: 0.5, seed: 342})
	add(goldenScenario{name: "noise_only_strong_16fsk", cfg: tones(4), noiseOnly: true, payload: 60, gain: 0.5, seed: 343})
	add(goldenScenario{name: "noise_only_strong_64fsk", cfg: tones(6), noiseOnly: true, payload: 30, gain: 0.5, seed: 344})
	add(goldenScenario{name: "noise_only_strong_256fsk", cfg: tones(8), noiseOnly: true, payload: 12, gain: 0.5, seed: 345})

	// The weakest tone the receiver accepts: the magnitude of the detected tone (about 0.69 for a clean stream) against EnergyThreshold scaled by 0.5 (up to
	// 4 bits), 0.6 (5 to 7 bits) or 0.3 (8 bits). The threshold is raised to bring the limit through the magnitudes of the stream, which noise spreads.
	for _, tc := range []struct {
		bits   int
		factor float32
	}{{2, 0.5}, {4, 0.5}, {5, 0.6}, {7, 0.6}, {8, 0.3}} {
		for i := 0; i < 14; i++ {
			x := 0.69 / tc.factor * (0.78 + 0.035*float32(i))
			n := 24
			if tc.bits >= 7 {
				n = 8
			}
			add(goldenScenario{name: fmt.Sprintf("min_magnitude_%dbit_threshold_%02d", tc.bits, i), cfg: with(tc.bits, func(c *Config) { c.PreambleLength = 8 }), payload: n, lead: 3, tail: 2, snr: 22, seed: uint32(400 + tc.bits*20 + i),
				prime: func(d *Demodulator, w int) {
					if w == 0 {
						d.cfg.EnergyThreshold = x
					}
				}})
		}
	}

	// Seed sweeps at SNRs where the tone detection rejects windows whose two strongest tones are close, and the preamble errors pile up.
	for i := 0; i < 16; i++ {
		add(goldenScenario{name: fmt.Sprintf("8fsk_sweep_snr14_%02d", i), cfg: tones(3), payload: 30, lead: 5, tail: 4, snr: 14, seed: uint32(600 + i)})
	}
	for i := 0; i < 16; i++ {
		add(goldenScenario{name: fmt.Sprintf("16fsk_sweep_snr12_%02d", i), cfg: tones(4), payload: 30, lead: 5, tail: 4, snr: 12, seed: uint32(620 + i)})
	}
	for i := 0; i < 12; i++ {
		add(goldenScenario{name: fmt.Sprintf("4fsk_sweep_snr6_%02d", i), cfg: with(2, func(c *Config) { c.PreambleLength = 8 }), payload: 30, lead: 5, tail: 4, snr: 6, seed: uint32(640 + i)})
	}
	for i := 0; i < 8; i++ {
		add(goldenScenario{name: fmt.Sprintf("256fsk_sweep_snr6_%02d", i), cfg: with(8, func(c *Config) { c.PreambleLength = 10 }), payload: 6, lead: 3, tail: 2, snr: 6, seed: uint32(660 + i)})
	}
	for i := 0; i < 8; i++ {
		add(goldenScenario{name: fmt.Sprintf("2fsk_sweep_snr0_%02d", i), cfg: with(1, func(c *Config) { c.PreambleLength = 6 }), payload: 30, lead: 5, tail: 4, snr: 0.5, seed: uint32(680 + i)})
	}

	// Silences with a little noise: the windows between a tenth of the energy threshold and the threshold are counted as silence, so that the gap can run
	// out. (Windows with no noise at all are dropped before the count.) A transmission, once active, does not end by itself.
	for lead := 0; lead <= 8; lead++ {
		add(goldenScenario{name: fmt.Sprintf("4fsk_quiet_lead_%d", lead), cfg: tones(2), payload: 16, lead: lead, tail: 6, quietNoise: 0.05, snr: 32, seed: uint32(800 + lead)})
	}
	for lead := 0; lead <= 9; lead += 3 {
		add(goldenScenario{name: fmt.Sprintf("4fsk_quiet_gap7_lead_%d", lead), cfg: with(2, func(c *Config) { c.TransmissionGap = 7 }), payload: 16, lead: lead, tail: 6, quietNoise: 0.05, snr: 32, seed: uint32(815 + lead)})
	}
	for i, amp := range []float32{0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12} {
		add(goldenScenario{name: fmt.Sprintf("4fsk_quiet_amp_sweep_%d", i), cfg: tones(2), payload: 16, lead: 8, tail: 3, quietNoise: amp, snr: 32, seed: uint32(830 + i)})
	}
	for gap := 1; gap <= 9; gap++ {
		add(goldenScenario{name: fmt.Sprintf("4fsk_quiet_two_transmissions_gap%d_idle_between", gap), cfg: with(2, func(c *Config) { c.PreambleLength = 6 }), payload: 6, second: 8, gap: gap, lead: 2, tail: 3, quietNoise: 0.05, snr: 32, seed: uint32(840 + gap),
			prime: func(d *Demodulator, w int) {
				if w == 2+6+6 { // the first window of the gap: the first transmission is over, and the receiver idle
					d.active = false
				}
			}})
	}
	for _, w := range []int{12, 13, 14} { // idle after the lock, in a noisy tail: the gap runs out, the lost lock is counted, and the next transmission starts afresh
		add(goldenScenario{name: fmt.Sprintf("primed_idle_in_quiet_tail_window_%d", w), cfg: with(2, func(c *Config) { c.PreambleLength = 6 }), payload: 6, lead: 2, tail: 14, quietNoise: 0.05, snr: 32, seed: uint32(855 + w),
			prime: func(d *Demodulator, win int) {
				if win == w {
					d.active = false
				}
			}})
	}
	add(goldenScenario{name: "primed_negative_min_magnitude_silence", cfg: with(2, func(c *Config) { c.PreambleLength = 6 }), payload: 6, lead: 2, tail: 8, snr: 0, seed: 870,
		prime: func(d *Demodulator, w int) {
			if w == 0 {
				d.cfg.EnergyThreshold = -1
			}
		}})

	// States the stream cannot reach by itself: the receiver idle while a preamble is under way, a fixed threshold only, a transmission left half done.
	for i := 0; i < 12; i++ { // idle, with a preamble under way: the threshold is half the base one
		g := 0.12 + 0.01*float32(i)
		add(goldenScenario{name: fmt.Sprintf("primed_preamble_under_way_threshold_sweep_%02d", i), cfg: tones(2), payload: 10, lead: 6, tail: 2, gain: g, seed: uint32(700 + i),
			prime: func(d *Demodulator, w int) {
				if w < 6 {
					d.preambleCount = 1
				}
			}})
	}
	add(goldenScenario{name: "primed_fixed_threshold", cfg: tones(2), payload: 20, lead: 5, tail: 4, snr: 35, seed: 720,
		prime: func(d *Demodulator, w int) {
			if w == 0 {
				d.targetSNR = 500
			}
		}})
	for i := 0; i < 8; i++ {
		g := 0.02 + 0.015*float32(i)
		add(goldenScenario{name: fmt.Sprintf("primed_fixed_threshold_sweep_%02d", i), cfg: tones(2), payload: 10, lead: 6, tail: 2, gain: g, seed: uint32(721 + i),
			prime: func(d *Demodulator, w int) {
				if w == 0 {
					d.targetSNR = 500
				}
			}})
	}
	for _, w := range []int{20, 21, 22, 23} { // the transmission ends in the middle: the receiver is idle again, as after a gap, with its lock counted
		add(goldenScenario{name: fmt.Sprintf("primed_idle_after_lock_window_%d", w), cfg: with(2, func(c *Config) { c.PreambleLength = 8 }), payload: 24, lead: 3, tail: 8, snr: 35, seed: uint32(740 + w),
			prime: func(d *Demodulator, win int) {
				if win == w {
					d.active = false
				}
			}})
	}
	for _, w := range []int{9, 10, 11} { // idle after a lock, in silence: the gap resets the state and counts the lost lock
		add(goldenScenario{name: fmt.Sprintf("primed_idle_in_silence_window_%d", w), cfg: with(2, func(c *Config) { c.PreambleLength = 6 }), payload: 6, lead: 3, tail: 14, snr: 0, seed: uint32(760 + w),
			prime: func(d *Demodulator, win int) {
				if win >= w && win < w+8 {
					d.active = false
				}
			}})
	}
	for _, w := range []int{4, 5, 6, 7} {
		add(goldenScenario{name: fmt.Sprintf("primed_idle_mid_preamble_window_%d", w), cfg: with(2, func(c *Config) { c.PreambleLength = 8 }), payload: 10, lead: 3, tail: 6, snr: 35, seed: uint32(780 + w),
			prime: func(d *Demodulator, win int) {
				if win == w {
					d.active = false
					d.preambleCount = 0
				}
			}})
	}
	return sc
}

// goldenSeedShift is added to every seed (MFSK_GOLDEN_SEED_SHIFT).
func goldenSeedShift() uint32 {
	n, _ := strconv.Atoi(os.Getenv("MFSK_GOLDEN_SEED_SHIFT"))
	return uint32(n)
}

// goldenStream builds the scenario's samples: the windows are rendered tone by tone, as the modulator does, but from a list of tones that the scenario
// may damage.
func goldenStream(t testing.TB, sc goldenScenario) (cfg Config, samples []float32) {
	t.Helper()
	cfg = DefaultConfig()
	sc.cfg(&cfg)
	require.NoError(t, cfg.Validate())
	sps := cfg.SamplesPerSymbol
	m := cfg.toneCount()
	r := rng((sc.seed+goldenSeedShift())*2654435761 + 1)
	if sc.noiseOnly {
		samples = make([]float32, sc.payload*sps)
	} else {
		var windows []int // the tone of each window, -1 for silence
		silence := func(n int) {
			for range n {
				windows = append(windows, -1)
			}
		}
		packet := func(n int) {
			preamble := cfg.PreambleLength + sc.preambleDelta
			for k := 0; k < preamble; k++ {
				tone := 0
				if k&1 == 1 {
					tone = m - 1
				}
				if o, ok := sc.preambleTone[k]; ok {
					tone = o
				}
				windows = append(windows, tone)
			}
			for range n {
				windows = append(windows, int(r.next())&(m-1))
			}
		}
		silence(sc.lead)
		packet(sc.payload)
		if sc.second > 0 {
			silence(sc.gap)
			packet(sc.second)
		}
		silence(sc.tail)
		silent := make([]bool, len(windows))
		for w, tone := range windows {
			silent[w] = tone < 0
		}
		table := newToneTable(cfg)
		samples = make([]float32, len(windows)*sps)
		for w, tone := range windows {
			if tone < 0 {
				continue
			}
			phase := table.phases[tone]
			inc := table.incr[tone] + 2*math32.Pi*sc.shiftHz/cfg.SampleRate
			for i := range sps {
				samples[w*sps+i] = table.envelope[i] * math32.Sin(phase)
				phase += inc
				if phase > twoPi {
					phase -= twoPi
				}
			}
			table.phases[tone] = phase
		}
		if sc.gain != 0 {
			for i := range samples {
				samples[i] *= sc.gain
			}
		}
		if sc.impair != nil {
			sc.impair(samples, sps, sc.lead)
		}
		if sc.quietNoise != 0 {
			for w, isSilent := range silent {
				for i := w * sps; isSilent && i < (w+1)*sps; i++ {
					samples[i] += sc.quietNoise * r.gauss()
				}
			}
		}
	}
	if sc.snr != 0 || sc.noiseOnly {
		var power float32
		active := 0
		for _, v := range samples {
			power += v * v
			if v != 0 {
				active++
			}
		}
		amp := float32(0)
		if sc.noiseOnly {
			amp = sc.gain
		} else if power > 0 {
			// noise relative to the power of the signal's own samples
			amp = math32.Sqrt(power/float32(active)) * math32.Pow(10, -sc.snr/20)
		}
		for i := range samples {
			samples[i] += amp * r.gauss()
		}
	}
	return cfg, samples
}

// goldenState holds the demodulator's whole state: the integers and booleans as bytes (to hash), the floats as they are.
type goldenState struct {
	ints   []byte
	floats []float32
}

func (g *goldenState) i(v int) { g.ints = binary.LittleEndian.AppendUint64(g.ints, uint64(int64(v))) }
func (g *goldenState) b(v bool) {
	if v {
		g.i(1)
	} else {
		g.i(0)
	}
}
func (g *goldenState) f(v float32) { g.floats = append(g.floats, v) }

// goldenFloatFieldNames names the floating-point values of snapshot, in order.
var goldenFloatFieldNames = []string{
	"rawSignalSum", "signalPowerSum", "noisePowerSum", "pllPhase", "pllFrequencyOffset", "qualitySNR", "qualitySignalStrength",
}

// snapshot records everything decodeSymbol can change, plus the numbers Quality derives from the state.
func snapshot(d *Demodulator, symbol int) goldenState {
	var g goldenState
	g.i(symbol)
	g.b(d.active)
	g.i(d.preambleCount)
	g.i(d.preambleErrors)
	g.i(d.silenceCount)
	g.i(d.totalSamplesProcessed)
	g.i(d.transmissionStartIdx)
	g.i(d.transmissionEndIdx)
	g.i(d.preambleStartIdx)
	g.i(d.packetStartIdx)
	g.i(d.lockAcquiredIdx)
	g.i(d.lockLostIdx)
	g.i(d.lockCount)
	g.i(d.unlockCount)
	g.i(d.rawSignalCount)
	g.i(d.snrSampleCount)
	g.f(d.rawSignalSum)
	g.f(d.signalPowerSum)
	g.f(d.noisePowerSum)
	g.f(d.pllLoop.Phase())
	g.f(d.pllLoop.FrequencyOffset())
	q := d.Quality()
	g.f(q.SNR)
	g.f(q.SignalStrength)
	return g
}

type goldenTrace struct {
	windows  int
	discrete []string    // for every window: the symbol and a hash of the integer state
	floating [][]float32 // each row: the window number, then the floating-point state, for every goldenFloatEvery-th window and the last
	text     *strings.Builder
}

// runGolden feeds the scenario to decodeSymbol window by window, as Process does, and returns the traces.
func runGolden(t testing.TB, sc goldenScenario, dump bool) goldenTrace {
	cfg, samples := goldenStream(t, sc)
	d, err := NewDemodulator(cfg)
	require.NoError(t, err)
	win := cfg.SamplesPerSymbol
	tr := goldenTrace{}
	if dump {
		tr.text = &strings.Builder{}
	}
	for off := 0; off+win <= len(samples); off += win {
		if sc.prime != nil {
			sc.prime(d, off/win)
		}
		sym := d.decodeSymbol(samples[off : off+win])
		d.totalSamplesProcessed += win // Process counts the window after decoding it
		st := snapshot(d, sym)
		h := sha256.Sum256(st.ints)
		tr.windows++
		tr.discrete = append(tr.discrete, fmt.Sprintf("%d:%s", sym, hex.EncodeToString(h[:])[:6]))
		if tr.windows%goldenFloatEvery == 0 || off+2*win > len(samples) {
			tr.floating = append(tr.floating, append([]float32{float32(tr.windows)}, st.floats...))
		}
		if dump {
			fmt.Fprintf(tr.text, "%d sym=%d ints=%x floats=%v\n", tr.windows, sym, st.ints, st.floats)
		}
	}
	return tr
}

func goldenFloatLines(name string, rows [][]float32) []string {
	var out []string
	for _, r := range rows {
		s := []string{name, fmt.Sprint(int(r[0]))}
		for _, v := range r[1:] {
			s = append(s, strconv.FormatFloat(float64(v), 'g', 7, 32))
		}
		out = append(out, strings.Join(s, " "))
	}
	return out
}

// readGolden returns the lines of a golden file by scenario, each without the scenario name.
func readGolden(path string) map[string][]string {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	out := map[string][]string{}
	for _, ln := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		if f := strings.Fields(ln); len(f) > 2 && !strings.HasPrefix(ln, "#") {
			out[f[0]] = append(out[f[0]], strings.Join(f[1:], " "))
		}
	}
	return out
}

// compareDiscreteGolden checks every window of a scenario against the golden.
func compareDiscreteGolden(t *testing.T, want map[string][]string, name string, got []string) {
	t.Helper()
	rows, ok := want[name]
	if !ok {
		t.Errorf("%s: no discrete golden for this scenario", name)
		return
	}
	w := strings.Fields(rows[0])
	if w[0] != fmt.Sprintf("windows=%d", len(got)) {
		t.Errorf("%s: golden has %s, the run has windows=%d", name, w[0], len(got))
		return
	}
	w = w[1:]
	for i := range got {
		if got[i] != w[i] {
			t.Errorf("%s: window %d: symbol and state %s, golden %s (symbol:hash of the integer state)", name, i+1, got[i], w[i])
			return
		}
	}
}

// compareFloatGolden checks a scenario's recorded floating-point rows against the run's.
// goldenPhaseAbsTol is the tolerance of pllPhase, an angle in [-pi, pi]. The loop's phase was once unbounded (hundreds of radians, which the relative
// tolerance covered); wrapped, it is small, and in the streams whose tones are off by one or two bins, where the loop is driven by large errors, arm64
// and amd64 end up up to 0.083 rad apart in 2 recorded windows (the symbols, and every other field, agree).
const goldenPhaseAbsTol = 0.2

func compareFloatGolden(t *testing.T, want map[string][]string, name string, rows [][]float32) {
	t.Helper()
	w := want[name]
	if len(w) != len(rows) {
		t.Errorf("%s: %d floating-point rows, golden has %d", name, len(rows), len(w))
		return
	}
	for i, r := range rows {
		f := strings.Fields(w[i])
		if len(f) != len(r) || f[0] != fmt.Sprint(int(r[0])) {
			t.Errorf("%s: row %d is window %v with %d values, golden has %q", name, i, r[0], len(r)-1, w[i])
			return
		}
		for j := 1; j < len(r); j++ {
			g, err := strconv.ParseFloat(f[j], 32)
			require.NoError(t, err)
			diff := math.Abs(float64(r[j]) - g)
			tol := goldenFloatAbsTol + goldenFloatRelTol*math.Abs(g)
			if goldenFloatFieldNames[j-1] == "pllPhase" {
				tol = goldenPhaseAbsTol
			}
			if !(diff <= tol) {
				t.Errorf("%s: window %v: %s = %v, golden %v", name, r[0], goldenFloatFieldNames[j-1], r[j], g)
				return
			}
		}
	}
}

func TestDemodulatorGolden(t *testing.T) {
	update := os.Getenv("MFSK_GOLDEN_UPDATE") != ""
	dumpDir := os.Getenv("MFSK_GOLDEN_DUMP")
	shifted := os.Getenv("MFSK_GOLDEN_SEED_SHIFT") != ""
	discretePath := filepath.Join("testdata", "golden_discrete.txt")
	floatPath := filepath.Join("testdata", "golden_float.txt")
	wantDiscrete := readGolden(discretePath)
	wantFloat := readGolden(floatPath)
	scenarios := goldenScenarios()
	var discreteLines, floatLines []string
	for _, sc := range scenarios {
		tr := runGolden(t, sc, dumpDir != "")
		require.Greater(t, tr.windows, 0, sc.name)
		discreteLines = append(discreteLines, fmt.Sprintf("%s windows=%d %s", sc.name, tr.windows, strings.Join(tr.discrete, " ")))
		floatLines = append(floatLines, goldenFloatLines(sc.name, tr.floating)...)
		if dumpDir != "" {
			require.NoError(t, os.MkdirAll(dumpDir, 0o755))
			require.NoError(t, os.WriteFile(filepath.Join(dumpDir, sc.name+".txt"), []byte(tr.text.String()), 0o644))
		}
		if update || shifted {
			continue
		}
		compareDiscreteGolden(t, wantDiscrete, sc.name, tr.discrete)
		compareFloatGolden(t, wantFloat, sc.name, tr.floating)
	}
	if update {
		require.NoError(t, os.MkdirAll("testdata", 0o755))
		hdr := "# written by MFSK_GOLDEN_UPDATE=1 go test -run TestDemodulatorGolden (see demodulator_golden_test.go)\n"
		require.NoError(t, os.WriteFile(discretePath, []byte(hdr+"# one line per scenario: windows, then for every window the symbol and a hash of the integer state\n"+strings.Join(discreteLines, "\n")+"\n"), 0o644))
		require.NoError(t, os.WriteFile(floatPath, []byte(hdr+"# one line per recorded window: scenario, window, then the floating-point state in the order of goldenFloatFieldNames\n"+strings.Join(floatLines, "\n")+"\n"), 0o644))
		return
	}
	var names []string
	for n := range wantDiscrete {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		found := false
		for _, sc := range scenarios {
			found = found || sc.name == n
		}
		if !found {
			t.Errorf("golden has scenario %q that the test no longer runs", n)
		}
	}
}

func findScenario(t testing.TB, name string) goldenScenario {
	t.Helper()
	for _, s := range goldenScenarios() {
		if s.name == name {
			return s
		}
	}
	t.Fatalf("no scenario %q", name)
	return goldenScenario{}
}

// The golden's streams are what the modulator sends: a stream built by goldenStream without damage equals the modulator's output for the same symbols.
func TestGoldenStreamMatchesModulator(t *testing.T) {
	sc := goldenScenario{name: "check", cfg: tones(2), payload: 12, seed: 5}
	cfg, samples := goldenStream(t, sc)
	r := rng((sc.seed+goldenSeedShift())*2654435761 + 1)
	symbols := make([]byte, sc.payload)
	for i := range symbols {
		symbols[i] = byte(r.next()) & byte(cfg.toneCount()-1)
	}
	mod, err := NewModulator(cfg)
	require.NoError(t, err)
	in, err := buffer.NewBits(cfg.BitsPerSymbol)
	require.NoError(t, err)
	_, err = in.Write(symbols)
	require.NoError(t, err)
	in.Reset()
	est := mod.Process(nil, in)
	in.Reset()
	buf := buffer.New(make([]float32, 0, est))
	require.Equal(t, est, mod.Process(buf, in))
	require.Equal(t, buf.Items(), samples)
}

// An empty window decodes to nothing and changes nothing.
func TestDecodeSymbolEmptyWindow(t *testing.T) {
	d, err := NewDemodulator(DefaultConfig())
	require.NoError(t, err)
	before := snapshot(d, -1)
	require.Equal(t, -1, d.decodeSymbol(nil))
	require.Equal(t, before, snapshot(d, -1))
}

// maxAllocsPerWindow4FSK is the number of allocations dsp.Goertzel makes for the four tones of a window: it converts the window to an interface and
// takes a view of it. decodeSymbol itself allocates nothing.
const maxAllocsPerWindow4FSK = 7

// decodeSymbol allocates no more per symbol than the tone detection it calls: the split into steps must not add any.
func TestDecodeSymbolAllocationsDoNotGrow(t *testing.T) {
	cfg, samples := goldenStream(t, findScenario(t, "4fsk_snr30"))
	d, err := NewDemodulator(cfg)
	require.NoError(t, err)
	win := cfg.SamplesPerSymbol
	n := len(samples) / win
	i := 0
	allocs := testing.AllocsPerRun(n, func() {
		d.decodeSymbol(samples[(i%n)*win : (i%n+1)*win])
		d.totalSamplesProcessed += win
		i++
	})
	require.LessOrEqual(t, int(allocs), maxAllocsPerWindow4FSK, "allocations per decodeSymbol")
}

// TestDemodulatorGoldenScenariosReachTheBranches is the other half of the golden: a golden that never enters a branch proves nothing about it. It runs
// every scenario and counts what the state shows.
func TestDemodulatorGoldenScenariosReachTheBranches(t *testing.T) {
	var silent, preamble, payload, locks, resets int
	for _, sc := range goldenScenarios() {
		cfg, samples := goldenStream(t, sc)
		d, err := NewDemodulator(cfg)
		require.NoError(t, err)
		win := cfg.SamplesPerSymbol
		for off := 0; off+win <= len(samples); off += win {
			if sc.prime != nil {
				sc.prime(d, off/win)
			}
			active, count := d.active, d.silenceCount
			sym := d.decodeSymbol(samples[off : off+win])
			d.totalSamplesProcessed += win
			switch {
			case sym >= 0:
				payload++
			case !d.active:
				silent++
			case d.preambleCount < cfg.PreambleLength:
				preamble++
			}
			if !active && count > 0 && d.silenceCount == 0 && !d.active {
				resets++
			}
		}
		locks += d.lockCount
	}
	require.Greater(t, silent, 0, "no scenario had a silent window")
	require.Greater(t, preamble, 0, "no scenario had a preamble window")
	require.Greater(t, payload, 0, "no scenario decoded a payload symbol")
	require.Greater(t, locks, 0, "no scenario acquired a lock")
	require.Greater(t, resets, 0, "no scenario reset after a gap of silence")
	t.Logf("windows over all scenarios: idle %d, preamble %d, payload symbols %d; locks %d; resets after a gap %d", silent, preamble, payload, locks, resets)
}

// BenchmarkDemodulatorProcess runs a whole noisy 4-FSK transmission (default configuration, 8 data symbols, 35 dB) through Process: the cost of the
// per-symbol work, which is what decodeSymbol does.
func BenchmarkDemodulatorProcess(b *testing.B) {
	cfg, samples := goldenStream(b, findScenario(b, "default_4fsk_snr35"))
	d, err := NewDemodulator(cfg)
	if err != nil {
		b.Fatal(err)
	}
	out, err := buffer.NewBits(cfg.BitsPerSymbol)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.SetBytes(int64(len(samples)) * 4)
	for b.Loop() {
		d.Reset()
		out.Reset()
		d.Process(out, buffer.New(samples))
	}
}
