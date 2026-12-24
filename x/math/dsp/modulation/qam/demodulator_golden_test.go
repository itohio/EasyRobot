package qam

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/chewxy/math32"
	"github.com/stretchr/testify/require"

	"github.com/itohio/EasyRobot/x/buffer"
)

// The golden test of the demodulator: a set of fixed, seeded streams (clean, noisy, a phase slip, a frequency offset, gain changes, silences of every
// length around the transmission gap, weak signals around the energy threshold, noise only, and sweeps of seeds at the SNRs where the decision limits are
// crossed) is run through decodeSymbol one symbol window at a time, as Process does. After every window the symbol it returned, the whole state it
// touches and the debug log it wrote are recorded. The record is compared with testdata/, which was written by the code before decodeSymbol was split
// into steps: the split is a refactor, so the record must not change.
//
// Two goldens:
//   - golden_discrete.txt: for EVERY window, the returned symbol and a hash of every integer and boolean of the state and of the debug log text: exact,
//     and the same on every architecture.
//   - golden_float.txt: the floating-point state, every goldenFloatEvery-th window and the last, within a tolerance. Floating-point results are not
//     bit-for-bit the same across compilers' choices: a compiler may fuse a multiply and an add (arm64 does), and which operations it fuses depends on
//     what it inlines, so a refactor can move a result by one unit in the last place, which the loops amplify (a PLL phase near zero differs in the ninth
//     digit on one architecture; between arm64 and amd64 the worst of 8722 windows differs by 0.95% in one stream with a phase slip at the edge of the loop's
//     range, and the tolerance is about twice that). Recorded on darwin/arm64; also passes on amd64.
//
// QAM_GOLDEN_UPDATE=1 rewrites both files from the current code; QAM_GOLDEN_DUMP=dir writes the full per-window text of every scenario there, for
// diffing two versions of the code; QAM_GOLDEN_SEED_SHIFT=n adds n to every seed, so that two versions can be compared on streams the golden does not hold.

const (
	// goldenFloatEvery is the number of windows between the recorded rows of the floating-point state.
	goldenFloatEvery = 8
	// goldenFloatRelTol and goldenFloatAbsTol bound the difference allowed between a recorded floating-point value and the run's: |a-b| <= abs + rel*|b|.
	goldenFloatRelTol = 2e-2
	goldenFloatAbsTol = 5e-3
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
	// payload is the number of data symbols (after the preamble the modulator emits if PreambleLength is set); second > 0 adds a second transmission
	// of that many after gap silent symbols.
	payload, second, gap int
	// lead and tail are the silent symbols before and after.
	lead, tail int
	// snr is the signal-to-noise ratio in dB of the noise added over everything (0: none).
	snr float32
	// gain scales the whole signal before the noise (0: 1).
	gain float32
	// impair changes the samples (interleaved IQ) of the whole stream; sps is samples per symbol; lead is the first signal window.
	impair func(s []float32, sps, lead int)
	// noiseOnly sends noise and no signal.
	noiseOnly bool
	// debug turns the demodulator's debug logging on; its text is part of the record.
	debug bool
	// seed seeds the noise and the payload.
	seed uint32
	// prime, when set, is called before each window with the window's number (from 0, the first of the lead) and may set the demodulator's state: it
	// puts the decoder in states the stream cannot reach by itself.
	prime func(d *Demodulator, window int)
}

// rotateFrom turns every sample from window w (counted from the first signal window) on by phase radians.
func rotateFrom(w int, phase float32) func([]float32, int, int) {
	return func(s []float32, sps, lead int) {
		c, sn := math32.Cos(phase), math32.Sin(phase)
		for i := (lead + w) * sps * 2; i+1 < len(s); i += 2 {
			s[i], s[i+1] = s[i]*c-s[i+1]*sn, s[i]*sn+s[i+1]*c
		}
	}
}

// freqOffset turns the stream by cyclesPerSample cycles per sample from the first signal window on.
func freqOffset(cyclesPerSample float32) func([]float32, int, int) {
	return func(s []float32, sps, lead int) {
		start := lead * sps
		for k := start; 2*k+1 < len(s); k++ {
			ph := 2 * math32.Pi * cyclesPerSample * float32(k-start)
			c, sn := math32.Cos(ph), math32.Sin(ph)
			i, q := s[2*k], s[2*k+1]
			s[2*k], s[2*k+1] = i*c-q*sn, i*sn+q*c
		}
	}
}

// gainRamp scales the stream from the first signal window on by a gain that goes linearly from 1 to end over n windows and then stays.
func gainRamp(end float32, n int) func([]float32, int, int) {
	return func(s []float32, sps, lead int) {
		start := lead * sps
		total := n * sps
		for k := start; 2*k+1 < len(s); k++ {
			g := end
			if k-start < total {
				g = 1 + (end-1)*float32(k-start)/float32(total)
			}
			s[2*k] *= g
			s[2*k+1] *= g
		}
	}
}

func bitsAndSPS(bits, sps int) func(*Config) {
	return func(c *Config) { c.SamplesPerSymbol = sps; c.BitsPerSymbol = bits }
}

func goldenScenarios() []goldenScenario {
	small := func(bits int) func(*Config) { return bitsAndSPS(bits, 64) }
	with := func(bits int, f func(*Config)) func(*Config) {
		return func(c *Config) { small(bits)(c); f(c) }
	}
	var sc []goldenScenario
	add := func(s goldenScenario) { sc = append(sc, s) }

	// Clean, every constellation, and the default configuration.
	add(goldenScenario{name: "default_16qam_clean", cfg: func(c *Config) {}, payload: 16, lead: 5, tail: 5, seed: 1})
	for i, bits := range []int{2, 4, 6, 8} {
		add(goldenScenario{name: fmt.Sprintf("clean_%dqam", 1<<bits), cfg: small(bits), payload: 48, lead: 5, tail: 5, seed: uint32(2 + i)})
	}
	add(goldenScenario{name: "rect_envelope", cfg: with(4, func(c *Config) { c.Envelope = "rect" }), payload: 40, lead: 5, tail: 5, seed: 6})
	add(goldenScenario{name: "default_16qam_snr20", cfg: func(c *Config) {}, payload: 16, lead: 5, tail: 5, snr: 20, seed: 7})

	// Noise, from clean to hopeless, for each constellation.
	for i, snr := range []float32{30, 25, 20, 17, 14, 11, 8, 5} {
		add(goldenScenario{name: fmt.Sprintf("16qam_snr%d", int(snr)), cfg: small(4), payload: 60, lead: 5, tail: 5, snr: snr, seed: uint32(10 + i)})
	}
	for i, snr := range []float32{20, 12, 6} {
		add(goldenScenario{name: fmt.Sprintf("4qam_snr%d", int(snr)), cfg: small(2), payload: 60, lead: 5, tail: 5, snr: snr, seed: uint32(20 + i)})
	}
	for i, snr := range []float32{34, 28, 22} {
		add(goldenScenario{name: fmt.Sprintf("64qam_snr%d", int(snr)), cfg: small(6), payload: 60, lead: 5, tail: 5, snr: snr, seed: uint32(30 + i)})
	}
	add(goldenScenario{name: "256qam_snr38", cfg: small(8), payload: 60, lead: 5, tail: 5, snr: 38, seed: 40})

	// Phase slips and offsets.
	add(goldenScenario{name: "16qam_slip_90", cfg: small(4), payload: 60, lead: 5, tail: 5, snr: 25, impair: rotateFrom(30, math32.Pi/2), seed: 41})
	add(goldenScenario{name: "16qam_slip_45", cfg: small(4), payload: 60, lead: 5, tail: 5, snr: 25, impair: rotateFrom(30, math32.Pi/4), seed: 42})
	add(goldenScenario{name: "16qam_slip_20", cfg: small(4), payload: 60, lead: 5, tail: 5, snr: 25, impair: rotateFrom(30, 0.35), seed: 43})
	add(goldenScenario{name: "16qam_slip_8", cfg: small(4), payload: 60, lead: 5, tail: 5, snr: 25, impair: rotateFrom(30, 0.14), seed: 44})
	add(goldenScenario{name: "16qam_phase_offset_from_start", cfg: small(4), payload: 50, lead: 5, tail: 5, snr: 22, impair: rotateFrom(0, 1.0), seed: 45})
	add(goldenScenario{name: "16qam_freq_offset_small", cfg: small(4), payload: 60, lead: 5, tail: 5, snr: 25, impair: freqOffset(0.0004), seed: 46})
	add(goldenScenario{name: "16qam_freq_offset_large", cfg: small(4), payload: 60, lead: 5, tail: 5, snr: 25, impair: freqOffset(0.003), seed: 47})
	add(goldenScenario{name: "4qam_freq_offset_large", cfg: small(2), payload: 60, lead: 5, tail: 5, snr: 25, impair: freqOffset(0.006), seed: 48})

	// Gain: constant, and ramping while the AGC follows.
	for i, g := range []float32{2.0, 1.3, 0.7, 0.4, 0.2, 0.08} {
		add(goldenScenario{name: fmt.Sprintf("16qam_gain_%g", g), cfg: small(4), payload: 50, lead: 5, tail: 5, snr: 25, gain: g, seed: uint32(50 + i)})
	}
	add(goldenScenario{name: "16qam_gain_ramp_down", cfg: small(4), payload: 80, lead: 5, tail: 5, snr: 25, impair: gainRamp(0.3, 60), seed: 56})
	add(goldenScenario{name: "16qam_gain_ramp_up", cfg: small(4), payload: 80, lead: 5, tail: 5, snr: 25, impair: gainRamp(2.5, 60), seed: 57})
	add(goldenScenario{name: "64qam_gain_ramp_down", cfg: small(6), payload: 80, lead: 5, tail: 5, snr: 32, impair: gainRamp(0.5, 60), seed: 58})

	// Silences before the transmission, of every length around the gap (4 by default), unlocked and locked at the start.
	for lead := 0; lead <= 7; lead++ {
		add(goldenScenario{name: fmt.Sprintf("16qam_lead_%d", lead), cfg: small(4), payload: 30, lead: lead, tail: 3, snr: 22, seed: uint32(60 + lead)})
	}
	for lead := 0; lead <= 3; lead++ {
		add(goldenScenario{name: fmt.Sprintf("16qam_gap2_lead_%d", lead), cfg: with(4, func(c *Config) { c.TransmissionGap = 2 }), payload: 30, lead: lead, tail: 3, snr: 22, seed: uint32(70 + lead)})
	}
	for lead := 0; lead <= 8; lead += 4 {
		add(goldenScenario{name: fmt.Sprintf("16qam_gap7_lead_%d", lead), cfg: with(4, func(c *Config) { c.TransmissionGap = 7 }), payload: 30, lead: lead, tail: 3, snr: 22, seed: uint32(80 + lead)})
	}
	for lead := 0; lead <= 6; lead += 2 {
		add(goldenScenario{name: fmt.Sprintf("16qam_preamble6_lead_%d", lead), cfg: with(4, func(c *Config) { c.PreambleLength = 6 }), payload: 30, lead: lead, tail: 3, snr: 22, seed: uint32(90 + lead)})
	}
	add(goldenScenario{name: "16qam_preamble6_noisy", cfg: with(4, func(c *Config) { c.PreambleLength = 6 }), payload: 40, lead: 5, tail: 5, snr: 12, seed: 98})
	add(goldenScenario{name: "4qam_preamble12", cfg: with(2, func(c *Config) { c.PreambleLength = 12 }), payload: 40, lead: 5, tail: 5, snr: 15, seed: 99})

	// Two transmissions with silence between, and a truncated one.
	for i, gap := range []int{2, 4, 6, 12} {
		add(goldenScenario{name: fmt.Sprintf("16qam_two_transmissions_gap%d", gap), cfg: small(4), payload: 20, second: 20, gap: gap, lead: 5, tail: 5, snr: 25, seed: uint32(100 + i)})
	}
	add(goldenScenario{name: "16qam_truncated", cfg: small(4), payload: 25, lead: 5, tail: 25, snr: 25, seed: 105})

	// Weak signals around the energy threshold (the first window of the signal decides whether the transmission starts and whether the PLL locks), in
	// steps fine enough to put one window on each side of every limit; and noise only.
	for i := 0; i < 31; i++ {
		g := 0.10 + 0.01*float32(i)
		add(goldenScenario{name: fmt.Sprintf("16qam_threshold_sweep_gain_%02d", i), cfg: small(4), payload: 10, lead: 6, tail: 2, gain: g, seed: uint32(110 + i)})
	}
	add(goldenScenario{name: "16qam_weak_noisy_0.2", cfg: small(4), payload: 40, lead: 8, tail: 8, snr: 14, gain: 0.2, seed: 150})
	add(goldenScenario{name: "16qam_very_weak", cfg: small(4), payload: 20, lead: 8, tail: 8, gain: 0.002, seed: 151})
	for i := 0; i < 24; i++ { // noise energy per window around the coarse threshold (0.1 of the energy threshold, about 1e-3), unlocked
		amp := 0.028 + 0.0005*float32(i)
		add(goldenScenario{name: fmt.Sprintf("noise_only_coarse_sweep_%02d", i), cfg: with(4, func(c *Config) { c.PreambleLength = 4 }), noiseOnly: true, payload: 24, gain: amp, seed: uint32(160 + i)})
	}
	add(goldenScenario{name: "noise_only_weak", cfg: small(4), noiseOnly: true, payload: 60, snr: 6, seed: 130})
	add(goldenScenario{name: "noise_only_strong", cfg: small(4), noiseOnly: true, payload: 60, snr: 1, gain: 1, seed: 131})

	// The first window of a transmission that starts unlocked is locked only if its phase error is under half the separation of the constellation
	// (0.316 rad for 16-QAM): sweep the phase of the whole stream across it.
	for i := 0; i < 26; i++ {
		phase := 0.20 + 0.01*float32(i)
		add(goldenScenario{name: fmt.Sprintf("16qam_lock_phase_sweep_%02d", i), cfg: small(4), payload: 12, lead: 6, tail: 2, impair: rotateFrom(0, phase), seed: uint32(190 + i)})
	}

	// Sweeps of seeds at the SNRs where the decisions near their limits are taken: the phase error near its limit for the PLL update, the energy near
	// the lock limit, the magnitude near the expected constellation magnitudes.
	for i := 0; i < 24; i++ {
		add(goldenScenario{name: fmt.Sprintf("16qam_sweep_snr13_%02d", i), cfg: small(4), payload: 36, lead: 5, tail: 3, snr: 13, seed: uint32(200 + i)})
	}
	for i := 0; i < 12; i++ {
		add(goldenScenario{name: fmt.Sprintf("16qam_sweep_snr18_%02d", i), cfg: small(4), payload: 36, lead: 5, tail: 3, snr: 18, seed: uint32(300 + i)})
	}
	for i := 0; i < 12; i++ {
		add(goldenScenario{name: fmt.Sprintf("4qam_sweep_snr7_%02d", i), cfg: small(2), payload: 36, lead: 5, tail: 3, snr: 7, seed: uint32(400 + i)})
	}
	for i := 0; i < 12; i++ {
		add(goldenScenario{name: fmt.Sprintf("64qam_sweep_snr25_%02d", i), cfg: small(6), payload: 36, lead: 5, tail: 3, snr: 25, seed: uint32(500 + i)})
	}
	for i := 0; i < 12; i++ {
		add(goldenScenario{name: fmt.Sprintf("16qam_sweep_slip_noise_%02d", i), cfg: small(4), payload: 40, lead: 5, tail: 3, snr: 16, impair: rotateFrom(12+i, 0.5), seed: uint32(600 + i)})
	}
	for i := 0; i < 12; i++ {
		add(goldenScenario{name: fmt.Sprintf("16qam_sweep_gain_%02d", i), cfg: small(4), payload: 36, lead: 5, tail: 3, snr: 22, gain: 0.25 + 0.15*float32(i), seed: uint32(700 + i)})
	}

	// Debug logging on: its text is part of the record, and it changes what the AGC does.
	add(goldenScenario{name: "debug_16qam_snr20", cfg: small(4), payload: 60, lead: 5, tail: 3, snr: 20, debug: true, seed: 800})
	add(goldenScenario{name: "debug_16qam_slip", cfg: small(4), payload: 60, lead: 5, tail: 3, snr: 20, impair: rotateFrom(25, math32.Pi/2), debug: true, seed: 801})
	add(goldenScenario{name: "debug_16qam_unlocked_start", cfg: with(4, func(c *Config) { c.PreambleLength = 4 }), payload: 60, lead: 5, tail: 3, snr: 14, debug: true, seed: 802})
	add(goldenScenario{name: "debug_16qam_noise_only", cfg: small(4), noiseOnly: true, payload: 20, snr: 6, debug: true, seed: 803})

	// States the stream cannot reach by itself.
	add(goldenScenario{name: "primed_unlocked_while_active", cfg: small(4), payload: 40, lead: 5, tail: 3, snr: 22, seed: 810,
		prime: func(d *Demodulator, w int) {
			if w == 20 {
				d.unlockPLL()
			}
		}})
	add(goldenScenario{name: "primed_unlocked_while_active_noisy", cfg: small(4), payload: 40, lead: 5, tail: 3, snr: 12, seed: 811,
		prime: func(d *Demodulator, w int) {
			if w == 15 || w == 25 {
				d.unlockPLL()
			}
		}})
	add(goldenScenario{name: "debug_16qam_phase_offset_from_start", cfg: small(4), payload: 40, lead: 5, tail: 3, snr: 22, impair: rotateFrom(0, 1.0), debug: true, seed: 815})
	add(goldenScenario{name: "primed_unlocked_while_active_debug", cfg: small(4), payload: 40, lead: 5, tail: 3, snr: 22, debug: true, seed: 812,
		prime: func(d *Demodulator, w int) {
			if w == 20 {
				d.unlockPLL()
			}
		}})
	add(goldenScenario{name: "primed_unlocked_while_active_noisy_debug", cfg: small(4), payload: 40, lead: 5, tail: 3, snr: 5, debug: true, seed: 814,
		prime: func(d *Demodulator, w int) {
			if w >= 15 && w < 35 {
				d.unlockPLL()
			}
		}})
	add(goldenScenario{name: "primed_lock_flag_cleared_only", cfg: small(4), payload: 40, lead: 5, tail: 3, snr: 22, seed: 816,
		prime: func(d *Demodulator, w int) {
			if w == 20 || w == 30 {
				d.pllLocked = false
			}
		}})
	add(goldenScenario{name: "primed_packet_start_unset_at_lock", cfg: small(4), payload: 40, lead: 5, tail: 3, snr: 22, seed: 813,
		prime: func(d *Demodulator, w int) {
			if w == 20 {
				d.unlockPLL()
				d.packetStartIdx = 0
			}
		}})
	return sc
}

// goldenSeedShift is added to every seed (QAM_GOLDEN_SEED_SHIFT).
func goldenSeedShift() uint32 {
	n, _ := strconv.Atoi(os.Getenv("QAM_GOLDEN_SEED_SHIFT"))
	return uint32(n)
}

// goldenStream builds the scenario's interleaved IQ samples.
func goldenStream(t testing.TB, sc goldenScenario) (cfg Config, samples []float32) {
	t.Helper()
	cfg = DefaultConfig()
	sc.cfg(&cfg)
	require.NoError(t, cfg.Validate())
	sps := cfg.SamplesPerSymbol
	r := rng((sc.seed+goldenSeedShift())*2654435761 + 1)
	if sc.noiseOnly {
		samples = make([]float32, sc.payload*sps*2)
	} else {
		packet := func(n int) []float32 {
			symbols := make([]byte, n)
			for i := range symbols {
				symbols[i] = byte(r.next()) & byte(cfg.constellationSize()-1)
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
			return append([]float32(nil), buf.Items()...)
		}
		first := packet(sc.payload)
		stream := make([]float32, 0, len(first)*2)
		stream = append(stream, make([]float32, sc.lead*sps*2)...)
		stream = append(stream, first...)
		if sc.second > 0 {
			stream = append(stream, make([]float32, sc.gap*sps*2)...)
			stream = append(stream, packet(sc.second)...)
		}
		stream = append(stream, make([]float32, sc.tail*sps*2)...)
		samples = stream
		if sc.gain != 0 {
			for i := range samples {
				samples[i] *= sc.gain
			}
		}
		if sc.impair != nil {
			sc.impair(samples, sps, sc.lead)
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
			g := sc.gain
			if g == 0 {
				g = 0.01
			}
			amp = g * math32.Pow(10, -sc.snr/20)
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
	"signalPowerSum", "noisePowerSum", "rawSignalSum",
	"phaseErrorSum", "phaseErrorSumSq", "phaseErrorMin", "phaseErrorMax",
	"constellationErrorSum", "constellationErrorMin", "constellationErrorMax", "constellationErrorSumSq",
	"pllPhase", "pllFrequencyOffset", "pllCos", "pllMinusSin", "agcGain", "snr",
}

// snapshot records everything decodeSymbol can change, plus what the PLL and the AGC hold (read through their methods and, for the AGC, through a copy
// that processes one sample, which shows the gain it holds).
func snapshot(d *Demodulator, symbol int) goldenState {
	var g goldenState
	g.i(symbol)
	g.b(d.active)
	g.i(d.silenceCount)
	g.b(d.pllLocked)
	g.b(d.usingTrackingBandwidth)
	g.b(d.lastLockState)
	g.i(d.symbolIndex)
	g.i(d.snrSampleCount)
	g.i(d.rawSignalCount)
	g.i(d.phaseErrorCount)
	g.i(d.constellationErrorCount)
	g.i(d.totalSamplesProcessed)
	g.i(d.transmissionStartIdx)
	g.i(d.transmissionEndIdx)
	g.i(d.preambleStartIdx)
	g.i(d.packetStartIdx)
	g.i(d.lockAcquiredIdx)
	g.i(d.lockLostIdx)
	g.i(d.lockCount)
	g.i(d.unlockCount)
	g.f(d.signalPowerSum)
	g.f(d.noisePowerSum)
	g.f(d.rawSignalSum)
	g.f(d.phaseErrorSum)
	g.f(d.phaseErrorSumSq)
	g.f(d.phaseErrorMin)
	g.f(d.phaseErrorMax)
	g.f(d.constellationErrorSum)
	g.f(d.constellationErrorMin)
	g.f(d.constellationErrorMax)
	g.f(d.constellationErrorSumSq)
	g.f(d.pllLoop.Phase())
	g.f(d.pllLoop.FrequencyOffset())
	c, s := d.pllLoop.Rotate(1, 0)
	g.f(c)
	g.f(s)
	agc := *d.agc
	g.f(agc.Process(1))
	g.f(d.SNR())
	return g
}

// logFloats matches the floating-point numbers of a debug log line (all printed with six decimals). They are masked before the log is hashed: the
// log's lines, its integers and its booleans are exact, its floats are the state's floats, which the float golden holds within a tolerance.
var logFloats = regexp.MustCompile(`-?[0-9]+\.[0-9]{6}`)

type goldenTrace struct {
	windows  int
	discrete []string    // for every window: the symbol and a hash of the integer state and the debug log
	floating [][]float32 // each row: the window number, then the floating-point state, for every goldenFloatEvery-th window and the last
	text     *strings.Builder
}

// runGolden feeds the scenario to decodeSymbol window by window, as Process does, and returns the traces.
func runGolden(t testing.TB, sc goldenScenario, dump bool) goldenTrace {
	cfg, samples := goldenStream(t, sc)
	d, err := NewDemodulator(cfg)
	require.NoError(t, err)
	var logText bytes.Buffer
	if sc.debug {
		d.EnableDebugLogging(true)
		oldOut, oldFlags := log.Writer(), log.Flags()
		log.SetOutput(&logText)
		log.SetFlags(0)
		defer func() { log.SetOutput(oldOut); log.SetFlags(oldFlags) }()
	}
	win := cfg.SamplesPerSymbol * 2
	tr := goldenTrace{}
	if dump {
		tr.text = &strings.Builder{}
	}
	for off := 0; off+win <= len(samples); off += win {
		d.totalSamplesProcessed += win
		if sc.prime != nil {
			sc.prime(d, off/win)
		}
		logText.Reset()
		sym := d.decodeSymbol(samples[off : off+win])
		st := snapshot(d, sym)
		h := sha256.New()
		h.Write(st.ints)
		h.Write(logFloats.ReplaceAll(logText.Bytes(), []byte("#")))
		tr.windows++
		tr.discrete = append(tr.discrete, fmt.Sprintf("%d:%s", sym, hex.EncodeToString(h.Sum(nil))[:6]))
		if tr.windows%goldenFloatEvery == 0 || off+2*win > len(samples) {
			tr.floating = append(tr.floating, append([]float32{float32(tr.windows)}, st.floats...))
		}
		if dump {
			fmt.Fprintf(tr.text, "%d sym=%d ints=%x floats=%v log=%q\n", tr.windows, sym, st.ints, st.floats, logText.String())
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
			t.Errorf("%s: window %d: symbol and state %s, golden %s (symbol:hash of the integer state and the debug log)", name, i+1, got[i], w[i])
			return
		}
	}
}

// compareFloatGolden checks a scenario's recorded floating-point rows against the run's.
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
			if !(diff <= goldenFloatAbsTol+goldenFloatRelTol*math.Abs(g)) {
				t.Errorf("%s: window %v: %s = %v, golden %v", name, r[0], goldenFloatFieldNames[j-1], r[j], g)
				return
			}
		}
	}
}

func TestDemodulatorGolden(t *testing.T) {
	update := os.Getenv("QAM_GOLDEN_UPDATE") != ""
	dumpDir := os.Getenv("QAM_GOLDEN_DUMP")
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
		if update || dumpDir != "" && os.Getenv("QAM_GOLDEN_SEED_SHIFT") != "" {
			continue
		}
		compareDiscreteGolden(t, wantDiscrete, sc.name, tr.discrete)
		compareFloatGolden(t, wantFloat, sc.name, tr.floating)
	}
	if update {
		require.NoError(t, os.MkdirAll("testdata", 0o755))
		hdr := "# written by QAM_GOLDEN_UPDATE=1 go test -run TestDemodulatorGolden (see demodulator_golden_test.go)\n"
		require.NoError(t, os.WriteFile(discretePath, []byte(hdr+"# one line per scenario: windows, then for every window the symbol and a hash of the integer state and the debug log\n"+strings.Join(discreteLines, "\n")+"\n"), 0o644))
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

// An empty window decodes to nothing and changes nothing.
func TestDecodeSymbolEmptyWindow(t *testing.T) {
	d, err := NewDemodulator(DefaultConfig())
	require.NoError(t, err)
	before := snapshot(d, -1)
	require.Equal(t, -1, d.decodeSymbol(nil))
	require.Equal(t, before, snapshot(d, -1))
}

// decodeSymbol allocates nothing per symbol: the split into steps must keep it so.
func TestDecodeSymbolAllocatesNothing(t *testing.T) {
	cfg, samples := goldenStream(t, findScenario(t, "16qam_snr20"))
	d, err := NewDemodulator(cfg)
	require.NoError(t, err)
	win := cfg.SamplesPerSymbol * 2
	n := len(samples) / win
	i := 0
	allocs := testing.AllocsPerRun(n, func() {
		d.totalSamplesProcessed += win
		d.decodeSymbol(samples[(i%n)*win : (i%n+1)*win])
		i++
	})
	require.Zero(t, allocs, "allocations per decodeSymbol")
}

// TestDemodulatorGoldenScenariosReachTheBranches is the other half of the golden: a golden that never enters a branch proves nothing about it. It runs
// every scenario and counts what the state shows.
func TestDemodulatorGoldenScenariosReachTheBranches(t *testing.T) {
	var locked, unlocked, decoded, silent, unlockEvents, reducedTracking int
	for _, sc := range goldenScenarios() {
		cfg, samples := goldenStream(t, sc)
		d, err := NewDemodulator(cfg)
		require.NoError(t, err)
		win := cfg.SamplesPerSymbol * 2
		for off := 0; off+win <= len(samples); off += win {
			d.totalSamplesProcessed += win
			if sc.prime != nil {
				sc.prime(d, off/win)
			}
			sym := d.decodeSymbol(samples[off : off+win])
			switch {
			case sym < 0:
				silent++
			case d.pllLocked:
				decoded++
			default:
				unlocked++
			}
			if d.pllLocked {
				locked++
			}
			if d.usingTrackingBandwidth {
				reducedTracking++
			}
		}
		unlockEvents += d.unlockCount
	}
	require.Greater(t, locked, 0, "no scenario locked the PLL")
	require.Greater(t, unlocked, 0, "no scenario decoded a symbol before the lock")
	require.Greater(t, decoded, 0, "no scenario decoded a symbol after the lock")
	require.Greater(t, silent, 0, "no scenario had a silent window")
	require.Greater(t, unlockEvents, 0, "no scenario lost a lock")
	t.Logf("windows over all scenarios: silent %d, symbols before the lock %d, after %d; locked %d, tracking bandwidth %d; locks lost %d", silent, unlocked, decoded, locked, reducedTracking, unlockEvents)
}

// BenchmarkDemodulatorProcess runs a whole noisy 16-QAM transmission (default configuration, 16 data symbols, 20 dB) through Process: the cost of the
// per-symbol work, which is what decodeSymbol does.
func BenchmarkDemodulatorProcess(b *testing.B) {
	cfg, samples := goldenStream(b, findScenario(b, "default_16qam_snr20"))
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
