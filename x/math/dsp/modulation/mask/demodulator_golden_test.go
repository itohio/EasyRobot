package mask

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

// The golden test of the demodulator: a set of fixed, seeded streams (clean, noisy, gain, a droop and a delay of the carrier, silences of every length
// around the transmission gap, tails of every length around the lock-loss threshold, runs of zero symbols, damaged preambles, signals around the energy
// threshold in fine gain steps, noise only, and sweeps of seeds at the SNRs where the quantizer decides near its limits) is run through decodeSymbol one
// symbol window at a time, as Process does. After every window the symbol it returned, the whole state it touches and the debug log it wrote are
// recorded. The record is compared with testdata/, which was written by the code before decodeSymbol was split into steps: the split is a refactor, so
// the record must not change.
//
// Two goldens:
//   - golden_discrete.txt: for EVERY window, the returned symbol and a hash of every integer and boolean of the state and of the debug log text: exact,
//     and the same on every architecture.
//   - golden_float.txt: the floating-point state, every goldenFloatEvery-th window and the last, within a tolerance. Floating-point results are not
//     bit-for-bit the same across compilers' choices: a compiler may fuse a multiply and an add (arm64 does), and which operations it fuses depends on
//     what it inlines, so a refactor can move a result by one unit in the last place. The tolerance is ten times the worst relative difference between
//     arm64 and amd64 over all 17094 windows (8.6e-5, on a sum of 101; the values below 0.01 differ by less than 4e-7). Recorded on darwin/arm64; also passes on amd64.
//
// MASK_GOLDEN_UPDATE=1 rewrites both files from the current code; MASK_GOLDEN_DUMP=dir writes the full per-window text of every scenario there, for
// diffing two versions of the code; MASK_GOLDEN_SEED_SHIFT=n adds n to every seed, so that two versions can be compared on streams the golden does not hold.

const (
	// goldenFloatEvery is the number of windows between the recorded rows of the floating-point state.
	goldenFloatEvery = 16
	// goldenFloatRelTol and goldenFloatAbsTol bound the difference allowed between a recorded floating-point value and the run's: |a-b| <= abs + rel*|b|.
	goldenFloatRelTol = 1e-3
	goldenFloatAbsTol = 1e-4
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
	// payload is the number of random data symbols after the preamble; zerosFirst zero symbols come before them and zerosAfter after them. second > 0 adds
	// a second transmission of that many random symbols after gap silent windows.
	payload, zerosFirst, zerosAfter, second, gap int
	// lead and tail are the silent windows before and after.
	lead, tail int
	// snr is the signal-to-noise ratio in dB of the noise added over everything (0: none).
	snr float32
	// gain scales the whole signal before the noise (0: 1).
	gain float32
	// impair changes the samples of the whole stream; sps is samples per symbol; lead is the first signal window.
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

func small(bits int) func(*Config) {
	return func(c *Config) { c.SamplesPerSymbol = 44; c.BitsPerSymbol = bits }
}

func with(bits int, f func(*Config)) func(*Config) {
	return func(c *Config) { small(bits)(c); f(c) }
}

// zeroWindows silences the windows from..to-1 of the signal (counted from the first signal window).
func zeroWindows(from, to int) func([]float32, int, int) {
	return func(s []float32, sps, lead int) {
		for i := (lead + from) * sps; i < (lead+to)*sps && i < len(s); i++ {
			s[i] = 0
		}
	}
}

// scaleWindows scales the windows from..to-1 of the signal by g.
func scaleWindows(from, to int, g float32) func([]float32, int, int) {
	return func(s []float32, sps, lead int) {
		for i := (lead + from) * sps; i < (lead+to)*sps && i < len(s); i++ {
			s[i] *= g
		}
	}
}

// delay moves the signal k samples later, which turns the carrier by k sample steps against the demodulator's.
func delay(k int) func([]float32, int, int) {
	return func(s []float32, sps, lead int) {
		for i := len(s) - 1; i >= lead*sps+k; i-- {
			s[i] = s[i-k]
		}
		for i := lead * sps; i < lead*sps+k && i < len(s); i++ {
			s[i] = 0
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

	// Clean, every order, the default configuration, the level spacings and depths, the envelopes.
	add(goldenScenario{name: "default_4ask_clean", cfg: func(c *Config) {}, payload: 12, lead: 5, tail: 6, seed: 1})
	for i, bits := range []int{1, 2, 3, 4, 6} {
		add(goldenScenario{name: fmt.Sprintf("clean_%dask", 1<<bits), cfg: small(bits), payload: 48, lead: 5, tail: 6, seed: uint32(2 + i)})
	}
	add(goldenScenario{name: "power_efficient_levels", cfg: with(2, func(c *Config) { c.LevelSpacing = "power_efficient" }), payload: 40, lead: 5, tail: 6, seed: 10})
	add(goldenScenario{name: "power_efficient_min_amplitude", cfg: with(3, func(c *Config) { c.LevelSpacing = "power_efficient"; c.MinAmplitude = 0.25 }), payload: 40, lead: 5, tail: 6, seed: 11})
	add(goldenScenario{name: "depth_50", cfg: with(2, func(c *Config) { c.Depth = 50 }), payload: 40, lead: 5, tail: 6, seed: 12})
	add(goldenScenario{name: "depth_20_8ask", cfg: with(3, func(c *Config) { c.Depth = 20 }), payload: 40, lead: 5, tail: 6, seed: 13})
	add(goldenScenario{name: "rect_envelope", cfg: with(2, func(c *Config) { c.Envelope = "rect" }), payload: 40, lead: 5, tail: 6, seed: 14})
	for i, pl := range []int{2, 4, 8, 12, 40} {
		add(goldenScenario{name: fmt.Sprintf("preamble_%d", pl), cfg: with(2, func(c *Config) { c.PreambleLength = pl }), payload: 30, lead: 5, tail: 6, snr: 30, seed: uint32(15 + i)})
	}
	add(goldenScenario{name: "preamble_pattern_custom", cfg: with(2, func(c *Config) { c.PreambleLength = 10; c.PreamblePattern = []int{3, 0, 3, 3, 0} }), payload: 30, lead: 5, tail: 6, seed: 20})
	add(goldenScenario{name: "default_4ask_snr35", cfg: func(c *Config) {}, payload: 12, lead: 5, tail: 6, snr: 35, seed: 22})

	// Noise, from clean to hopeless.
	for i, snr := range []float32{45, 40, 35, 30, 26, 22, 18, 14, 10, 6} {
		add(goldenScenario{name: fmt.Sprintf("4ask_snr%d", int(snr)), cfg: small(2), payload: 60, lead: 5, tail: 6, snr: snr, seed: uint32(30 + i)})
	}
	for i, snr := range []float32{50, 40, 34, 28} {
		add(goldenScenario{name: fmt.Sprintf("16ask_snr%d", int(snr)), cfg: small(4), payload: 60, lead: 5, tail: 6, snr: snr, seed: uint32(40 + i)})
	}
	for i, snr := range []float32{36, 28, 20} {
		add(goldenScenario{name: fmt.Sprintf("2ask_snr%d", int(snr)), cfg: small(1), payload: 60, lead: 5, tail: 6, snr: snr, seed: uint32(50 + i)})
	}

	// Gain, droop, fades, damage, and the carrier's phase against the demodulator's.
	for i, g := range []float32{3.0, 1.6, 0.7, 0.4, 0.2, 0.1} {
		add(goldenScenario{name: fmt.Sprintf("4ask_gain_%g", g), cfg: small(2), payload: 50, lead: 5, tail: 6, snr: 30, gain: g, seed: uint32(60 + i)})
	}
	add(goldenScenario{name: "4ask_droop_to_half", cfg: small(2), payload: 80, lead: 5, tail: 6, snr: 30, impair: droop(0.5, 60), seed: 66})
	add(goldenScenario{name: "4ask_droop_to_third", cfg: small(2), payload: 80, lead: 5, tail: 6, snr: 30, impair: droop(0.33, 60), seed: 67})
	add(goldenScenario{name: "4ask_rise_to_double", cfg: small(2), payload: 80, lead: 5, tail: 6, snr: 30, impair: droop(2.0, 60), seed: 68})
	for k := 0; k <= 7; k++ {
		add(goldenScenario{name: fmt.Sprintf("4ask_delay_%d", k), cfg: small(2), payload: 40, lead: 5, tail: 6, snr: 35, impair: delay(k), seed: uint32(70 + k)})
	}
	for j := 0; j <= 9; j++ { // a silent window inside the preamble
		add(goldenScenario{name: fmt.Sprintf("4ask_silent_preamble_window_%d", j), cfg: with(2, func(c *Config) { c.PreambleLength = 8 }), payload: 30, lead: 5, tail: 6, snr: 35, impair: zeroWindows(j, j+1), seed: uint32(80 + j)})
	}
	for j := 0; j <= 7; j++ { // a weak window inside the preamble
		add(goldenScenario{name: fmt.Sprintf("4ask_weak_preamble_window_%d", j), cfg: with(2, func(c *Config) { c.PreambleLength = 8 }), payload: 30, lead: 5, tail: 6, snr: 35, impair: scaleWindows(j, j+1, 0.3), seed: uint32(90 + j)})
	}
	add(goldenScenario{name: "4ask_payload_dropout", cfg: small(2), payload: 60, lead: 5, tail: 6, snr: 35, impair: zeroWindows(30, 34), seed: 100})
	add(goldenScenario{name: "4ask_payload_spike", cfg: small(2), payload: 60, lead: 5, tail: 6, snr: 35, impair: scaleWindows(35, 37, 3.0), seed: 101})

	// Silences before the transmission of every length around the gap (4, the minimum), and gaps of 7.
	for lead := 0; lead <= 8; lead++ {
		add(goldenScenario{name: fmt.Sprintf("4ask_lead_%d", lead), cfg: small(2), payload: 24, lead: lead, tail: 6, snr: 32, seed: uint32(110 + lead)})
	}
	for lead := 0; lead <= 9; lead += 3 {
		add(goldenScenario{name: fmt.Sprintf("4ask_gap7_lead_%d", lead), cfg: with(2, func(c *Config) { c.TransmissionGap = 7 }), payload: 24, lead: lead, tail: 6, snr: 32, seed: uint32(120 + lead)})
	}

	// Tails and zero runs of every length around the lock-loss threshold (4 here, 20 by default): the lock is lost when that many zero symbols follow
	// one another, and the transmission after it is acquired anew.
	for tail := 0; tail <= 9; tail++ {
		add(goldenScenario{name: fmt.Sprintf("4ask_locklimit4_tail_%d", tail), cfg: with(2, func(c *Config) { c.LockLossThreshold = 4 }), payload: 24, lead: 5, tail: tail, snr: 32, seed: uint32(130 + tail)})
	}
	for z := 1; z <= 8; z++ {
		add(goldenScenario{name: fmt.Sprintf("4ask_locklimit4_zero_run_%d", z), cfg: with(2, func(c *Config) { c.LockLossThreshold = 4 }), payload: 20, zerosAfter: z, lead: 5, tail: 8, snr: 32, seed: uint32(140 + z)})
	}
	for z := 1; z <= 8; z++ {
		add(goldenScenario{name: fmt.Sprintf("4ask_locklimit4_zero_run_first_%d", z), cfg: with(2, func(c *Config) { c.LockLossThreshold = 4 }), payload: 20, zerosFirst: z, lead: 5, tail: 4, snr: 32, seed: uint32(150 + z)})
	}
	for z := 1; z <= 6; z++ {
		add(goldenScenario{name: fmt.Sprintf("4ask_locklimit1_two_transmissions_%d", z), cfg: with(2, func(c *Config) { c.LockLossThreshold = 1 }), payload: 12, second: 12, gap: z, lead: 5, tail: 6, snr: 32, seed: uint32(160 + z)})
	}
	for i, gap := range []int{1, 3, 5, 9, 25} {
		add(goldenScenario{name: fmt.Sprintf("4ask_two_transmissions_gap%d", gap), cfg: small(2), payload: 16, second: 16, gap: gap, lead: 5, tail: 6, snr: 32, seed: uint32(170 + i)})
	}
	add(goldenScenario{name: "4ask_default_locklimit_long_tail", cfg: small(2), payload: 16, lead: 5, tail: 30, snr: 32, seed: 180})
	add(goldenScenario{name: "4ask_truncated", cfg: small(2), payload: 25, lead: 5, tail: 0, snr: 32, impair: zeroWindows(40, 60), seed: 181})

	// Signals around the energy threshold: the first window of the signal decides whether the transmission starts; fine gain steps put a window on each side
	// of the limits (the threshold, half of it once a preamble is under way, a tenth of it for the coarse check).
	for i := 0; i < 36; i++ {
		g := 0.03 + 0.0025*float32(i)
		add(goldenScenario{name: fmt.Sprintf("4ask_threshold_sweep_gain_%02d", i), cfg: small(2), payload: 10, lead: 6, tail: 3, gain: g, seed: uint32(190 + i)})
	}
	for i := 0; i < 24; i++ { // noise energy per window around the coarse threshold
		amp := 0.0085 + 0.0004*float32(i)
		add(goldenScenario{name: fmt.Sprintf("noise_only_coarse_sweep_%02d", i), cfg: small(2), noiseOnly: true, payload: 24, gain: amp, seed: uint32(230 + i)})
	}
	add(goldenScenario{name: "noise_only_weak", cfg: small(2), noiseOnly: true, payload: 60, gain: 0.003, seed: 260})
	add(goldenScenario{name: "noise_only_strong", cfg: small(2), noiseOnly: true, payload: 60, gain: 0.2, seed: 261})
	add(goldenScenario{name: "noise_only_strong_8ask", cfg: small(3), noiseOnly: true, payload: 60, gain: 0.5, seed: 262})

	// Sweeps of seeds at the SNRs where the quantizer decides near the boundaries between levels.
	for i := 0; i < 24; i++ {
		add(goldenScenario{name: fmt.Sprintf("4ask_sweep_snr20_%02d", i), cfg: small(2), payload: 36, lead: 5, tail: 6, snr: 20, seed: uint32(300 + i)})
	}
	for i := 0; i < 12; i++ {
		add(goldenScenario{name: fmt.Sprintf("8ask_sweep_snr26_%02d", i), cfg: small(3), payload: 36, lead: 5, tail: 6, snr: 26, seed: uint32(400 + i)})
	}
	for i := 0; i < 12; i++ {
		add(goldenScenario{name: fmt.Sprintf("16ask_sweep_snr32_%02d", i), cfg: small(4), payload: 36, lead: 5, tail: 6, snr: 32, seed: uint32(500 + i)})
	}
	for i := 0; i < 12; i++ {
		add(goldenScenario{name: fmt.Sprintf("2ask_sweep_snr12_%02d", i), cfg: small(1), payload: 36, lead: 5, tail: 6, snr: 12, seed: uint32(600 + i)})
	}
	for i := 0; i < 12; i++ {
		add(goldenScenario{name: fmt.Sprintf("4ask_sweep_noisy_preamble_%02d", i), cfg: with(2, func(c *Config) { c.PreambleLength = 6 }), payload: 30, lead: 5, tail: 6, snr: 14, seed: uint32(700 + i)})
	}

	// Debug logging on: its text is part of the record.
	add(goldenScenario{name: "debug_4ask_snr30", cfg: small(2), payload: 60, lead: 5, tail: 6, snr: 30, debug: true, seed: 800})
	add(goldenScenario{name: "debug_16ask_snr30_warnings", cfg: small(4), payload: 60, lead: 5, tail: 6, snr: 30, debug: true, seed: 801})
	add(goldenScenario{name: "debug_default_4ask", cfg: func(c *Config) {}, payload: 12, lead: 5, tail: 6, snr: 35, debug: true, seed: 802})
	add(goldenScenario{name: "debug_8ask_gain_low", cfg: small(3), payload: 60, lead: 5, tail: 6, snr: 28, gain: 0.3, debug: true, seed: 804})

	// States the stream cannot reach by itself.
	add(goldenScenario{name: "primed_baseband_detection", cfg: small(2), payload: 40, lead: 5, tail: 6, snr: 35, seed: 810,
		prime: func(d *Demodulator, w int) {
			if w == 0 {
				d.cfg.CarrierHz = 0
			}
		}})
	add(goldenScenario{name: "primed_fixed_threshold", cfg: small(2), payload: 40, lead: 5, tail: 6, snr: 35, seed: 811,
		prime: func(d *Demodulator, w int) {
			if w == 0 {
				d.targetSNR = 0
			}
		}})
	add(goldenScenario{name: "primed_fixed_threshold_weak", cfg: small(2), payload: 40, lead: 5, tail: 6, gain: 0.05, seed: 812,
		prime: func(d *Demodulator, w int) {
			if w == 0 {
				d.targetSNR = 0
			}
		}})
	add(goldenScenario{name: "primed_threshold_equals_base", cfg: small(2), payload: 30, lead: 5, tail: 6, snr: 35, seed: 813,
		prime: func(d *Demodulator, w int) {
			if w == 0 {
				d.cfg.EnergyThreshold = d.cfg.EnergyThresholdForSNR(d.targetSNR)
			}
		}})
	add(goldenScenario{name: "primed_preamble_under_way_while_idle", cfg: small(2), payload: 30, lead: 6, tail: 6, snr: 35, seed: 819,
		prime: func(d *Demodulator, w int) {
			if w == 0 || w == 1 {
				d.preambleProgress = 1
			}
		}})
	add(goldenScenario{name: "primed_preamble_under_way_while_idle_weak", cfg: small(2), payload: 30, lead: 6, tail: 6, gain: 0.06, seed: 820,
		prime: func(d *Demodulator, w int) {
			if w >= 0 && w < 6 {
				d.preambleProgress = 1
			}
		}})
	add(goldenScenario{name: "primed_preamble_under_way_while_idle_fixed_threshold", cfg: small(2), payload: 30, lead: 6, tail: 6, snr: 35, seed: 821,
		prime: func(d *Demodulator, w int) {
			if w == 0 {
				d.targetSNR = 0
			}
			if w >= 0 && w < 6 {
				d.preambleProgress = 1
			}
		}})
	for i := 0; i < 14; i++ { // idle, with a preamble under way: the threshold is half of the base one
		g := 0.040 + 0.0015*float32(i)
		add(goldenScenario{name: fmt.Sprintf("primed_preamble_under_way_threshold_sweep_%02d", i), cfg: small(2), payload: 10, lead: 6, tail: 2, gain: g, seed: uint32(830 + i),
			prime: func(d *Demodulator, w int) {
				if w < 6 {
					d.preambleProgress = 1
				}
			}})
	}
	for _, w := range []int{38, 39, 40, 41, 42, 43} { // lock lost while idle in a transmission's tail
		add(goldenScenario{name: fmt.Sprintf("primed_lock_lost_idle_window_%d", w), cfg: small(2), payload: 12, lead: 5, tail: 12, snr: 35, seed: uint32(850 + w),
			prime: func(d *Demodulator, win int) {
				if win == w {
					d.active = false
					d.lockLost = true
				}
			}})
	}
	add(goldenScenario{name: "primed_no_preamble_pattern", cfg: small(2), payload: 30, lead: 5, tail: 6, snr: 35, debug: true, seed: 822,
		prime: func(d *Demodulator, w int) {
			if w == 0 {
				d.cfg.PreamblePattern = nil
			}
		}})
	add(goldenScenario{name: "primed_flat_levels", cfg: small(2), payload: 30, lead: 5, tail: 6, snr: 35, debug: true, seed: 823,
		prime: func(d *Demodulator, w int) {
			if w == 0 {
				d.table.levels = []float32{0.5, 0.5, 0.5, 0.5}
			}
		}})
	add(goldenScenario{name: "primed_lock_lost_after_preamble", cfg: small(2), payload: 40, lead: 5, tail: 6, snr: 35, seed: 814,
		prime: func(d *Demodulator, w int) {
			if w == 30 {
				d.lockLost = true
			}
		}})
	add(goldenScenario{name: "primed_no_agc_buffer", cfg: small(2), payload: 30, lead: 5, tail: 6, snr: 35, seed: 815,
		prime: func(d *Demodulator, w int) {
			if w == 0 {
				d.agcSamples = nil
			}
		}})
	add(goldenScenario{name: "primed_active_silent_preamble", cfg: with(2, func(c *Config) { c.PreamblePattern = []int{0}; c.PreambleLength = 6 }), payload: 20, lead: 2, tail: 3, seed: 816,
		prime: func(d *Demodulator, w int) {
			if w == 0 {
				d.active = true
			}
		}})
	add(goldenScenario{name: "primed_preamble_not_detected_payload", cfg: small(2), payload: 40, lead: 5, tail: 6, snr: 35, seed: 817,
		prime: func(d *Demodulator, w int) {
			if w == 30 {
				d.preambleDetected = false
				d.preambleProgress = d.cfg.PreambleLength
			}
		}})
	add(goldenScenario{name: "primed_lock_acquired_unset_before_loss", cfg: with(2, func(c *Config) { c.LockLossThreshold = 4 }), payload: 20, zerosAfter: 6, lead: 5, tail: 8, snr: 32, seed: 818,
		prime: func(d *Demodulator, w int) {
			if w == 28 {
				d.lockAcquiredIdx = 0
			}
		}})
	return sc
}

// goldenSeedShift is added to every seed (MASK_GOLDEN_SEED_SHIFT).
func goldenSeedShift() uint32 {
	n, _ := strconv.Atoi(os.Getenv("MASK_GOLDEN_SEED_SHIFT"))
	return uint32(n)
}

// goldenStream builds the scenario's samples.
func goldenStream(t testing.TB, sc goldenScenario) (cfg Config, samples []float32) {
	t.Helper()
	cfg = DefaultConfig()
	sc.cfg(&cfg)
	require.NoError(t, cfg.Validate())
	sps := cfg.SamplesPerSymbol
	r := rng((sc.seed+goldenSeedShift())*2654435761 + 1)
	if sc.noiseOnly {
		samples = make([]float32, sc.payload*sps)
	} else {
		mask := byte(cfg.constellationSize() - 1)
		packet := func(zerosFirst, n, zerosAfter int) []float32 {
			symbols := make([]byte, zerosFirst+n+zerosAfter)
			for i := zerosFirst; i < zerosFirst+n; i++ {
				symbols[i] = byte(r.next()) & mask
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
		first := packet(sc.zerosFirst, sc.payload, sc.zerosAfter)
		stream := make([]float32, 0, len(first)*2)
		stream = append(stream, make([]float32, sc.lead*sps)...)
		stream = append(stream, first...)
		if sc.second > 0 {
			stream = append(stream, make([]float32, sc.gap*sps)...)
			stream = append(stream, packet(0, sc.second, 0)...)
		}
		stream = append(stream, make([]float32, sc.tail*sps)...)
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
	"agcGain", "agcReference", "agcMinLevel", "agcMaxLevel", "agcSamplesSum", "rawSignalSum",
	"backgroundEMASnapshot", "signalEMASnapshot", "powerEMA", "powerPeak", "powerMin", "powerMax",
	"carrier0", "carrier1", "qualitySNR", "qualitySignalStrength",
}

// snapshot records everything decodeSymbol can change, plus what the carrier generator holds (read through a copy that generates two samples) and the
// numbers Quality derives from the state.
func snapshot(d *Demodulator, symbol int) goldenState {
	var g goldenState
	g.i(symbol)
	g.b(d.active)
	g.b(d.preambleDetected)
	g.i(d.preambleProgress)
	g.i(d.silenceCount)
	g.i(d.zeroSymbolCount)
	g.b(d.lockLost)
	g.i(d.symbolIndex)
	g.i(len(d.agcSamples))
	g.b(d.agcSamples == nil)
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
	g.i(d.powerTracker.Count())
	g.f(d.agcGain)
	g.f(d.agcReference)
	g.f(d.agcMinLevel)
	g.f(d.agcMaxLevel)
	var sum float32
	for _, a := range d.agcSamples {
		sum += a
	}
	g.f(sum)
	g.f(d.rawSignalSum)
	g.f(d.backgroundEMASnapshot)
	g.f(d.signalEMASnapshot)
	g.f(d.powerTracker.EMA())
	g.f(d.powerTracker.Peak())
	g.f(d.powerTracker.Min())
	g.f(d.powerTracker.Max())
	carrier := d.carrier
	var probe [2]float32
	carrier.Generate(probe[:])
	g.f(probe[0])
	g.f(probe[1])
	q := d.Quality()
	g.f(q.SNR)
	g.f(q.SignalStrength)
	return g
}

// logNumbers matches the decimal numbers of a debug log line. They are masked before the log is hashed: the log's lines, its integers and its
// booleans are exact, its floats are the state's floats, which the float golden holds within a tolerance.
var logNumbers = regexp.MustCompile(`-?[0-9]+\.[0-9]+`)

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
		d.SetDebugLogging(true)
		oldOut, oldFlags := log.Writer(), log.Flags()
		log.SetOutput(&logText)
		log.SetFlags(0)
		defer func() { log.SetOutput(oldOut); log.SetFlags(oldFlags) }()
	}
	win := cfg.SamplesPerSymbol
	tr := goldenTrace{}
	if dump {
		tr.text = &strings.Builder{}
	}
	for off := 0; off+win <= len(samples); off += win {
		if sc.prime != nil {
			sc.prime(d, off/win)
		}
		logText.Reset()
		sym := d.decodeSymbol(samples[off : off+win])
		d.totalSamplesProcessed += win // Process counts the window after decoding it
		st := snapshot(d, sym)
		h := sha256.New()
		h.Write(st.ints)
		h.Write(logNumbers.ReplaceAll(logText.Bytes(), []byte("#")))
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
	update := os.Getenv("MASK_GOLDEN_UPDATE") != ""
	dumpDir := os.Getenv("MASK_GOLDEN_DUMP")
	shifted := os.Getenv("MASK_GOLDEN_SEED_SHIFT") != ""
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
		hdr := "# written by MASK_GOLDEN_UPDATE=1 go test -run TestDemodulatorGolden (see demodulator_golden_test.go)\n"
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
	cfg, samples := goldenStream(t, findScenario(t, "4ask_snr30"))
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
	require.Zero(t, allocs, "allocations per decodeSymbol")
}

// TestDemodulatorGoldenScenariosReachTheBranches is the other half of the golden: a golden that never enters a branch proves nothing about it. It runs
// every scenario and counts what the state shows.
func TestDemodulatorGoldenScenariosReachTheBranches(t *testing.T) {
	var silent, preamble, payload, lockLosses, lockLostWindows int
	for _, sc := range goldenScenarios() {
		cfg, samples := goldenStream(t, sc)
		d, err := NewDemodulator(cfg)
		require.NoError(t, err)
		win := cfg.SamplesPerSymbol
		for off := 0; off+win <= len(samples); off += win {
			if sc.prime != nil {
				sc.prime(d, off/win)
			}
			sym := d.decodeSymbol(samples[off : off+win])
			d.totalSamplesProcessed += win
			switch {
			case sym >= 0:
				payload++
			case d.preambleProgress > 0 && !d.preambleDetected:
				preamble++
			default:
				silent++
			}
			if d.lockLost {
				lockLostWindows++
			}
		}
		lockLosses += d.unlockCount
	}
	require.Greater(t, silent, 0, "no scenario had a silent window")
	require.Greater(t, preamble, 0, "no scenario had a preamble window")
	require.Greater(t, payload, 0, "no scenario decoded a payload symbol")
	require.Greater(t, lockLosses, 0, "no scenario lost a lock")
	t.Logf("windows over all scenarios: not decoded (silent or after a lock loss) %d, preamble %d, payload symbols %d; locks lost %d", silent, preamble, payload, lockLosses)
}

// BenchmarkDemodulatorProcess runs a whole noisy 4-ASK transmission (default configuration, 12 data symbols, 35 dB) through Process: the cost of the
// per-symbol work, which is what decodeSymbol does.
func BenchmarkDemodulatorProcess(b *testing.B) {
	cfg, samples := goldenStream(b, findScenario(b, "default_4ask_snr35"))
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
