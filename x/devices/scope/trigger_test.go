package scope_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/i2slpf"
	"github.com/itohio/EasyRobot/x/devices/scope"
)

// snapshots of every kind the display meets, by name; the lengths include a window shorter than a trace.
func snapshots() map[string][]int16 {
	rng := rand.New(rand.NewSource(7))
	out := map[string][]int16{}
	for _, hz := range []float64{40, 100, 700, 1500, 4000} {
		for _, phase := range []float64{0, 0.7, 2.1, 4.0, 5.5} {
			for _, amp := range []float64{200, 9000, 32767} {
				s := make([]int16, scope.Snapshot)
				for i := range s {
					s[i] = int16(amp * math.Sin(2*math.Pi*hz*float64(i*scope.Decimate)/48046.875+phase))
				}
				out["sine "+itoa(int(hz))+" Hz phase "+itoa(int(phase*10))+" amp "+itoa(int(amp))] = s
			}
		}
	}
	noise := make([]int16, scope.Snapshot)
	for i := range noise {
		noise[i] = int16(rng.Intn(65536) - 32768)
	}
	out["noise"] = noise
	noisySine := make([]int16, scope.Snapshot)
	for i := range noisySine {
		noisySine[i] = int16(8000*math.Sin(float64(i)*0.2)) + int16(rng.Intn(4000)-2000)
	}
	out["sine in noise"] = noisySine
	out["silence"] = make([]int16, scope.Snapshot)
	hi, lo, imp := make([]int16, scope.Snapshot), make([]int16, scope.Snapshot), make([]int16, scope.Snapshot)
	for i := range hi {
		hi[i], lo[i] = 500, -500
	}
	imp[300] = 30000
	out["constant above zero"], out["constant below zero"], out["one impulse"] = hi, lo, imp
	falling := make([]int16, scope.Snapshot)
	for i := range falling {
		falling[i] = int16(30000 - i*70)
	}
	out["slow falling ramp"] = falling
	out["short window (shorter than a trace)"] = noise[:100]
	out["window of exactly a trace"] = noisySine[:128]
	out["empty"] = nil
	return out
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	s := ""
	for ; n > 0; n /= 10 {
		s = string(rune('0'+n%10)) + s
	}
	return s
}

// Trigger gives what i2slpf's does, for every snapshot and trace width tried.
func TestTriggerIsTheSameAsI2slpfs(t *testing.T) {
	for name, snap := range snapshots() {
		for _, width := range []int{0, 1, 64, 128, 500, 768, 1000} {
			ws, wok := i2slpf.Trigger(snap, width)
			gs, gok := scope.Trigger(snap, width)
			if ws != gs || wok != gok {
				t.Fatalf("%s, width %d: scope (%d, %v), i2slpf (%d, %v)", name, width, gs, gok, ws, wok)
			}
		}
	}
}

// Gain gives what i2slpf's does for every peak, and the power-of-two ladder is what it says: the largest g in 1..64 with peak*g*2 <= 32767.
func TestGainIsTheSameAsI2slpfs(t *testing.T) {
	for peak := -5; peak <= 40000; peak++ {
		if w, g := i2slpf.Gain(peak), scope.Gain(peak); w != g {
			t.Fatalf("peak %d: scope %d, i2slpf %d", peak, g, w)
		}
	}
}

// the trace stands still: a rising crossing, the same place of the wave whatever the phase.
func TestTriggerFindsARisingCrossing(t *testing.T) {
	for _, phase := range []float64{0, 0.7, 2.1, 4.0, 5.5} {
		snap := make([]int16, scope.Snapshot)
		for i := range snap {
			snap[i] = int16(20000 * math.Sin(2*math.Pi*700*float64(i*scope.Decimate)/48046.875+phase))
		}
		start, ok := scope.Trigger(snap, 128)
		if !ok || start+128 > len(snap) || snap[start-1] >= 0 || snap[start] < 0 || snap[start+3] <= 0 {
			t.Fatalf("phase %.1f: start %d ok %v", phase, start, ok)
		}
	}
}

// no crossing: silence, a constant, a falling ramp and a window too short all report ok false, and the start keeps a whole trace inside
// the window (the middle of the older part) when the window can hold one, else 0.
func TestTriggerWithNoCrossing(t *testing.T) {
	for name, snap := range snapshots() {
		if name != "silence" && name != "constant above zero" && name != "constant below zero" && name != "slow falling ramp" &&
			name != "short window (shorter than a trace)" && name != "empty" {
			continue
		}
		start, ok := scope.Trigger(snap, 128)
		if ok {
			t.Fatalf("%s: found a crossing at %d", name, start)
		}
		if start < 0 || (len(snap) >= 128 && start+128 > len(snap)) || (len(snap) < 128 && start != 0) {
			t.Fatalf("%s: start %d for a window of %d", name, start, len(snap))
		}
	}
	if start, _ := scope.Trigger(make([]int16, scope.Snapshot), 128); start != (scope.Snapshot-128)/2 {
		t.Fatalf("the fallback start is %d, want the middle of the older part, %d", start, (scope.Snapshot-128)/2)
	}
}

// the gain is the largest power of two up to 64 that keeps peak*g within full scale (32767): a silent or tiny input is the clamp at 64,
// 511 is the last peak that still gets 64, 16383 doubles once, 16384 and above stay at 1.
func TestGainLadderAndClamp(t *testing.T) {
	for _, tc := range [][2]int{{0, 64}, {1, 64}, {255, 64}, {511, 64}, {512, 32}, {8000, 4}, {16383, 2}, {16384, 1}, {20000, 1}, {32767, 1}, {1 << 20, 1}} {
		peak, want := tc[0], tc[1]
		if got := scope.Gain(peak); got != want {
			t.Fatalf("Gain(%d) = %d, want %d", peak, got, want)
		}
		if want < 64 && peak*want*2 <= 32767 {
			t.Fatalf("table error: %d could double", peak)
		}
	}
	for peak := 0; peak <= 40000; peak++ {
		g := scope.Gain(peak)
		if g < 1 || g > 64 || g&(g-1) != 0 || (g > 1 && peak*g > 32767) {
			t.Fatalf("Gain(%d) = %d: not a power of two in 1..64 that fits", peak, g)
		}
	}
}
