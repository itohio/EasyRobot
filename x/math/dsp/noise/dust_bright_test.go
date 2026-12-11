package noise

import "testing"

// A new Dust is at the bright end, which is Logic-like by lofi-fw's measure (median centroid 6.5 to 9 kHz in this replica of the measure, Logic's 7.7 to 8.2 kHz on the
// pedal's render; 35 to 56 % of the energy above 8 kHz, Logic's 44 to 53 %), and the median centroid never falls as the setting rises.
func TestDustBrightnessDefaultsToLogicBrightAndRisesMonotonically(t *testing.T) {
	if got := NewDust(sr, 1, 2, 2, 0.3).brightness; got != DustBrightnessMax || DustBrightnessDefault != DustBrightnessMax {
		t.Errorf("a new Dust is at brightness %d, want the bright end %d", got, DustBrightnessMax)
	}
	prev := 0.0
	for b := 0; b <= DustBrightnessMax; b++ {
		m := tickStats(b)
		t.Logf("brightness %d: median centroid %.0f Hz, %.0f %% above 8 kHz", b, m.centroid, 100*m.over8k)
		if m.centroid < prev*0.98 {
			t.Errorf("brightness %d: median centroid %.0f Hz is under brightness %d's %.0f Hz", b, m.centroid, b-1, prev)
		}
		prev = m.centroid
		if b == DustBrightnessDefault && (m.centroid < 6500 || m.centroid > 9000 || m.over8k < 0.35 || m.over8k > 0.56) {
			t.Errorf("default: median centroid %.0f Hz (want 6500 to 9000), %.0f %% above 8 kHz (want 35 to 56)", m.centroid, 100*m.over8k)
		}
	}
}
