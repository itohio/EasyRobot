package colorscience

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
)

// TestWhitePointForIlluminantCharacterisation pins getWhitePointForIlluminant for every illuminant name it knows, an
// unknown name and the empty name, under both observers and an unknown observer, against testdata/white_points.golden
// (set WHITEPOINT_GOLDEN_UPDATE=1 to rewrite it after an intended change), under a 20 s deadline. Pinned oddities, not
// endorsed: D55 has no 2° white point, so both observers get the 10° one; any observer but the 2° is the 10°; names are
// case-sensitive and an unknown one falls back to D65.
func TestWhitePointForIlluminantCharacterisation(t *testing.T) {
	names := []string{"D50", "D55", "D65", "D75", "A", "B", "C", "E", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12",
		"LED_CW_6500K", "LED_NW_4300K", "LED_WW_3000K", "LED_VWW_2200K", "d65", "D60", "", "F13"}
	got := make(chan string, 1)
	go func() {
		var b strings.Builder
		for _, n := range names {
			for _, obs := range []ObserverType{Observer2Deg, Observer10Deg, "5"} {
				fmt.Fprintf(&b, "%q observer %q: %v\n", n, obs, [3]float32(getWhitePointForIlluminant(n, obs)))
			}
		}
		got <- b.String()
	}()
	var report string
	select {
	case report = <-got:
	case <-time.After(20 * time.Second):
		t.Fatal("did not finish within 20s")
	}
	if os.Getenv("WHITEPOINT_GOLDEN_UPDATE") != "" {
		if err := os.WriteFile("testdata/white_points.golden", []byte(report), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/white_points.golden")
	if err != nil {
		t.Fatal(err)
	}
	if g, w := strings.Split(report, "\n"), strings.Split(string(want), "\n"); !slices.Equal(g, w) {
		t.Errorf("getWhitePointForIlluminant differs from testdata/white_points.golden:\n--- got ---\n%s--- want ---\n%s", report, want)
	}
}
