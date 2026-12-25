package colorscience

import (
	"strings"
	"testing"
	"time"
)

// withDeadline runs f and fails the test if it does not return within 20 s.
func withDeadline(t *testing.T, f func()) {
	t.Helper()
	done := make(chan struct{})
	go func() { defer close(done); f() }()
	select {
	case <-done:
	case <-time.After(20 * time.Second):
		t.Fatal("did not finish within 20s")
	}
}

// TestNewWhitePointFollowsLoadedIlluminant: the illuminant loader accepts a name in any case and with an observer
// suffix ("d50", "D50/10"), and the white point must be the one of the illuminant that was loaded, not the D65 fallback.
func TestNewWhitePointFollowsLoadedIlluminant(t *testing.T) {
	withDeadline(t, func() {
		for _, c := range []struct {
			name     string
			observer ObserverType
			want     WhitePoint
		}{
			{"D50", Observer2Deg, WhitePointD50_2},
			{"d50", Observer2Deg, WhitePointD50_2},
			{"D50/10", Observer10Deg, WhitePointD50_10},
			{"d50/2", Observer2Deg, WhitePointD50_2},
			{"a", Observer10Deg, WhitePointA},
			{"D65", Observer10Deg, WhitePointD65_10},
		} {
			cs, err := New(WithObserver(c.observer), WithIlluminant(c.name))
			if err != nil {
				t.Errorf("%q: New: %v", c.name, err)
				continue
			}
			if got := cs.WhitePoint(); got != c.want {
				t.Errorf("%q, observer %s: white point %v, want %v", c.name, c.observer, got, c.want)
			}
		}
	})
}

// TestNewUnknownIlluminantNamesIt: New refuses an illuminant it has no data for, naming it (it never falls back to D65).
func TestNewUnknownIlluminantNamesIt(t *testing.T) {
	withDeadline(t, func() {
		for _, name := range []string{"D60", "F2", "nonsense"} {
			cs, err := New(WithIlluminant(name))
			if err == nil || !strings.Contains(err.Error(), strings.ToUpper(name)) {
				t.Errorf("New(%q) = %v, %v; want an error naming %q", name, cs, err, strings.ToUpper(name))
			}
		}
	})
}
