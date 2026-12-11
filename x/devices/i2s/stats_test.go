package i2s

import (
	"reflect"
	"testing"
)

// Hazards is the sum of the five ways audio can go wrong in the handover, each by one, and no other figure moves it.
func TestHazardsCountsEveryWayTheHandoverCanFailAndNothingElse(t *testing.T) {
	counted := map[string]bool{"Skips": true, "BusyHits": true, "LateReleases": true, "TXStall": true, "RXStall": true}
	typ := reflect.TypeOf(Stats{})
	for i := 0; i < typ.NumField(); i++ {
		name := typ.Field(i).Name
		var s Stats
		f := reflect.ValueOf(&s).Elem().Field(i)
		switch f.Kind() {
		case reflect.Uint32:
			f.SetUint(1)
		case reflect.Int32:
			f.SetInt(1)
		}
		want := uint32(0)
		if counted[name] {
			want = 1
		}
		if got := s.Hazards(); got != want {
			t.Errorf("only %s = 1: Hazards() = %d, want %d", name, got, want)
		}
	}
	all := Stats{Skips: 1, BusyHits: 2, LateReleases: 4, TXStall: 8, RXStall: 16, Drops: 99, Resyncs: 99, SkewOdd: 99, RXBad: 99, NoticeLagMax: 99}
	if got := all.Hazards(); got != 31 {
		t.Errorf("Hazards() = %d, want 31", got)
	}
	var h Stats
	if h.Hazards() != 0 {
		t.Error("a port that did nothing has hazards")
	}
}
