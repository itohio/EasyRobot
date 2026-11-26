package demo

import (
	"errors"
	"testing"
)

// fakeShow is a show over a fake clock and a refresh that draws all 300 rows
// like the panel driver's full update, and counts the refreshes.
type fakeShow struct {
	*Show
	t         uint32
	refreshes int
	scenes    []int // the scene on each refresh
	fail      error
}

func newFakeShow() *fakeShow {
	f := &fakeShow{scenes: make([]int, 0, 1024)} // room for every test's refreshes, so recording never allocates
	var r Renderer
	r.Init(testBuildID)
	var row [RowBytes]byte
	f.Show = NewShow(&r, func() uint32 { return f.t }, func(rows func(y int, dst []byte)) error {
		for y := range Height {
			rows(y, row[:])
		}
		f.refreshes++
		f.scenes = append(f.scenes, f.Show.Scene())
		return f.fail
	})
	return f
}

func TestShowLoopsTitleThenTypeWithOneRefreshEach(t *testing.T) {
	f := newFakeShow()
	step := func(at uint32) bool { f.t = at; return f.Step() }
	for _, c := range []struct {
		at        uint32
		refreshed bool
		scene     int
	}{
		{0, true, SceneTitle},
		{1, false, SceneTitle},
		{5999, false, SceneTitle},
		{6000, true, SceneType},
		{6001, false, SceneType},
		{15999, false, SceneType},
		{16000, true, SceneTitle},
		{21999, false, SceneTitle},
		{22000, true, SceneType},
	} {
		if got := step(c.at); got != c.refreshed || f.Scene() != c.scene {
			t.Fatalf("t=%d: refreshed=%v scene=%d, want refreshed=%v scene=%d", c.at, got, f.Scene(), c.refreshed, c.scene)
		}
	}
	if want := []int{SceneTitle, SceneType, SceneTitle, SceneType}; f.refreshes != 4 || len(f.scenes) != 4 || f.scenes[0] != want[0] || f.scenes[1] != want[1] || f.scenes[2] != want[2] || f.scenes[3] != want[3] {
		t.Fatalf("%d refreshes, scenes %v, want one per entry: %v", f.refreshes, f.scenes, want)
	}
}

// The dwell runs from the end of the refresh, and the clock may wrap.
func TestShowDwellFromTheRefreshEndAcrossAWrap(t *testing.T) {
	f := newFakeShow()
	f.t = ^uint32(0) - 2999 // 3000 ms before the wrap
	f.Step()
	f.t += 5999
	if f.Step() {
		t.Fatalf("scene 2 entered 5999 ms in, want 6000")
	}
	f.t++
	if !f.Step() || f.Scene() != SceneType {
		t.Fatalf("scene 2 not entered at 6000 ms across the clock wrap")
	}
}

func TestShowFailedRefreshIsNotRetried(t *testing.T) {
	f := newFakeShow()
	f.fail = errors.New("busy")
	f.t = 100
	f.Step()
	if f.Err == nil || f.refreshes != 1 {
		t.Fatalf("Err=%v refreshes=%d after a failed refresh, want the error and 1", f.Err, f.refreshes)
	}
	f.t = 5000
	if f.Step() || f.refreshes != 1 {
		t.Fatalf("a failed refresh was retried inside the dwell")
	}
	f.fail = nil
	f.t = 6100
	if !f.Step() || f.Err != nil || f.Scene() != SceneType {
		t.Fatalf("the show did not move on to scene 2 after the dwell (Err=%v scene=%d)", f.Err, f.Scene())
	}
}

func TestShowStepAllocatesNothing(t *testing.T) {
	f := newFakeShow()
	f.t = 0
	f.Step() // setup
	// Each run steps past a dwell, so it refreshes: all 300 rows of a scene.
	if n := testing.AllocsPerRun(6, func() {
		f.t += 10000
		f.Step()
	}); n != 0 {
		t.Fatalf("a Step that refreshes allocates %v times, want 0", n)
	}
}
