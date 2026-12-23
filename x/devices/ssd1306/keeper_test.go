package ssd1306

import (
	"errors"
	"testing"
	"time"
)

// fakePanel is a panel that can be there or not, counting what the Keeper asks of it.
type fakePanel struct {
	present      bool
	errs         uint32
	probes, init int
	initFails    bool
}

func (f *fakePanel) Errors() uint32 { return f.errs }
func (f *fakePanel) Probe() bool    { f.probes++; return f.present }
func (f *fakePanel) Init() error {
	f.init++
	if f.initFails {
		f.errs++
		return errors.New("init failed")
	}
	return nil
}

// write is what a frame chunk does: it fails while the panel is away.
func (f *fakePanel) write() {
	if !f.present {
		f.errs++
	}
}

const ms = time.Millisecond

func TestAPanelThatLosesPowerIsReinitialisedWhenItComesBackAndTheCallerRedraws(t *testing.T) {
	p := &fakePanel{present: true}
	k := NewKeeper(p, 2*time.Second, 0)
	var now time.Duration
	tick := func() Event { now += ms; return k.Tick(now) }

	for range 1500 { // 1.5 s of healthy running: no probe yet (2 s), no event
		if e := tick(); e != EventNone {
			t.Fatalf("event %v while healthy", e)
		}
	}
	p.present = false
	p.write() // the first failed write
	if e := tick(); e != EventLost || !k.Down() {
		t.Fatalf("a failed write gave %v, down %v", e, k.Down())
	}
	// away: no Init, a probe at most every 2 s
	probesBefore := p.probes
	for range 5000 {
		p.write()
		if e := tick(); e == EventRecovered {
			t.Fatal("recovered while the panel is away")
		}
	}
	if p.init != 0 {
		t.Errorf("%d inits while the panel was away", p.init)
	}
	// lost at 1.501 s, the Tick after it probes at once, then one probe per 2 s: 1.502, 3.502, 5.502 s inside the 5,000 ticks that follow
	if n := p.probes - probesBefore; n != 3 {
		t.Errorf("%d probes in 5 s, want exactly 3 (one at the loss, then one per 2 s)", n)
	}
	// it comes back: the next probe finds it, Init runs once, the caller is told to redraw
	p.present = true
	var got Event
	for i := 0; i < 2100 && got != EventRecovered; i++ {
		got = tick()
	}
	if got != EventRecovered || p.init != 1 || k.Down() || k.Recoveries() != 1 {
		t.Fatalf("recovery: event %v, inits %d, down %v, recoveries %d", got, p.init, k.Down(), k.Recoveries())
	}
	if d := k.Downtime(now); d != 6499*ms { // lost at 1.501 s, the clock stands at 8.000 s when it recovers
		t.Errorf("downtime %v, want exactly 6.499 s", d)
	}
	// healthy again: nothing more happens
	for range 5000 {
		if e := tick(); e != EventNone {
			t.Fatalf("event %v after recovery", e)
		}
	}
	if p.init != 1 {
		t.Errorf("%d inits in all, want 1", p.init)
	}
}

func TestAPanelThatVanishesWithoutAFailedWriteIsFoundByTheProbe(t *testing.T) {
	p := &fakePanel{present: true}
	k := NewKeeper(p, 2*time.Second, 0)
	var now time.Duration
	p.present = false // nothing is writing: no error counted
	var got Event
	for i := 0; i < 2100 && got == EventNone; i++ {
		now += ms
		got = k.Tick(now)
	}
	if got != EventLost {
		t.Fatalf("the probe did not notice: %v", got)
	}
	p.present = true
	for i := 0; i < 2100 && got != EventRecovered; i++ {
		now += ms
		got = k.Tick(now)
	}
	if got != EventRecovered || p.init != 1 {
		t.Errorf("recovery %v inits %d", got, p.init)
	}
}

func TestAnInitThatFailsItselfDoesNotSpinTheKeeper(t *testing.T) {
	p := &fakePanel{present: true, initFails: true}
	k := NewKeeper(p, 2*time.Second, 0)
	var now time.Duration
	p.errs++          // a failed write, the panel is there but misbehaving
	for range 20000 { // 20 s, with a failed write every 40 ms (a 23 fps frame)
		now += ms
		if now%40 == 0 {
			p.errs++
		}
		k.Tick(now)
	}
	if k.InitFailures() != 10 || k.Recoveries() != 0 || !k.Down() {
		t.Errorf("init failures %d, recoveries %d, down %v: a panel that cannot be initialised is never called recovered", k.InitFailures(), k.Recoveries(), k.Down())
	}
	if p.init != 10 {
		t.Errorf("%d inits in 20 s, want exactly 10 (one per 2 s: no spinning, no giving up)", p.init)
	}
}

func TestEachTickDoesAtMostOneProbeAndOneInit(t *testing.T) {
	p := &fakePanel{present: false}
	k := NewKeeper(p, time.Second, 0)
	var now time.Duration
	for range 10 {
		now += time.Second
		pr, in := p.probes, p.init
		p.errs++
		k.Tick(now)
		if p.probes-pr > 1 || p.init-in > 1 {
			t.Fatalf("a tick did %d probes and %d inits", p.probes-pr, p.init-in)
		}
	}
}

func TestDeviceSatisfiesLink(t *testing.T) {
	var _ Link = (*Device)(nil)
}

// stuckPanel is a panel on a stuck bus: every operation hangs until TinyGo's I2C deadline, advancing a clock
// by what it would cost (the bounds are in keeper.go): a probe 8.1 ms, an init 133 ms. It answers its probe
// when ack is set, to model a panel that answers but whose init then hangs.
type stuckPanel struct {
	clock  *time.Duration
	ack    bool
	errs   uint32
	inits  int
	probes int
}

func (s *stuckPanel) Errors() uint32 { return s.errs }
func (s *stuckPanel) Probe() bool {
	s.probes++
	*s.clock += 8100 * time.Microsecond
	if !s.ack {
		s.errs++
	}
	return s.ack
}
func (s *stuckPanel) Init() error {
	s.inits++
	*s.clock += 133 * ms
	s.errs += 16
	return nil
}

func TestAPanelThatHangsTheBusCostsCoreZeroAFewMillisecondsAndNeverTheGuardsThreeSeconds(t *testing.T) {
	for _, ack := range []bool{false, true} {
		var clock time.Duration
		p := &stuckPanel{clock: &clock, ack: ack}
		k := NewKeeper(p, 2*time.Second, 0)
		var worst, spent time.Duration
		for clock < 60*time.Second {
			clock += ms // the loop's own work
			p.errs++    // a frame chunk failed (the draw is skipped while Down, this is the first)
			before := clock
			k.Tick(clock)
			cost := clock - before
			spent += cost
			worst = max(worst, cost)
			if k.Down() { // the caller does not draw while the panel is away: no more failed writes
				p.errs = k.seen
			}
		}
		// one probe every 2 s: 29 in the 60 s; each costs 8.1 ms, and with an answering panel its init 133 ms more
		wantWorst, wantSpent := 8100*time.Microsecond, 29*8100*time.Microsecond
		if ack {
			wantWorst, wantSpent = 141100*time.Microsecond, 29*141100*time.Microsecond
		}
		if worst != wantWorst || spent != wantSpent || p.probes != 29 {
			t.Errorf("ack %v: worst Tick %v (want %v), %v spent (want %v), %d probes (want 29)", ack, worst, wantWorst, spent, wantSpent, p.probes)
		}
	}
}
