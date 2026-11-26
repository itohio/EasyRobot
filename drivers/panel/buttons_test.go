package panel

import (
	"testing"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
)

// fakeKeys holds the level of each button pin; true is the pull-up's high
// (released), false is pressed.
type fakeKeys [ButtonCount]bool

type fakeKey struct {
	keys *fakeKeys
	b    Button
}

func (k fakeKey) Get() bool { return k.keys[k.b] }

func newFakeButtons() (*Buttons, *fakeKeys) {
	var keys fakeKeys
	var pins [ButtonCount]uc8179.InPin
	for b := range pins {
		keys[b] = true
		pins[b] = fakeKey{&keys, Button(b)}
	}
	return NewButtons(pins), &keys
}

// run polls every ms from from to to inclusive and returns the events with
// the time of each.
func run(b *Buttons, from, to uint32) (evs []Event, at []uint32) {
	for now := from; now <= to; now++ {
		if e, ok := b.Poll(now); ok {
			evs = append(evs, e)
			at = append(at, now)
		}
	}
	return
}

func TestButtonsBounceUnder20msGivesNoEvent(t *testing.T) {
	b, keys := newFakeButtons()
	run(b, 0, 9)
	keys[Confirm] = false
	run(b, 10, 28) // low for 19 polls, 10..28
	keys[Confirm] = true
	if evs, _ := run(b, 29, 200); len(evs) != 0 {
		t.Fatalf("a 19 ms bounce gave events %v, want none", evs)
	}
	// Chatter: low and high alternate every 5 ms for 100 ms, then it rests high.
	for now := uint32(200); now < 300; now++ {
		keys[Up] = (now/5)%2 == 0
		if e, ok := b.Poll(now); ok {
			t.Fatalf("chatter gave %v at %d ms, want none", e, now)
		}
	}
	keys[Up] = true
	if evs, _ := run(b, 300, 400); len(evs) != 0 {
		t.Fatalf("after the chatter, events %v, want none", evs)
	}
}

func TestButtonsHeldPressIsOnePressThenOneRelease(t *testing.T) {
	b, keys := newFakeButtons()
	run(b, 0, 9)
	keys[Menu] = false
	evs, at := run(b, 10, 2000) // held for two seconds
	if len(evs) != 1 || evs[0] != (Event{Menu, Press, 10}) {
		t.Fatalf("held press gave %v, want exactly one {Menu Press}", evs)
	}
	if at[0] != 30 {
		t.Fatalf("press at %d ms, want 30 (low since 10 ms, held 20 ms)", at[0])
	}
	keys[Menu] = true
	evs, at = run(b, 2001, 2100)
	if len(evs) != 1 || evs[0] != (Event{Menu, Release, 2001}) || at[0] != 2021 {
		t.Fatalf("release gave %v at %v, want one {Menu Release} at 2021", evs, at)
	}
}

func TestButtonsTwoButtonsInTurnGiveTwoEventsInOrder(t *testing.T) {
	b, keys := newFakeButtons()
	run(b, 0, 9)
	keys[Down] = false
	evs, _ := run(b, 10, 100)
	keys[Down] = true
	more, _ := run(b, 101, 150)
	keys[Exit] = false
	more2, _ := run(b, 151, 250)
	keys[Exit] = true
	more3, _ := run(b, 251, 300)
	got := append(append(append(evs, more...), more2...), more3...)
	want := []Event{{Down, Press, 10}, {Down, Release, 101}, {Exit, Press, 151}, {Exit, Release, 251}}
	if len(got) != len(want) {
		t.Fatalf("events %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("event %d = %v, want %v (all %v)", i, got[i], want[i], got)
		}
	}
}

// Two buttons that become stable on the same poll give one event per call,
// the lower-numbered button first, and none is lost.
func TestButtonsSimultaneousPressesGiveOneEventPerPoll(t *testing.T) {
	b, keys := newFakeButtons()
	run(b, 0, 9)
	keys[Up], keys[Menu] = false, false
	evs, at := run(b, 10, 100)
	want := []Event{{Menu, Press, 10}, {Up, Press, 10}}
	if len(evs) != 2 || evs[0] != want[0] || evs[1] != want[1] || at[1] != at[0]+1 {
		t.Fatalf("events %v at %v, want %v on consecutive polls", evs, at, want)
	}
}

func TestButtonsEveryButtonIsItsOwnPin(t *testing.T) {
	for b := Button(0); b < ButtonCount; b++ {
		bs, keys := newFakeButtons()
		run(bs, 0, 9)
		keys[b] = false
		evs, _ := run(bs, 10, 60)
		if len(evs) != 1 || evs[0] != (Event{b, Press, 10}) {
			t.Fatalf("button %d pressed gave %v, want {%d Press}", b, evs, b)
		}
	}
}

func TestButtonsClockWrapDoesNotFakeAPress(t *testing.T) {
	b, keys := newFakeButtons()
	start := ^uint32(0) - 5 // the ms counter wraps 6 polls later
	for now := start; now != start+10; now++ {
		b.Poll(now)
	}
	keys[Confirm] = false
	var evs []Event
	for now := start + 10; now != start+60; now++ {
		if e, ok := b.Poll(now); ok {
			evs = append(evs, e)
		}
	}
	if len(evs) != 1 || evs[0] != (Event{Confirm, Press, start + 10}) {
		t.Fatalf("press across the wrap gave %v, want one {Confirm Press}", evs)
	}
}

func TestButtonsPollAllocatesNothing(t *testing.T) {
	b, keys := newFakeButtons()
	now := uint32(0)
	if n := testing.AllocsPerRun(1000, func() {
		keys[Menu] = now%200 >= 100 // a press and release every 200 ms
		b.Poll(now)
		now++
	}); n != 0 {
		t.Fatalf("Poll allocates %v times per call, want 0", n)
	}
}

// An event carries the ms at which its level changed, not the ms of the poll
// that returned it: a poll that comes late (a refresh's SPI streaming does not
// poll) must not make the press or the release later than it was seen.
func TestButtonsEventsCarryTheEdgeTime(t *testing.T) {
	b, keys := newFakeButtons()
	run(b, 0, 9)
	keys[Menu] = false
	b.Poll(10)           // the level change is seen at 10
	e, ok := b.Poll(300) // the next poll comes 290 ms late
	if !ok || e != (Event{Menu, Press, 10}) {
		t.Fatalf("late poll gave %v, %v, want {Menu Press 10}", e, ok)
	}
	keys[Menu] = true
	b.Poll(400) // the release is seen at 400
	e, ok = b.Poll(650)
	if !ok || e != (Event{Menu, Release, 400}) {
		t.Fatalf("late poll gave %v, %v, want {Menu Release 400}", e, ok)
	}
}
