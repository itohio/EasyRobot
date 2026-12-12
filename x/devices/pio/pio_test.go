package pio

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// On a fresh block the first claim is state machines 0 and 1 and the instruction slots from 0: the I2S port's programs jump to absolute
// addresses and are written for exactly that.
func TestFirstClaimIsStateMachinesZeroAndOneFromSlotZero(t *testing.T) {
	var b Block
	c, err := b.Claim(2, 26)
	if err != nil || c != (Claim{SMs: 0b11, Offset: 0, Len: 26}) {
		t.Fatalf("claim %+v, %v", c, err)
	}
	if sm, ok := c.SM(0); !ok || sm != 0 {
		t.Errorf("first state machine %d %v", sm, ok)
	}
	if sm, ok := c.SM(1); !ok || sm != 1 {
		t.Errorf("second state machine %d %v", sm, ok)
	}
	if _, ok := c.SM(2); ok {
		t.Error("a third state machine in a claim of two")
	}
	if !c.Has(0) || !c.Has(1) || c.Has(2) || c.Has(7) {
		t.Error("Has")
	}
	// the next device gets what is left: the other two state machines, the slots after
	d, err := b.Claim(2, 6)
	if err != nil || d != (Claim{SMs: 0b1100, Offset: 26, Len: 6}) {
		t.Fatalf("second claim %+v, %v", d, err)
	}
}

func TestClaimFailsWhenTheBlockIsShortAndTakesNothing(t *testing.T) {
	var b Block
	if _, err := b.Claim(2, 26); err != nil {
		t.Fatal(err)
	}
	if _, err := b.Claim(3, 1); !errors.Is(err, devices.ErrInvalidState) { // two state machines left
		t.Errorf("3 state machines: %v", err)
	}
	if _, err := b.Claim(1, 7); !errors.Is(err, devices.ErrInvalidState) { // six slots left
		t.Errorf("7 slots: %v", err)
	}
	// the failed claims left the block as it was: one state machine and six slots still go
	if c, err := b.Claim(1, 6); err != nil || c != (Claim{SMs: 0b100, Offset: 26, Len: 6}) {
		t.Errorf("claim after failures %+v, %v", c, err)
	}
	for _, n := range [][2]int{{0, 1}, {5, 1}, {1, 0}, {1, 33}} {
		if _, err := b.Claim(n[0], n[1]); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("claim %v: %v", n, err)
		}
	}
}

// Slots are found as a run: a released hole is used by a claim that fits it and skipped by one that does not.
func TestInstructionRangeIsTheLowestFreeRun(t *testing.T) {
	var b Block
	b.Claim(1, 6) // slots 0-5
	mid, _ := b.Claim(1, 6)
	b.Claim(1, 6) // 12-17
	if err := b.Release(mid); err != nil {
		t.Fatal(err)
	}
	if e, err := b.Claim(1, 7); err != nil || e.Offset != 18 { // the hole at 6 is six long
		t.Errorf("7 slots: %+v, %v", e, err)
	}
	if e, err := b.Claim(1, 6); err != nil || e.Offset != 6 {
		t.Errorf("6 slots: %+v, %v", e, err)
	}
}

func TestReleaseOfAnUnclaimedOrInvalidClaimFails(t *testing.T) {
	var b Block
	c, _ := b.Claim(2, 4)
	if err := b.Release(c); err != nil {
		t.Fatal(err)
	}
	if err := b.Release(c); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("double release: %v", err)
	}
	if err := b.Release(Claim{}); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("empty claim: %v", err)
	}
	if err := b.Release(Claim{SMs: 1, Offset: 30, Len: 5}); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("a range past the end: %v", err)
	}
	if got, err := b.Claim(4, 32); err != nil || got.SMs != 0xF {
		t.Errorf("after releasing everything: %+v %v", got, err)
	}
}

func TestSetPindirsInstruction(t *testing.T) {
	for _, c := range []struct{ v, want uint16 }{{0, 0xE080}, {1, 0xE081}, {0x1F, 0xE09F}, {0xFF, 0xE09F}} {
		if got := setPindirsInstr(c.v); got != c.want {
			t.Errorf("set pindirs %#x = %#04x, want %#04x", c.v, got, c.want)
		}
	}
}
