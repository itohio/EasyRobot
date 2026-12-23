package gdma

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// TinyGo's I2S drives channel 0 whether or not the program uses it: Chip must never hand it out.
func TestChipNeverHandsOutTheI2SChannel(t *testing.T) {
	a := Chip // a copy: the test must not claim from the real one
	var got []Channel
	for i := 0; i <= Channels; i++ { // bounded: a broken Claim must fail the test, not hang it
		c, err := a.Claim()
		if err != nil {
			if !errors.Is(err, devices.ErrInvalidState) {
				t.Fatalf("exhausted: %v, want ErrInvalidState", err)
			}
			break
		}
		got = append(got, c)
	}
	want := []Channel{1, 2, 3, 4}
	if len(got) != len(want) {
		t.Fatalf("claimed %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("claimed %v, want %v (lowest free first, never %d)", got, want, TinyGoI2S)
		}
	}
	if !Chip.Claimed(TinyGoI2S) || Chip.Free() != Channels-1 {
		t.Errorf("Chip: claimed(0)=%v free=%d, want true and %d", Chip.Claimed(TinyGoI2S), Chip.Free(), Channels-1)
	}
}

func TestAllocatorClaimReleaseReserve(t *testing.T) {
	var a Allocator // all free
	if c, err := a.Claim(); err != nil || c != 0 {
		t.Fatalf("first claim on a fresh allocator: %d, %v, want 0", c, err)
	}
	if err := a.Reserve(3); err != nil || !a.Claimed(3) {
		t.Fatalf("Reserve(3): %v claimed=%v", err, a.Claimed(3))
	}
	if err := a.Reserve(3); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("Reserve of a claimed channel: %v, want ErrInvalidState", err)
	}
	if err := a.Reserve(Channels); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("Reserve(%d): %v, want ErrInvalidValue", Channels, err)
	}
	if c, _ := a.Claim(); c != 1 {
		t.Errorf("claim after 0 and a reserved 3: %d, want 1", c)
	}
	if c, _ := a.Claim(); c != 2 {
		t.Errorf("next claim: %d, want 2 (3 is reserved)", c)
	}
	if c, _ := a.Claim(); c != 4 {
		t.Errorf("next claim: %d, want 4, skipping the reserved 3", c)
	}
	if a.Free() != 0 {
		t.Errorf("Free %d, want 0", a.Free())
	}
	if err := a.Release(3); err != nil || a.Claimed(3) || a.Free() != 1 {
		t.Errorf("Release(3): %v claimed=%v free=%d", err, a.Claimed(3), a.Free())
	}
	if err := a.Release(3); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("second Release: %v, want ErrInvalidState", err)
	}
	if err := a.Release(None); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("Release(None): %v, want ErrInvalidValue", err)
	}
	if a.Claimed(None) {
		t.Error("None reported claimed")
	}
	if c, _ := a.Claim(); c != 3 {
		t.Errorf("claim after release: %d, want 3", c)
	}
	if c, err := a.Claim(); err == nil || c != None {
		t.Errorf("claim with none free: %d, %v, want None and an error", c, err)
	}
}

// A channel view comes only from a claim: two devices that took the same channel number with no Claim would drive one channel and nobody would know.
func TestRXViewNeedsAClaim(t *testing.T) {
	a := Chip
	if err := a.checkRX(3); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("view of an unclaimed channel: %v, want ErrInvalidState", err)
	}
	c, _ := a.Claim()
	if err := a.checkRX(c); err != nil {
		t.Errorf("view of the claimed channel %d: %v, want nil", c, err)
	}
	if err := a.Release(c); err != nil {
		t.Fatal(err)
	}
	if err := a.checkRX(c); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("view after Release: %v, want ErrInvalidState", err)
	}
	for _, bad := range []Channel{TinyGoI2S, Channels, None} {
		if err := a.checkRX(bad); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("view of channel %d: %v, want ErrInvalidValue", bad, err)
		}
	}
}

// Channel 0 is claimed from the start and stays so: releasing it would let Claim hand out TinyGo's I2S channel.
func TestTinyGoI2SChannelCannotBeReleased(t *testing.T) {
	a := Chip
	if err := a.Release(TinyGoI2S); !errors.Is(err, devices.ErrInvalidValue) {
		t.Fatalf("Release(%d): %v, want ErrInvalidValue", TinyGoI2S, err)
	}
	if !a.Claimed(TinyGoI2S) {
		t.Error("channel 0 is free after a refused Release")
	}
	for i := 0; i < Channels; i++ {
		if c, err := a.Claim(); err == nil && c == TinyGoI2S {
			t.Fatal("Claim returned channel 0")
		}
	}
}
