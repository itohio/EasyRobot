package servo

import (
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
)

type fakeChannel struct{ us []uint32 }

func (c *fakeChannel) Set(float32) error { return nil }
func (c *fakeChannel) SetMicroseconds(us uint32) error {
	c.us = append(c.us, us)
	return nil
}
func (c *fakeChannel) Stop() error { return nil }

var _ devices.PWM = (*fakeChannel)(nil)

func newArray(motors ...Motor) (*ServoArray, []*fakeChannel) {
	a := &ServoArray{motors: motors, channels: make([]devices.PWM, len(motors))}
	chs := make([]*fakeChannel, len(motors))
	for i := range chs {
		chs[i] = &fakeChannel{}
		a.channels[i] = chs[i]
	}
	return a, chs
}

// Stop moves every servo to its default angle; it used to lock the array and then call Set, which locks it again.
func TestStopDrivesDefaultPositions(t *testing.T) {
	a, chs := newArray(NewMotorConfig(), NewMotorConfig(WithMicroseconds(1000, 2000, 1250, 90)))
	done := make(chan error, 1)
	go func() { done <- a.Stop() }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Stop did not return: it locks the array and then calls Set, which locks it again")
	}
	if got := chs[0].us; len(got) != 1 || got[0] != 1500 {
		t.Errorf("motor 0 got %v us, want [1500]", got)
	}
	if got := chs[1].us; len(got) != 1 || got[0] != 1250 {
		t.Errorf("motor 1 got %v us, want [1250]", got)
	}
}

func TestAngleMicrosecondsMapping(t *testing.T) {
	m := NewMotorConfig(WithMicroseconds(1000, 2000, 1500, 90))
	for _, c := range []struct{ angle, us float32 }{{0, 1000}, {45, 1500}, {90, 2000}, {-10, 1000}, {400, 2000}} {
		if got := m.AngleToMicroseconds(c.angle); got != c.us {
			t.Errorf("AngleToMicroseconds(%v) = %v, want %v", c.angle, got, c.us)
		}
	}
	if got := m.MicrosecondsToAngle(1750); got != 67.5 {
		t.Errorf("MicrosecondsToAngle(1750) = %v, want 67.5", got)
	}
	if m.Default != 45 {
		t.Errorf("Default = %v, want 45", m.Default)
	}
}
