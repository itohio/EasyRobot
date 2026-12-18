package arm

import (
	"errors"
	"fmt"
	"testing"

	types "github.com/itohio/EasyRobot/types/control"
	"github.com/itohio/EasyRobot/x/devices/servo"
	"github.com/itohio/EasyRobot/x/devices/xiao"
)

// gaitTable is a board with MaxServos+1 pads, so the arm's own limit is what the tests reach: a XIAO has eleven.
func gaitTable() xiao.PadMap {
	table := make(xiao.PadMap, MaxServos+1)
	for i := range table {
		table[i] = xiao.Pad{Name: fmt.Sprintf("P%d", i), Pin: uint32(100 + i)}
	}
	return table
}

// opener is an Opener that records the motors it was asked to open and can refuse them.
type opener struct {
	out    out
	opened [][]servo.Motor
	err    error
}

func (o *opener) open(motors []servo.Motor) (Output, error) {
	o.opened = append(o.opened, append([]servo.Motor(nil), motors...))
	if o.err != nil {
		return nil, o.err
	}
	return &o.out, nil
}

func configOn(table xiao.PadMap, n int) *types.ManipulatorConfig {
	c := &types.ManipulatorConfig{}
	for i := 0; i < n; i++ {
		c.Motors = append(c.Motors, motorConfig(table[i].Name))
	}
	return c
}

func armOn(t *testing.T, table xiao.PadMap) (*Arm, *opener) {
	t.Helper()
	o := &opener{}
	a, err := New(table, o.open, []servo.Motor{servo.NewMotorConfig(servo.WithPin(table[0].Pin))})
	if err != nil {
		t.Fatal(err)
	}
	return a, o
}

// The servo count comes from the config: an arm started with one servo takes a config of six, opens the outputs on the six
// pads and then takes targets of six angles.
func TestTheServoCountComesFromTheConfig(t *testing.T) {
	table := gaitTable()
	a, o := armOn(t, table)
	if err := a.Config(configOn(table, 6)); err != nil {
		t.Fatal(err)
	}
	if a.Servos() != 6 {
		t.Fatalf("Servos = %d, want 6", a.Servos())
	}
	last := o.opened[len(o.opened)-1]
	if len(last) != 6 {
		t.Fatalf("outputs opened for %d motors, want 6", len(last))
	}
	for i, m := range last {
		if m.Pin != table[i].Pin {
			t.Errorf("motor %d opened on pin %d, want %d", i, m.Pin, table[i].Pin)
		}
	}
	if err := a.Target(&types.ManipulatorTarget{JointAngles: []float32{1, 2, 3, 4, 5, 6}}); err != nil {
		t.Fatalf("a target of six angles for six servos: %v", err)
	}
	if err := a.Target(&types.ManipulatorTarget{JointAngles: []float32{1, 2, 3}}); !errors.Is(err, ErrCount) {
		t.Fatalf("a target of three angles for six servos: %v, want %v", err, ErrCount)
	}
}

// MaxServos is the most a config may name; one more, none, or two on one pad is refused with its own error and nothing changes.
func TestAConfigOutsideTheLimitsIsRefusedWithANamedError(t *testing.T) {
	table := gaitTable()
	a, o := armOn(t, table)
	if err := a.Config(configOn(table, MaxServos)); err != nil {
		t.Fatalf("%d servos: %v", MaxServos, err)
	}
	if a.Servos() != MaxServos {
		t.Fatalf("Servos = %d, want %d", a.Servos(), MaxServos)
	}
	opened := len(o.opened)

	cases := []struct {
		name string
		cfg  *types.ManipulatorConfig
		want error
	}{
		{"one more than the maximum", configOn(table, MaxServos+1), ErrTooManyServos},
		{"no motors", &types.ManipulatorConfig{}, ErrNoServos},
		{"two servos on one pad", func() *types.ManipulatorConfig {
			c := configOn(table, 3)
			c.Motors[2].Pad = c.Motors[0].Pad
			return c
		}(), ErrDuplicatePad},
	}
	for _, c := range cases {
		if err := a.Config(c.cfg); !errors.Is(err, c.want) {
			t.Errorf("%s: %v, want %v", c.name, err, c.want)
		}
	}
	if a.Servos() != MaxServos || len(o.opened) != opened {
		t.Errorf("a refused config changed the arm: %d servos, %d opens (was %d)", a.Servos(), len(o.opened), opened)
	}
}

// A pad that has no PWM output: the outputs cannot be opened, the config is refused with ErrNoPWM, and the arm keeps its servos.
func TestAPadWithoutPWMRefusesTheConfig(t *testing.T) {
	table := gaitTable()
	a, o := armOn(t, table)
	o.err = errors.New("pin 102 does not support PWM")
	err := a.Config(configOn(table, 4))
	if !errors.Is(err, ErrNoPWM) {
		t.Fatalf("Config = %v, want %v", err, ErrNoPWM)
	}
	if a.Servos() != 1 {
		t.Fatalf("a refused config left %d servos, want the 1 it had", a.Servos())
	}
}

// A pad name the board does not have is refused too.
func TestAPadTheBoardLacksRefusesTheConfig(t *testing.T) {
	table := gaitTable()
	a, _ := armOn(t, table)
	c := configOn(table, 2)
	c.Motors[1].Pad = "D99"
	if err := a.Config(c); !errors.Is(err, xiao.ErrUnknownPad) {
		t.Fatalf("Config = %v, want %v", err, xiao.ErrUnknownPad)
	}
}
