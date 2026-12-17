package main

import (
	"testing"

	types "github.com/itohio/EasyRobot/types/control"
)

func TestTimedCommandBuildsATimedTarget(t *testing.T) {
	got, err := timedTarget([]string{"1500", "cosine", "90", "45.5", "0"})
	if err != nil {
		t.Fatal(err)
	}
	if got.Mode != types.ManipulatorMode_MANIPULATOR_MODE_TIMED || got.DurationMs != 1500 || got.Curve != types.EaseCurve_EASE_CURVE_COSINE ||
		len(got.JointAngles) != 3 || got.JointAngles[1] != 45.5 {
		t.Errorf("target = %v", got)
	}
}

// A dash names no curve: the arm's default, MinimumJerk, applies.
func TestTimedCommandWithADashUsesTheDefaultCurve(t *testing.T) {
	got, err := timedTarget([]string{"1000", "-", "10"})
	if err != nil || got.Curve != types.EaseCurve_EASE_CURVE_MINIMUM_JERK {
		t.Errorf("target = %v, %v, want MinimumJerk", got, err)
	}
}

func TestTimedCommandRefusesBadInput(t *testing.T) {
	for name, args := range map[string][]string{
		"no angles":         {"1000", "linear"},
		"too many angles":   {"1000", "linear", "1", "2", "3", "4"},
		"zero duration":     {"0", "linear", "1"},
		"bad duration":      {"soon", "linear", "1"},
		"negative":          {"-5", "linear", "1"},
		"unknown curve":     {"1000", "wobble", "1"},
		"bad angle":         {"1000", "linear", "x"},
		"too few arguments": {"1000"},
	} {
		if got, err := timedTarget(args); err == nil {
			t.Errorf("%s: accepted, got %v", name, got)
		}
	}
}
