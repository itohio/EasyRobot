package timed

import (
	"testing"

	"google.golang.org/protobuf/proto"

	types "github.com/itohio/EasyRobot/types/control"
)

// oldTarget is a ManipulatorTarget as an older host encodes it: field 1 (joint_angles) only, packed floats 10, 20 and 30.
// The bytes are written out by hand, so they do not move when the schema grows.
var oldTarget = []byte{0x0a, 0x0c, 0x00, 0x00, 0x20, 0x41, 0x00, 0x00, 0xa0, 0x41, 0x00, 0x00, 0xf0, 0x41}

// A host that knows nothing of the new fields keeps working: its target decodes as TRACK with no duration.
func TestOldHostTargetDecodesAsTrack(t *testing.T) {
	var got types.ManipulatorTarget
	if err := proto.Unmarshal(oldTarget, &got); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if got.Mode != types.ManipulatorMode_MANIPULATOR_MODE_TRACK || got.DurationMs != 0 {
		t.Errorf("old target decoded as mode %v, duration %d ms; want TRACK and 0", got.Mode, got.DurationMs)
	}
	if len(got.JointAngles) != 3 || got.JointAngles[0] != 10 || got.JointAngles[2] != 30 {
		t.Errorf("old target joint angles = %v, want [10 20 30]", got.JointAngles)
	}
}

// A TIMED target survives the wire with its duration and curve.
func TestTimedTargetRoundTrips(t *testing.T) {
	want := &types.ManipulatorTarget{
		JointAngles: []float32{90, 45, 0},
		Mode:        types.ManipulatorMode_MANIPULATOR_MODE_TIMED,
		DurationMs:  1500,
		Curve:       types.EaseCurve_EASE_CURVE_COSINE,
	}
	b, err := proto.Marshal(want)
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	var got types.ManipulatorTarget
	if err := proto.Unmarshal(b, &got); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if !proto.Equal(want, &got) || got.Mode != want.Mode || got.DurationMs != 1500 || got.Curve != want.Curve {
		t.Errorf("round trip: got %v, want %v", &got, want)
	}
}

// With no curve named a TIMED target gets MinimumJerk: the enum's zero value.
func TestAbsentCurveIsMinimumJerk(t *testing.T) {
	var got types.ManipulatorTarget
	if got.Curve != types.EaseCurve_EASE_CURVE_MINIMUM_JERK {
		t.Errorf("zero curve = %v, want MINIMUM_JERK", got.Curve)
	}
}
