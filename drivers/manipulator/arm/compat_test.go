package arm

import (
	"encoding/hex"
	"testing"
	"time"

	"google.golang.org/protobuf/proto"

	types "github.com/itohio/EasyRobot/types/control"
)

// A host written before the modes existed sends targets with only joint_angles and configs with only the original fields.
// Their wire bytes are fixed: these are the bytes the messages had at f6077097, before DIRECT, and they must stay the
// same. The state is what the arm sends back.
const (
	goldenTarget = "0a0c000034420000b44200000743"
	goldenConfig = "0a1d150000fa431d00401c45250080bb442d00003443350000b4423a024438"
	goldenState  = "0a0c000020410000a0410000f041120c0000803f0000004000004040182a"
)

func marshal(t *testing.T, m proto.Message) string {
	t.Helper()
	b, err := proto.MarshalOptions{Deterministic: true}.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return hex.EncodeToString(b)
}

// Messages that use none of the newer fields marshal to the bytes they always did.
func TestOldMessagesKeepTheirBytes(t *testing.T) {
	cases := []struct {
		name string
		got  proto.Message
		want string
	}{
		{"target", &types.ManipulatorTarget{JointAngles: []float32{45, 90, 135}}, goldenTarget},
		{"config", &types.ManipulatorConfig{Motors: []*types.ServoMotorConfig{{Pad: "D8", MinUs: 500, MaxUs: 2500, DefaultUs: 1500, MaxAngle: 180, DefaultAngle: 90}}}, goldenConfig},
		{"state", &types.ManipulatorState{JointAngles: []float32{10, 20, 30}, JointVelocities: []float32{1, 2, 3}, Timestamp: 42}, goldenState},
	}
	for _, c := range cases {
		if got := marshal(t, c.got); got != c.want {
			t.Errorf("%s: %s, want %s", c.name, got, c.want)
		}
	}
}

// An old host's bytes are a TRACK target: they decode with no mode, and the arm takes them as TRACK and moves the joints.
func TestAnOldTargetIsATrackTarget(t *testing.T) {
	raw, err := hex.DecodeString(goldenTarget)
	if err != nil {
		t.Fatal(err)
	}
	var target types.ManipulatorTarget
	if err := proto.Unmarshal(raw, &target); err != nil {
		t.Fatal(err)
	}
	if target.Mode != types.ManipulatorMode_MANIPULATOR_MODE_TRACK || target.DurationMs != 0 {
		t.Fatalf("an old target decodes with mode %v and duration %d, want TRACK and 0", target.Mode, target.DurationMs)
	}
	a, o := configured(t)
	if err := a.Target(&target); err != nil {
		t.Fatal(err)
	}
	if _, err := a.Track(100 * time.Millisecond); err != nil {
		t.Fatal(err)
	}
	if got := o.last()[0]; !(got < 90 && got >= 45) {
		t.Fatalf("the TRACK step left joint 0 at %v, want it moving from 90 toward 45", got)
	}
}
