package link

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/hex"
	"strings"
	"testing"

	"github.com/itohio/dndm"
	"github.com/itohio/dndm/codec"
	coretypes "github.com/itohio/dndm/types/core"
	"google.golang.org/protobuf/encoding/protowire"

	types "github.com/itohio/EasyRobot/types/control"
)

const (
	// goldenPath is the example route's path. The firmware uses armPath; the example shows the planar mode's.
	goldenPath = "easyrobot.manipulator.planar"
	// goldenTimestamp is both the frame header's timestamp and the state's own.
	goldenTimestamp = 1234567890
	// realTimestampSize is the size of the header's timestamp field in a frame the arm really sends: a 1-byte tag and
	// time.Now().UnixNano() as a 9-byte varint.
	realTimestampSize = 1 + 9
	// goldenTimestampSize is the same field in the golden frame: a 1-byte tag and goldenTimestamp as a 5-byte varint.
	goldenTimestampSize = 1 + 5
)

// goldenSections is the arm's state frame, section by section, as the wire carries it.
var goldenSections = []struct{ name, hex string }{
	{"preamble: magic 0xFADABEDA", "fadabeda"},
	{"preamble: body length 111 = 4 + 69 + 4 + 34", "0000006f"},
	{"preamble: header length 69", "00000045"},
	{"header: timestamp (field 2) = 1234567890", "10d285d8cc04"},
	{"header: type (field 3) = MESSAGE", "1801"},
	{"header: route (field 6), 59 bytes", "323b"},
	{"route: types.control.ManipulatorState@easyrobot.manipulator.planar",
		hex.EncodeToString([]byte("types.control.ManipulatorState@easyrobot.manipulator.planar"))},
	{"message length 34", "00000022"},
	{"message: joint_angles (field 1) = 10, 20, 30", "0a0c000020410000a0410000f041"},
	{"message: joint_velocities (field 2) = 0, 0, 0", "120c000000000000000000000000"},
	{"message: timestamp (field 3) = 1234567890", "18d285d8cc04"},
}

func goldenFrame(t *testing.T) []byte {
	t.Helper()
	var s strings.Builder
	for _, sec := range goldenSections {
		s.WriteString(sec.hex)
	}
	b, err := hex.DecodeString(s.String())
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func goldenState() *types.ManipulatorState {
	return &types.ManipulatorState{JointAngles: []float32{10, 20, 30}, JointVelocities: []float32{0, 0, 0}, Timestamp: goldenTimestamp}
}

// The arm's state frame, byte by byte: the encoder the arm sends through, with the header fixed. Frames the arm really
// sends carry time.Now() in the header's timestamp, a 9-byte varint, so they are 123 bytes and differ on every send; the
// golden fixes that timestamp to 1234567890 for a stable 119-byte example. TestTheArmSendsTheGoldenFrame checks the
// real frames against it.
func TestManipulatorStateGoldenFrame(t *testing.T) {
	route, err := dndm.NewRoute(goldenPath, &types.ManipulatorState{})
	if err != nil {
		t.Fatal(err)
	}
	hdr := &coretypes.Header{Timestamp: goldenTimestamp, Type: coretypes.Type_MESSAGE, Route: route.ID()}
	got, err := codec.AppendMessageTo(nil, hdr, goldenState())
	if err != nil {
		t.Fatal(err)
	}
	want := goldenFrame(t)
	if len(want) != 119 {
		t.Fatalf("golden frame is %d bytes, want 119", len(want))
	}
	if !bytes.Equal(got, want) {
		t.Errorf("state frame differs from the golden:\n got %x\nwant %x", got, want)
	}
}

// timestampFieldSize is the size of the header's timestamp field in frame: its tag and its varint.
func timestampFieldSize(t *testing.T, frame []byte) int {
	t.Helper()
	headerLen := int(binary.BigEndian.Uint32(frame[8:12]))
	for rest := frame[12 : 12+headerLen]; len(rest) > 0; {
		num, _, n := protowire.ConsumeField(rest)
		if n < 0 {
			t.Fatalf("frame header does not parse: %v", protowire.ParseError(n))
		}
		if num == timestampField {
			return n
		}
		rest = rest[n:]
	}
	t.Fatal("frame header has no timestamp")
	return 0
}

// The state the arm sends through link.Open is the golden frame, except for the header's timestamp: there it is
// time.Now(), 9 bytes instead of 5, so the frame is 123 bytes and its body and header lengths are each 4 more.
func TestTheArmSendsTheGoldenFrame(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	hostRW, devRW := newSerialLine()
	t.Cleanup(func() {
		hostRW.Close()
		devRW.Close()
	})
	tp := &tap{ReadWriter: devRW}
	// The edge arm registers its routes without waiting, so it comes first and the host after it (see connect).
	a, err := Open(tp, "easyrobot.manipulator", goldenPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { a.Node.Close() })
	h, err := newHostAt(ctx, hostRW, goldenPath)
	if err != nil {
		t.Fatalf("host: %v", err)
	}
	t.Cleanup(func() { h.router.Close() })

	before := sendUntilLinked(t, tp, armEnd{send: a.State.Send}, goldenState())
	waitUntil(t, "the state frame's write", func() bool { return tp.count() > before })
	real, golden := tp.from(before)[0], goldenFrame(t)

	const grow = realTimestampSize - goldenTimestampSize
	if len(real) != len(golden)+grow {
		t.Fatalf("real frame is %d bytes, want %d (the golden's %d with a %d-byte timestamp field):\n%x", len(real), len(golden)+grow, len(golden), realTimestampSize, real)
	}
	if n := timestampFieldSize(t, real); n != realTimestampSize {
		t.Errorf("real header timestamp field is %d bytes, want %d", n, realTimestampSize)
	}
	if !bytes.Equal(real[:4], golden[:4]) {
		t.Errorf("magic: got %x, want %x", real[:4], golden[:4])
	}
	for _, f := range []struct {
		name string
		off  int
	}{{"body length", 4}, {"header length", 8}} {
		r, g := binary.BigEndian.Uint32(real[f.off:]), binary.BigEndian.Uint32(golden[f.off:])
		if r != g+grow {
			t.Errorf("%s: got %d, want the golden's %d + %d", f.name, r, g, grow)
		}
	}
	if got, want := withoutTimestamp(t, real), withoutTimestamp(t, golden); !bytes.Equal(got, want) {
		t.Errorf("real frame without its header timestamp differs from the golden's:\n got %x\nwant %x", got, want)
	}
}
