package tx

import (
	"bytes"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/crsf"
)

func frameBytes(n int, buf *[crsf.MaxFrameSize]byte) []byte { return append([]byte(nil), buf[:n]...) }

func cat(parts ...[]byte) []byte { return bytes.Join(parts, nil) }

func TestEchoFilterDropsOurEchoAndKeepsAPeersBytes(t *testing.T) {
	var buf [crsf.MaxFrameSize]byte
	rc := frameBytes(crsf.EncodeChannelsTo(&buf, byte(crsf.AddrTransmitter), &crsf.Channels{}), &buf)
	ping := frameBytes(crsf.EncodeFrameTo(&buf, byte(crsf.AddrTransmitter), crsf.TypePingDevices, []byte{byte(crsf.AddrTransmitter), byte(crsf.AddrRemoteControl)}), &buf)
	reply := crsf.EncodeLinkStats(&crsf.LinkStatistics{UplinkRSSI1: -50, UplinkQuality: 100})
	var rb [crsf.MaxFrameSize]byte
	n, _ := reply.Marshal(rb[:]) // starts 0xC8
	replyB := append([]byte(nil), rb[:n]...)
	// A module frame that starts with our frame's first byte (0xEE) and length.
	eeReply := frameBytes(crsf.EncodeFrameTo(&buf, byte(crsf.AddrTransmitter), 0x08, []byte{1, 2, 3, 4, 5, 6, 7, 8}), &buf)

	tests := []struct {
		name    string
		written [][]byte
		chunks  [][]byte
		want    []byte
	}{
		{"echo then reply", [][]byte{rc}, [][]byte{cat(rc, replyB)}, replyB},
		{"echo split across reads", [][]byte{rc}, [][]byte{rc[:3], rc[3:10], cat(rc[10:], replyB[:4]), replyB[4:]}, replyB},
		{"echo truncated", [][]byte{rc}, [][]byte{cat(rc[:10], replyB)}, replyB},
		{"echo missing (full-duplex wiring)", [][]byte{rc}, [][]byte{replyB}, replyB},
		{"reply resembling echo start is kept", [][]byte{rc}, [][]byte{eeReply}, eeReply},
		{"two writes chained", [][]byte{ping, rc}, [][]byte{cat(ping, rc[:5]), cat(rc[5:], replyB)}, replyB},
		{"no write: all passes", nil, [][]byte{replyB}, replyB},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var e EchoFilter
			for _, w := range tt.written {
				e.Expect(w)
			}
			var got []byte
			out := make([]byte, 0, 512)
			for _, c := range tt.chunks {
				got = append(got, e.Filter(out[:0], c)...)
			}
			if !bytes.Equal(got, tt.want) {
				t.Fatalf("got  % x\nwant % x", got, tt.want)
			}
		})
	}
}

func TestEchoFilterOverflowForgetsOldest(t *testing.T) {
	var e EchoFilter
	big := bytes.Repeat([]byte{0xAA}, crsf.MaxFrameSize)
	e.Expect(big)
	e.Expect(big)
	e.Expect([]byte{1, 2, 3}) // no room: older echo dropped
	if e.Pending() != 3 {
		t.Fatalf("pending %d", e.Pending())
	}
	if got := e.Filter(nil, []byte{1, 2, 3, 9}); !bytes.Equal(got, []byte{9}) {
		t.Fatalf("got % x", got)
	}
}

// Dropped counts the bytes taken for echo and gives back the ones handed back
// to the parser, so a loopback tool can report how much of the line was echo.
func TestEchoFilterCountsWhatItDropped(t *testing.T) {
	var buf [crsf.MaxFrameSize]byte
	rc := frameBytes(crsf.EncodeChannelsTo(&buf, byte(crsf.AddrTransmitter), &crsf.Channels{}), &buf)
	var e EchoFilter
	e.Expect(rc)
	out := make([]byte, 0, 2*len(rc)+EchoReplay)
	e.Filter(out, rc)
	if e.Dropped() != uint32(len(rc)) {
		t.Fatalf("dropped %d, want %d", e.Dropped(), len(rc))
	}
	// A peer frame that begins like ours: the matched prefix is not echo.
	e.Expect(rc)
	before := e.Dropped()
	got := e.Filter(out[:0], []byte{rc[0], rc[1], 0x00})
	if !bytes.Equal(got, []byte{rc[0], rc[1], 0x00}) || e.Dropped() != before {
		t.Fatalf("got % x, dropped %d (was %d): the prefix must be handed back and uncounted", got, e.Dropped(), before)
	}
}
