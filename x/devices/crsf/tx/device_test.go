package tx

import (
	"bytes"
	"context"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices/crsf"
)

func marshalFrame(t *testing.T, f *crsf.Frame) []byte {
	t.Helper()
	var buf [crsf.MaxFrameSize]byte
	n, err := f.Marshal(buf[:])
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	return append([]byte(nil), buf[:n]...)
}

// The 0x1C and 0x1D link statistics frames have their own decoders (DecodeLinkStatsRX, DecodeLinkStatsTX) and a layout
// unlike the 0x14 frame's; the Device decodes only 0x14 into LinkStats and gives every other frame to OnFrame.
func TestLinkStatsRXAndTXFramesReachOnFrameNotTheLinkStatsHandler(t *testing.T) {
	rx := crsf.EncodeLinkStatsRX(&crsf.LinkStatsRX{RSSIDB: -90, RSSIPercent: 55, LinkQuality: 87, SNR: 4, RFPower: 3})
	tx := crsf.EncodeLinkStatsTX(&crsf.LinkStatsTX{RSSIDB: -80, RSSIPercent: 60, LinkQuality: 99, SNR: 5, RFPower: 2, FPS: 500})
	stream := bytes.Join([][]byte{
		marshalFrame(t, crsf.EncodeLinkStats(&crsf.LinkStatistics{UplinkRSSI1: -61, UplinkQuality: 100, UplinkSNR: 9})),
		marshalFrame(t, rx),
		marshalFrame(t, tx),
	}, nil)

	type seen struct {
		typ     crsf.Type
		payload []byte
	}
	frames := make(chan seen, 4)
	stats := make(chan crsf.LinkStatistics, 4)
	d := New(context.Background(), bytes.NewReader(stream), nil)
	defer d.Close()
	d.OnFrame(func(f *crsf.Frame) { frames <- seen{f.Type, append([]byte(nil), f.Payload...)} }) // Payload aliases the decoder
	d.OnLinkStats(func(s *crsf.LinkStatistics) { stats <- *s })
	d.Start()

	wait := func() seen {
		select {
		case s := <-frames:
			return s
		case <-time.After(5 * time.Second): // guard only
			t.Fatal("timed out waiting for a frame in OnFrame")
			panic("unreachable")
		}
	}
	for _, want := range []*crsf.Frame{rx, tx} {
		got := wait()
		if got.typ != want.Type || !bytes.Equal(got.payload, want.Payload) {
			t.Errorf("OnFrame got type %#x payload %v, want type %#x payload %v", got.typ, got.payload, want.Type, want.Payload)
		}
	}
	select {
	case s := <-stats:
		if s.UplinkRSSI1 != -61 || s.UplinkQuality != 100 {
			t.Errorf("OnLinkStats got %+v, want the 0x14 frame's values", s)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for OnLinkStats")
	}
	select {
	case s := <-stats:
		t.Errorf("OnLinkStats got a second call %+v; the 0x1C and 0x1D frames are not 0x14 frames", s)
	case <-time.After(50 * time.Millisecond):
	}
	if got := d.LinkStats(); got.UplinkRSSI1 != -61 || got.UplinkQuality != 100 {
		t.Errorf("LinkStats() = %+v changed by a 0x1C or 0x1D frame", got)
	}
}
