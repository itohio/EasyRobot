package frame

import (
	"encoding/hex"
	"reflect"
	"strings"
	"testing"
)

// goldenLabels is the doc's detection record (frame_seq 7, 320×240, times
// 1..4 µs, class 63 score 0x8000 box (−1, 2)–(300, 200)) with label set 1:
// the header's word at offset 14 and the CRC differ from the doc's vector,
// every other byte is the same.
const goldenLabels = "45524944 07000000 0100 4001 f000 0100 01000000 02000000 03000000 04000000" +
	" 3f00 0080 ffff 0200 2c01 c800 c856bad1"

func labelRecord() Detections {
	return Detections{Seq: 7, Width: 320, Height: 240, LabelSet: LabelsCOCO90,
		Times: StageTimes{Capture: 1, Letterbox: 2, Detect: 3, Send: 4},
		Dets:  []Detection{{Class: 63, Score: 0x8000, X0: -1, Y0: 2, X1: 300, Y1: 200}}}
}

// The label set is the header's word that was reserved: set, it is on the
// wire and read back; the bytes are the independently computed golden.
func TestLabelSetOnTheWire(t *testing.T) {
	want, err := hex.DecodeString(strings.ReplaceAll(goldenLabels, " ", ""))
	if err != nil {
		t.Fatal(err)
	}
	d := labelRecord()
	got := AppendDetections(nil, &d)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("record bytes\n got %x\nwant %x", got, want)
	}
	back, n, err := ParseDetections(got)
	if err != nil || n != len(got) {
		t.Fatalf("parse: %v (%d of %d bytes)", err, n, len(got))
	}
	if !reflect.DeepEqual(back, d) {
		t.Errorf("parsed %+v, want %+v", back, d)
	}
}

// A record that says nothing about labels (the zero value, what YOLO and
// every earlier capture hold) is the COCO 80 set, and its header word is 0.
func TestLabelSetZeroIsCOCO80(t *testing.T) {
	d := labelRecord()
	d.LabelSet = 0
	b := AppendDetections(nil, &d)
	if b[14] != 0 || b[15] != 0 {
		t.Errorf("header word at 14 is %x %x, want 0 0", b[14], b[15])
	}
	back, _, err := ParseDetections(b)
	if err != nil || back.LabelSet != LabelsCOCO80 {
		t.Errorf("parsed label set %d, err %v; want %d", back.LabelSet, err, LabelsCOCO80)
	}
}
