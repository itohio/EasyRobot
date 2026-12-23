package crsf

import (
	"bytes"
	"io"
	"testing"
	"testing/iotest"
)

func rawFrame(tb testing.TB, f *Frame) []byte {
	tb.Helper()
	var b [MaxFrameSize]byte
	n, err := f.Marshal(b[:])
	if err != nil {
		tb.Fatal(err)
	}
	return append([]byte(nil), b[:n]...)
}

// testFrames returns six complete frames of different types.
func testFrames(tb testing.TB) [][]byte {
	tb.Helper()
	ch := &Channels{}
	ch.Ch[0], ch.Ch[2] = 992, 172
	cmd := EncodeParamEntry(&ParamEntry{Dest: AddrRemoteControl, Origin: AddrTransmitter, Index: 3, Name: "Bind", Type: ParamCommand, Value: []byte{0, 200, 0}})
	return [][]byte{
		rawFrame(tb, EncodeLinkStats(&LinkStatistics{UplinkRSSI1: -40, UplinkQuality: 100, UplinkPower: 3})),
		rawFrame(tb, EncodeTimingCorrection(&TimingCorrection{Dest: AddrRemoteControl, Origin: AddrTransmitter, UpdateInterval100ns: 40000, Offset100ns: 120})),
		rawFrame(tb, EncodeDeviceInfo(&DeviceInfo{Dest: AddrRemoteControl, Origin: AddrTransmitter, Name: "ELRS TX", SerialNumber: 0x454C5253, ParamCount: 4})),
		rawFrame(tb, EncodeChannels(ch)),
		rawFrame(tb, cmd),
		rawFrame(tb, EncodePing(AddrReceiver, AddrTransmitter)),
	}
}

func cat(parts ...[]byte) []byte { return bytes.Join(parts, nil) }

// collect feeds chunks to p and returns copies of every complete frame.
func collect(p *Parser, chunks ...[]byte) [][]byte {
	var out [][]byte
	for _, data := range chunks {
		for {
			n, ok := p.Feed(data)
			data = data[n:]
			if !ok {
				break
			}
			out = append(out, append([]byte(nil), p.Raw()...))
		}
	}
	return out
}

func split(stream []byte, size int) [][]byte {
	var chunks [][]byte
	for i := 0; i < len(stream); i += size {
		chunks = append(chunks, stream[i:min(i+size, len(stream))])
	}
	return chunks
}

func TestParserWholeAndSplit(t *testing.T) {
	frames := testFrames(t)
	stream := cat(frames...)
	for _, size := range []int{1, 2, 3, 7, 13, 64, len(stream)} {
		var p Parser
		got := collect(&p, split(stream, size)...)
		if len(got) != len(frames) {
			t.Fatalf("chunk %d: %d frames, want %d", size, len(got), len(frames))
		}
		for i := range frames {
			if !bytes.Equal(got[i], frames[i]) {
				t.Fatalf("chunk %d frame %d: % x, want % x", size, i, got[i], frames[i])
			}
		}
		if p.Dropped() != 0 || p.BadCRC() != 0 {
			t.Fatalf("clean stream: dropped %d, bad CRC %d", p.Dropped(), p.BadCRC())
		}
	}
}

func TestParserFrameView(t *testing.T) {
	frames := testFrames(t)
	var p Parser
	if _, ok := p.Feed(frames[1]); !ok {
		t.Fatal("no frame")
	}
	f := p.Frame()
	if f.Type != TypeTimingCorrect || len(f.Payload) != 11 || f.Dest() != AddrRemoteControl || f.Origin() != AddrTransmitter {
		t.Fatalf("frame %+v", f)
	}
}

func TestParserResync(t *testing.T) {
	frames := testFrames(t)
	corrupt := append([]byte(nil), frames[1]...)
	corrupt[len(corrupt)-2] ^= 0xFF // bad CRC
	truncated := frames[2][:9]      // cut short; the next frame's bytes follow
	tests := []struct {
		name        string
		stream      []byte
		want        [][]byte
		badCRC      bool
		dropAtLeast uint32
	}{
		{"leading garbage", cat([]byte{0x00, 0x13, 0x37, 0xFF}, frames[0]), frames[:1], false, 4},
		{"bad length", cat([]byte{0xC8, 0x00, 0xEE, 0x7F}, frames[0], frames[3]), [][]byte{frames[0], frames[3]}, false, 4},
		{"length too big", cat([]byte{0xEA, 63}, frames[4]), frames[4:5], false, 2},
		{"bad crc", cat(corrupt, frames[0]), frames[:1], true, 1},
		{"truncated then frames", cat(truncated, frames[3], frames[5]), [][]byte{frames[3], frames[5]}, true, 1},
		{"sync bytes inside garbage", cat([]byte{0xC8, 0x05, 0xEE, 0xEC, 0x02}, frames[0]), frames[:1], false, 1},
		{"frame hidden in a bad frame", cat([]byte{0xC8, 40}, frames[5], bytes.Repeat([]byte{0x11}, 30), frames[0]), [][]byte{frames[5], frames[0]}, true, 1},
	}
	for _, tt := range tests {
		for _, size := range []int{1, 5, len(tt.stream)} {
			var p Parser
			got := collect(&p, split(tt.stream, size)...)
			if len(got) != len(tt.want) {
				t.Fatalf("%s chunk %d: got %d frames %x, want %d", tt.name, size, len(got), got, len(tt.want))
			}
			for i := range got {
				if !bytes.Equal(got[i], tt.want[i]) {
					t.Fatalf("%s chunk %d frame %d: % x, want % x", tt.name, size, i, got[i], tt.want[i])
				}
			}
			if p.Dropped() < tt.dropAtLeast {
				t.Errorf("%s chunk %d: Dropped = %d, want >= %d", tt.name, size, p.Dropped(), tt.dropAtLeast)
			}
			if tt.badCRC && p.BadCRC() == 0 {
				t.Errorf("%s chunk %d: BadCRC = 0", tt.name, size)
			}
			if !tt.badCRC && p.BadCRC() != 0 {
				t.Errorf("%s chunk %d: BadCRC = %d, want 0", tt.name, size, p.BadCRC())
			}
		}
	}
}

func TestParserReset(t *testing.T) {
	frames := testFrames(t)
	var p Parser
	if n, ok := p.Feed(frames[0][:5]); ok || n != 5 {
		t.Fatalf("partial frame: n=%d ok=%v", n, ok)
	}
	p.Reset()
	if got := collect(&p, frames[1]); len(got) != 1 || !bytes.Equal(got[0], frames[1]) {
		t.Fatalf("after reset: %x", got)
	}
}

func FuzzParser(f *testing.F) {
	for _, fr := range testFrames(f) {
		f.Add(fr)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		var p Parser
		for {
			n, ok := p.Feed(data)
			data = data[n:]
			if !ok {
				break
			}
			fr := p.Raw()
			if len(fr) < MinFrameSize || len(fr) > MaxFrameSize || int(fr[1])+2 != len(fr) || CRC8(fr[2:len(fr)-1]) != fr[len(fr)-1] {
				t.Fatalf("invalid frame % x", fr)
			}
		}
	})
}

// dataAndEOF returns the last bytes together with io.EOF.
type dataAndEOF struct{ data []byte }

func (r *dataAndEOF) Read(b []byte) (int, error) {
	n := copy(b, r.data)
	r.data = r.data[n:]
	if len(r.data) == 0 {
		return n, io.EOF
	}
	return n, nil
}

func TestDecoderReadsFramesFromTrickledStream(t *testing.T) {
	frames := testFrames(t)
	stream := cat([]byte{0x00, 0xFF}, frames[0], []byte{0x37}, frames[3], frames[5])
	d := NewDecoder(iotest.OneByteReader(bytes.NewReader(stream)))
	for _, i := range []int{0, 3, 5} {
		f, err := d.ReadFrame()
		if err != nil {
			t.Fatalf("frame %d: %v", i, err)
		}
		if got := rawFrame(t, f); !bytes.Equal(got, frames[i]) {
			t.Fatalf("frame %d: % x, want % x", i, got, frames[i])
		}
	}
	if _, err := d.ReadFrame(); err != io.EOF {
		t.Fatalf("after last frame: %v, want io.EOF", err)
	}
}

func TestDecoderReturnsFrameDeliveredWithEOF(t *testing.T) {
	frames := testFrames(t)
	d := NewDecoder(&dataAndEOF{data: cat(frames[0], frames[5])})
	for _, i := range []int{0, 5} {
		f, err := d.ReadFrame()
		if err != nil || !bytes.Equal(rawFrame(t, f), frames[i]) {
			t.Fatalf("frame %d: %+v err %v", i, f, err)
		}
	}
	if _, err := d.ReadFrame(); err != io.EOF {
		t.Fatalf("got %v, want io.EOF", err)
	}
}

type loopReader struct {
	data []byte
	pos  int
}

func (r *loopReader) Read(b []byte) (int, error) {
	n := copy(b, r.data[r.pos:])
	r.pos = (r.pos + n) % len(r.data)
	return n, nil
}

func TestNoAllocationsInParseAndEncode(t *testing.T) {
	frames := testFrames(t)
	stream := cat(frames...)
	var p Parser
	if a := testing.AllocsPerRun(100, func() {
		data := stream
		for {
			n, ok := p.Feed(data)
			data = data[n:]
			if !ok {
				break
			}
			_ = p.Frame()
		}
	}); a != 0 {
		t.Errorf("Parser.Feed: %v allocs per stream, want 0", a)
	}

	d := NewDecoder(&loopReader{data: stream})
	if a := testing.AllocsPerRun(100, func() {
		if _, err := d.ReadFrame(); err != nil {
			t.Fatal(err)
		}
	}); a != 0 {
		t.Errorf("Decoder.ReadFrame: %v allocs per frame, want 0", a)
	}

	var buf [MaxFrameSize]byte
	var ch Channels
	if a := testing.AllocsPerRun(100, func() {
		ch.Ch[0]++
		if EncodeChannelsTo(&buf, byte(AddrTransmitter), &ch) != 26 {
			t.Fatal("length")
		}
		EncodeBindTo(&buf, byte(AddrTransmitter), AddrTransmitter, AddrRemoteControl)
		EncodeParamReadTo(&buf, byte(AddrTransmitter), AddrTransmitter, AddrRemoteControl, 5, 0)
	}); a != 0 {
		t.Errorf("encoders: %v allocs, want 0", a)
	}
}
