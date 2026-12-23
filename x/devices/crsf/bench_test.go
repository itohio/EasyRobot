package crsf

import "testing"

func BenchmarkEncodeChannelsTo(b *testing.B) {
	var buf [MaxFrameSize]byte
	var ch Channels
	b.ReportAllocs()
	b.SetBytes(26)
	for b.Loop() {
		ch.Ch[0] = (ch.Ch[0] + 1) & 0x7FF
		if EncodeChannelsTo(&buf, byte(AddrTransmitter), &ch) != 26 {
			b.Fatal("length")
		}
	}
}

func BenchmarkEncodeBindTo(b *testing.B) {
	var buf [MaxFrameSize]byte
	b.ReportAllocs()
	for b.Loop() {
		if EncodeBindTo(&buf, byte(AddrTransmitter), AddrTransmitter, AddrRemoteControl) != 8 {
			b.Fatal("length")
		}
	}
}

// BenchmarkParserMixedStream feeds six frame types with garbage between them
// in 7-byte chunks.
func BenchmarkParserMixedStream(b *testing.B) {
	var stream []byte
	for _, f := range testFrames(b) {
		stream = append(stream, f...)
		stream = append(stream, 0x00, 0xC8, 0x00)
	}
	chunks := split(stream, 7)
	b.ReportAllocs()
	b.SetBytes(int64(len(stream)))
	var p Parser
	var got int
	for b.Loop() {
		for _, data := range chunks {
			for {
				n, ok := p.Feed(data)
				data = data[n:]
				if !ok {
					break
				}
				if p.Frame().Type != 0 {
					got++
				}
			}
		}
	}
	if got == 0 {
		b.Fatal("no frames")
	}
}

func BenchmarkDecoderReadFrame(b *testing.B) {
	d := NewDecoder(&loopReader{data: cat(testFrames(b)...)})
	b.ReportAllocs()
	for b.Loop() {
		if _, err := d.ReadFrame(); err != nil {
			b.Fatal(err)
		}
	}
}
