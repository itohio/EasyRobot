package crc

import (
	"bytes"
	"testing"

	"github.com/itohio/EasyRobot/x/buffer"
)

func frameOf(t *testing.T, e *Encoder, payload []byte) []byte {
	t.Helper()
	f, err := e.AppendFrame(nil, payload)
	if err != nil {
		t.Fatal(err)
	}
	return f
}

// feedAll feeds chunks to fd and returns the payloads delivered, copied.
func feedAll(fd *FrameDecoder, chunks ...[]byte) [][]byte {
	var got [][]byte
	for _, c := range chunks {
		fd.Feed(c, func(p []byte) { got = append(got, append([]byte(nil), p...)) })
	}
	return got
}

func flush(fd *FrameDecoder) [][]byte {
	var got [][]byte
	fd.Flush(func(p []byte) { got = append(got, append([]byte(nil), p...)) })
	return got
}

func samePayloads(t *testing.T, got [][]byte, want ...[]byte) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("delivered %d payloads %x, want %d %x", len(got), got, len(want), want)
	}
	for i := range want {
		if !bytes.Equal(got[i], want[i]) {
			t.Errorf("payload %d = %x, want %x", i, got[i], want[i])
		}
	}
}

// A frame is length (2 bytes, little-endian), payload, CRC (little-endian) of the length and the payload.
func TestAppendFrameFormat(t *testing.T) {
	e := NewEncoderCRC8()
	payload := []byte{0x10, 0x20, 0x30}
	frame := frameOf(t, e, payload)
	body := []byte{0x03, 0x00, 0x10, 0x20, 0x30}
	want := append(append([]byte(nil), body...), byte(e.sum(body)))
	if !bytes.Equal(frame, want) || len(frame) != e.FrameSize(3) {
		t.Fatalf("frame %x, want %x (size %d)", frame, want, e.FrameSize(3))
	}
	// CRC-16 and CRC-32 put their CRC little-endian after the payload.
	e16 := NewEncoderCRC16()
	f16 := frameOf(t, e16, payload)
	crc16 := e16.sum([]byte{0x03, 0x00, 0x10, 0x20, 0x30})
	if f16[5] != byte(crc16) || f16[6] != byte(crc16>>8) || len(f16) != 7 {
		t.Fatalf("CRC-16 frame %x, CRC %04x", f16, crc16)
	}
	if _, err := e.AppendFrame(nil, make([]byte, MaxFramePayload+1)); err != ErrPayloadTooLong {
		t.Errorf("a payload over MaxFramePayload: err = %v", err)
	}
	if out, err := e.AppendFrame([]byte{7}, nil); err != ErrEmptyPayload || len(out) != 1 {
		t.Errorf("an empty payload: out %x, err = %v", out, err)
	}
	if f := frameOf(t, e, make([]byte, MaxFramePayload)); f[0] != 0xFF || f[1] != 0xFF {
		t.Errorf("length field of a 65535-byte payload = %x %x", f[0], f[1])
	}
}

func TestFrameDecoderDeliversAGoodFrame(t *testing.T) {
	for _, mk := range []struct {
		name string
		e    *Encoder
		d    *Decoder
	}{
		{"CRC-8", NewEncoderCRC8(), NewDecoderCRC8()},
		{"CRC-16", NewEncoderCRC16(), NewDecoderCRC16()},
		{"CRC-32", NewEncoderCRC32(), NewDecoderCRC32()},
	} {
		p1, p2 := []byte("hello, frame"), []byte{0}
		stream := append(frameOf(t, mk.e, p1), frameOf(t, mk.e, p2)...)
		fd := mk.d.FrameDecoder(64)
		samePayloads(t, feedAll(fd, stream), p1, p2)
		if fd.Frames() != 2 || fd.Errors() != 0 || fd.Skipped() != 0 {
			t.Errorf("%s: frames %d, errors %d, skipped %d; want 2, 0, 0", mk.name, fd.Frames(), fd.Errors(), fd.Skipped())
		}
	}
}

func TestFrameDecoderNeverDeliversACorruptFrame(t *testing.T) {
	e := NewEncoderCRC16()
	payload := []byte("0123456789")
	good := frameOf(t, e, payload)

	badPayload := append([]byte(nil), good...)
	badPayload[4] ^= 0x01
	badCRC := append([]byte(nil), good...)
	badCRC[len(badCRC)-1] ^= 0x80
	for name, frame := range map[string][]byte{"corrupt payload": badPayload, "corrupt CRC": badCRC} {
		fd := NewDecoderCRC16().FrameDecoder(64)
		samePayloads(t, feedAll(fd, frame))
		samePayloads(t, flush(fd))
		if fd.Frames() != 0 || fd.Errors() == 0 {
			t.Errorf("%s: frames %d, errors %d; want 0 and at least 1", name, fd.Frames(), fd.Errors())
		}
		if fd.Skipped() != len(frame) {
			t.Errorf("%s: skipped %d, want all %d bytes", name, fd.Skipped(), len(frame))
		}
	}
}

func TestFrameDecoderWaitsForAShortFrameAndDropsItAtFlush(t *testing.T) {
	e := NewEncoderCRC16()
	good := frameOf(t, e, []byte("abcdef"))
	short := good[:len(good)-3]

	fd := NewDecoderCRC16().FrameDecoder(64)
	samePayloads(t, feedAll(fd, short)) // incomplete: nothing delivered, nothing yet counted as an error
	if fd.Errors() != 0 || fd.Skipped() != 0 {
		t.Fatalf("while waiting: errors %d, skipped %d", fd.Errors(), fd.Skipped())
	}
	// The rest arrives: now it is delivered.
	samePayloads(t, feedAll(fd, good[len(short):]), []byte("abcdef"))

	// A frame that never completes is dropped at Flush and delivers nothing.
	fd2 := NewDecoderCRC16().FrameDecoder(64)
	feedAll(fd2, short)
	samePayloads(t, flush(fd2))
	if fd2.Skipped() != len(short) || fd2.Frames() != 0 {
		t.Errorf("flush of a short frame: skipped %d (want %d), frames %d", fd2.Skipped(), len(short), fd2.Frames())
	}
}

func TestFrameDecoderFindsFramesAfterGarbageAndInsideACorruptFrame(t *testing.T) {
	e := NewEncoderCRC16()
	a, b, c := []byte("first"), []byte("second"), []byte("third")
	fa, fb, fc := frameOf(t, e, a), frameOf(t, e, b), frameOf(t, e, c)

	// Garbage with an impossible length, garbage with a plausible length, then frames.
	garbage := []byte{0xFF, 0xFF, 0x07, 0x00, 0xAA}
	stream := append(append(append(append([]byte(nil), garbage...), fa...), fb...), fc...)
	fd := NewDecoderCRC16().FrameDecoder(64)
	got := feedAll(fd, stream)
	got = append(got, flush(fd)...)
	samePayloads(t, got, a, b, c)
	if fd.Skipped() < len(garbage) {
		t.Errorf("skipped %d, want at least the %d garbage bytes", fd.Skipped(), len(garbage))
	}

	// A corrupt frame between two good ones: the good ones are delivered, the corrupt one is not.
	bad := append([]byte(nil), fb...)
	bad[3] ^= 0xFF
	fd = NewDecoderCRC16().FrameDecoder(64)
	got = feedAll(fd, fa, bad, fc)
	got = append(got, flush(fd)...)
	samePayloads(t, got, a, c)
	if fd.Errors() == 0 {
		t.Error("the corrupt frame was not counted")
	}
}

func TestFrameDecoderFrameSplitAcrossFeeds(t *testing.T) {
	e := NewEncoderCRC32()
	payload := bytes.Repeat([]byte{1, 2, 3, 4, 5}, 9)
	stream := append(frameOf(t, e, payload), frameOf(t, e, payload[:3])...)
	fd := NewDecoderCRC32().FrameDecoder(64)
	var chunks [][]byte
	for i := 0; i < len(stream); i += 7 {
		chunks = append(chunks, stream[i:min(i+7, len(stream))])
	}
	samePayloads(t, feedAll(fd, chunks...), payload, payload[:3])
}

func TestFrameDecoderRejectsALengthAboveTheMaximum(t *testing.T) {
	e := NewEncoderCRC8()
	big := frameOf(t, e, make([]byte, 40))
	small := frameOf(t, e, []byte{9})
	fd := NewDecoderCRC8().FrameDecoder(16)
	got := feedAll(fd, big, small)
	got = append(got, flush(fd)...)
	samePayloads(t, got, []byte{9})
}

func TestFrameDecoderProcessWritesPayloadsAfterTheCheck(t *testing.T) {
	e := NewEncoderCRC16()
	good1, good2 := frameOf(t, e, []byte("abc")), frameOf(t, e, []byte("de"))
	bad := frameOf(t, e, []byte("XYZ"))
	bad[3] ^= 0x40
	stream := append(append(append([]byte(nil), good1...), bad...), good2...)

	fd := NewDecoderCRC16().FrameDecoder(64)
	out := buffer.New(make([]byte, 0, 64))
	n := fd.Process(out, buffer.New(stream))
	fd.Flush(func(p []byte) { out.Write(p) })
	if string(out.Items()) != "abcde" || n < 3 {
		t.Fatalf("Process wrote %q (returned %d), want abcde", out.Items(), n)
	}
	if fd.Reset(); fd.Frames() != 0 || fd.Errors() != 0 || fd.Skipped() != 0 {
		t.Error("Reset left counts")
	}
}

// The existing Decoder delivers nothing for a frame that fails the CRC (it used to write the data first).
func TestDecoderWritesNothingForACorruptFrame(t *testing.T) {
	e, d := NewEncoderCRC16(), NewDecoderCRC16()
	enc := buffer.New(make([]byte, 0, 32))
	e.Process(enc, buffer.New([]byte("payload")))
	frame := append([]byte(nil), enc.Items()...)

	out := buffer.New(make([]byte, 0, 32))
	if n := d.Process(out, buffer.New(frame)); n != 7 || string(out.Items()) != "payload" || d.Errors() != 0 {
		t.Fatalf("good frame: returned %d, wrote %q, Errors %d", n, out.Items(), d.Errors())
	}

	frame[2] ^= 0x01
	out = buffer.New(make([]byte, 0, 32))
	if n := d.Process(out, buffer.New(frame)); n != 0 || out.Len() != 0 {
		t.Fatalf("corrupt payload: returned %d, wrote %q", n, out.Items())
	}
	frame[2] ^= 0x01
	frame[len(frame)-1] ^= 0x01
	if n := d.Process(out, buffer.New(frame)); n != 0 || out.Len() != 0 {
		t.Fatalf("corrupt CRC: returned %d, wrote %q", n, out.Items())
	}
	if n := d.Process(out, buffer.New([]byte{0x42})); n != 0 || out.Len() != 0 {
		t.Fatalf("frame shorter than the CRC: returned %d, wrote %q", n, out.Items())
	}
	if n := d.Process(out, buffer.New([]byte{})); n != 0 {
		t.Fatalf("empty input returned %d", n)
	}
	if d.Errors() != 3 {
		t.Fatalf("Errors() = %d, want 3 (payload, CRC and short frame; the empty input is not a frame)", d.Errors())
	}
	d.Reset()
	if d.Errors() != 0 {
		t.Errorf("Errors() after Reset = %d", d.Errors())
	}
}

// A run of zero bytes is not a stream of frames: a frame has at least one payload byte, because with a CRC that starts
// at 0 an empty frame would be zeros.
func TestFrameDecoderIgnoresRunsOfZeros(t *testing.T) {
	for _, d := range []*Decoder{NewDecoderCRC8(), NewDecoderCRC16(), NewDecoderCRC32()} {
		fd := d.FrameDecoder(16)
		got := feedAll(fd, make([]byte, 100))
		got = append(got, flush(fd)...)
		samePayloads(t, got)
		if fd.Frames() != 0 || fd.Skipped() != 100 {
			t.Errorf("CRC-%d: frames %d, skipped %d; want 0 and 100", d.Width(), fd.Frames(), fd.Skipped())
		}
	}
}
