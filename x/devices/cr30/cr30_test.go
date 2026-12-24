package cr30

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// The protocol is the one DESIGN.md of this package documents ("CR30 uses 60-byte fixed-length
// packets": byte 0 start 0xAA/0xBB, 1 command, 2 subcommand, 3 parameter, 4-55 payload, 58 marker,
// 59 checksum = sum of bytes 0-57, minus 1 for 0xBB, mod 256; the handshake order; "SPD bytes start
// at offset 2" in chunks 0x10-0x12). There is no vendor document in the repository, so these tests
// pin what the package implements, with frames built independently in this file (frame below), and
// three frames written out as literal bytes so the helper itself is checked.

// frame builds a 60-byte packet the way DESIGN.md describes it, independently of PacketBuilder.
func frame(start, cmd, sub, param byte, payload []byte) []byte {
	f := make([]byte, 60)
	f[0], f[1], f[2], f[3] = start, cmd, sub, param
	copy(f[4:56], payload)
	f[58] = 0xFF
	sum := 0
	for _, b := range f[:58] {
		sum += int(b)
	}
	if start == 0xBB {
		sum--
	}
	f[59] = byte(sum)
	return f
}

func TestFrameHelperAgainstLiteralBytes(t *testing.T) {
	lit := func(head []byte, marker, sum byte) []byte {
		f := make([]byte, 60)
		copy(f, head)
		f[58], f[59] = marker, sum
		return f
	}
	// 0xAA 0x0A 0x00 0x00: sum 0xB4.  0xBB 0x01 0x00 0x00: 0xBC-1 = 0xBB.  0xBB 0x01 0x10 0x00: 0xCC-1 = 0xCB.
	for name, c := range map[string]struct{ got, want []byte }{
		"handshake name": {frame(0xAA, 0x0A, 0, 0, nil), lit([]byte{0xAA, 0x0A}, 0xFF, 0xB4)},
		"measure":        {frame(0xBB, 0x01, 0, 0, nil), lit([]byte{0xBB, 0x01}, 0xFF, 0xBB)},
		"chunk 0x10":     {frame(0xBB, 0x01, 0x10, 0, nil), lit([]byte{0xBB, 0x01, 0x10}, 0xFF, 0xCB)},
	} {
		if !bytes.Equal(c.got, c.want) {
			t.Errorf("%s: helper built %x, literal is %x", name, c.got, c.want)
		}
	}
}

// ---- fake serial port -------------------------------------------------------------------------

type fakeSerial struct {
	rx       []byte                  // bytes the host will read
	maxRead  int                     // at most this many bytes per Read (0: all)
	writes   [][]byte                // every Write, in order
	respond  func(req []byte) []byte // bytes the device sends back for a request
	readErr  error
	writeErr error
}

func (s *fakeSerial) Read(p []byte) (int, error) {
	if s.readErr != nil {
		return 0, s.readErr
	}
	n := len(s.rx)
	if s.maxRead > 0 && n > s.maxRead {
		n = s.maxRead
	}
	if n > len(p) {
		n = len(p)
	}
	copy(p, s.rx[:n])
	s.rx = s.rx[n:]
	return n, nil
}

func (s *fakeSerial) Write(p []byte) (int, error) {
	s.writes = append(s.writes, append([]byte(nil), p...))
	if s.writeErr != nil {
		return 0, s.writeErr
	}
	if s.respond != nil {
		s.rx = append(s.rx, s.respond(s.writes[len(s.writes)-1])...)
	}
	return len(p), nil
}

func (s *fakeSerial) Buffered() int { return len(s.rx) }

var _ devices.Serial = (*fakeSerial)(nil)

// ---- a scripted CR30 --------------------------------------------------------------------------

func text(dst []byte, off int, s string) { copy(dst[off:], s) }

// spectrum is the 31-band reading the scripted device reports (400..700 nm).
func spectrum() []float32 {
	s := make([]float32, 31)
	for i := range s {
		s[i] = 0.25*float32(i) + 1
	}
	return s
}

// spdStream is the SPD byte stream the chunks carry: the 31 floats little-endian, then 5 padding
// floats, 144 bytes in three chunks of 48.
func spdStream() []byte {
	vals := append(spectrum(), 99, 98, 97, 96, 95)
	out := make([]byte, 4*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(v))
	}
	return out
}

// device is the CR30 side: it answers every request the way DESIGN.md says. skip lists chunk
// subcommands it answers with garbage instead.
type device struct {
	skip map[byte]bool
}

func (dv device) respond(req []byte) []byte {
	start, cmd, sub, param := req[0], req[1], req[2], req[3]
	switch {
	case start == 0xAA && cmd == 0x0A:
		p := make([]byte, 52)
		switch sub {
		case 0x00:
			text(p, 5, "CR30 Colorimeter")
			text(p, 35, "CR30-A")
		case 0x01:
			text(p, 16, "SN1234")
			text(p, 45, "7654321")
		case 0x02:
			text(p, 1, "Build 20240101")
			text(p, 20, "v1.2.3")
		}
		return frame(0xAA, cmd, sub, param, p)
	case start == 0xBB && cmd == 0x01 && sub == 0x00:
		return frame(0xBB, 0x01, 0x09, 0, nil) // the measurement header
	case start == 0xBB && cmd == 0x01 && sub >= 0x10 && sub <= 0x13:
		if dv.skip[sub] {
			return make([]byte, 60) // start byte 0x00: not a packet
		}
		p := make([]byte, 52)
		if sub != 0x13 {
			copy(p[2:50], spdStream()[48*int(sub-0x10):])
		}
		return frame(0xBB, 0x01, sub, 0, p)
	case start == 0xBB:
		return frame(0xBB, cmd, sub, param, nil)
	}
	return nil
}

func newConnected(t *testing.T, dv device) (*fakeSerial, *Device) {
	t.Helper()
	s := &fakeSerial{respond: dv.respond}
	d := New(s)
	if err := d.Connect(); err != nil {
		t.Fatal(err)
	}
	s.writes = nil
	return s, d
}

// ---- packet ------------------------------------------------------------------------------------

func TestBuilderWritesDesignDocFramesByteForByte(t *testing.T) {
	b := NewPacketBuilder()
	check := make([]byte, 12)
	copy(check, "Check")
	cases := []struct {
		name  string
		build func() ([]byte, error)
		want  []byte
	}{
		{"handshake name", func() ([]byte, error) { return b.BuildHandshakePacket(0x0A, 0x00, 0x00, nil) }, frame(0xAA, 0x0A, 0x00, 0x00, nil)},
		{"handshake firmware", func() ([]byte, error) { return b.BuildHandshakePacket(0x0A, 0x02, 0x00, nil) }, frame(0xAA, 0x0A, 0x02, 0x00, nil)},
		{"init", func() ([]byte, error) { return b.BuildCommandPacket(0x17, 0x00, 0x00, nil) }, frame(0xBB, 0x17, 0x00, 0x00, nil)},
		{"check", func() ([]byte, error) { return b.BuildCommandPacket(0x13, 0x00, 0x00, check) }, frame(0xBB, 0x13, 0x00, 0x00, check)},
		{"query param", func() ([]byte, error) { return b.BuildCommandPacket(0x28, 0x00, 0xFF, nil) }, frame(0xBB, 0x28, 0x00, 0xFF, nil)},
		{"measure", func() ([]byte, error) { return b.BuildCommandPacket(0x01, 0x00, 0x00, nil) }, frame(0xBB, 0x01, 0x00, 0x00, nil)},
		{"chunk 0x12", func() ([]byte, error) { return b.BuildCommandPacket(0x01, 0x12, 0x00, nil) }, frame(0xBB, 0x01, 0x12, 0x00, nil)},
	}
	for _, c := range cases {
		got, err := c.build()
		if err != nil || !bytes.Equal(got, c.want) {
			t.Errorf("%s: %x, %v\nwant %x", c.name, got, err, c.want)
		}
	}
	if _, err := b.BuildPacket(0xCC, 1, 0, 0, nil); err != ErrInvalidStartByte {
		t.Errorf("start 0xCC: %v, want ErrInvalidStartByte", err)
	}
	if _, err := b.BuildPacket(0xAA, 1, 0, 0, make([]byte, 53)); err != ErrPayloadTooLarge {
		t.Errorf("53-byte payload: %v, want ErrPayloadTooLarge", err)
	}
	if got, err := b.BuildPacket(0xAA, 1, 0, 0, make([]byte, 52)); err != nil || len(got) != 60 {
		t.Errorf("52-byte payload: %d bytes, %v", len(got), err)
	}
}

func TestPacketFields(t *testing.T) {
	p := NewPacket()
	if p.Marker() != 0xFF {
		t.Errorf("a new packet's marker = %02X, want FF", p.Marker())
	}
	if err := p.SetStart(0xBB); err != nil {
		t.Fatal(err)
	}
	p.SetCmd(0x13)
	p.SetSubcmd(0x02)
	p.SetParam(0x03)
	if err := p.SetPayload([]byte{1, 2, 3}); err != nil {
		t.Fatal(err)
	}
	if p.Start() != 0xBB || p.Cmd() != 0x13 || p.Subcmd() != 0x02 || p.Param() != 0x03 {
		t.Errorf("fields: %02X %02X %02X %02X", p.Start(), p.Cmd(), p.Subcmd(), p.Param())
	}
	if pl := p.Payload(); len(pl) != 52 || pl[0] != 1 || pl[2] != 3 || pl[3] != 0 {
		t.Errorf("payload = %x", pl)
	}
	// A shorter payload clears the old one.
	_ = p.SetPayload([]byte{9})
	if pl := p.Payload(); pl[0] != 9 || pl[1] != 0 || pl[2] != 0 {
		t.Errorf("payload after a shorter set = %x", pl[:4])
	}

	// Markers: 0xAA frames take only 0xFF; 0xBB frames take 0x00 or 0xFF.
	if err := p.SetMarker(0x00); err != nil || p.Marker() != 0x00 {
		t.Errorf("BB marker 00: %v", err)
	}
	if err := p.SetMarker(0x55); err != ErrInvalidMarker {
		t.Errorf("BB marker 55: %v, want ErrInvalidMarker", err)
	}
	_ = p.SetStart(0xAA)
	if p.Marker() != 0xFF {
		t.Errorf("switching to AA must set the marker to FF, got %02X", p.Marker())
	}
	if err := p.SetMarker(0x00); err != ErrInvalidMarker {
		t.Errorf("AA marker 00: %v, want ErrInvalidMarker", err)
	}
	if err := p.SetStart(0x11); err != ErrInvalidStartByte {
		t.Errorf("SetStart 11: %v", err)
	}
}

func TestChecksumRules(t *testing.T) {
	// 0xAA: plain sum of bytes 0-57. 0xBB: that sum minus one. Both mod 256.
	for _, c := range []struct {
		start byte
		head  []byte
		want  byte
	}{
		{0xAA, []byte{0xAA, 0x0A}, 0xB4},
		{0xBB, []byte{0xBB, 0x01}, 0xBB},
		{0xAA, []byte{0xAA, 0xFF, 0xFF, 0xFF}, byte((0xAA + 3*0xFF) % 256)}, // wraps
		{0xBB, []byte{0xBB, 0xFF, 0xFF, 0xFF}, byte((0xBB + 3*0xFF - 1) % 256)},
	} {
		f := make([]byte, 60)
		copy(f, c.head)
		f[58] = 0xFF
		p, _ := PacketFromBytes(f)
		if got := p.CalculateChecksum(); got != c.want || p.Checksum() != c.want {
			t.Errorf("start %02X head %x: checksum %02X, want %02X", c.start, c.head, got, c.want)
		}
	}
	good, _ := PacketFromBytes(frame(0xBB, 0x01, 0x10, 0, nil))
	if !good.VerifyChecksum() {
		t.Error("VerifyChecksum rejects a good frame")
	}
	badBytes := frame(0xBB, 0x01, 0x10, 0, nil)
	badBytes[59]++
	bad, _ := PacketFromBytes(badBytes)
	if bad.VerifyChecksum() {
		t.Error("VerifyChecksum accepts a frame with a wrong checksum")
	}
}

// Checking a frame must not change it: VerifyChecksum used to recalculate with CalculateChecksum,
// which stores the result, so a bad frame was valid the second time it was checked.
func TestVerifyChecksumDoesNotModifyThePacket(t *testing.T) {
	raw := frame(0xBB, 0x01, 0x10, 0, nil)
	raw[59]++
	p, _ := PacketFromBytes(raw)
	before := p.Checksum()
	for i := 0; i < 2; i++ {
		if p.VerifyChecksum() {
			t.Errorf("check %d: a frame with a wrong checksum verified", i+1)
		}
		if p.Checksum() != before {
			t.Errorf("checksum byte %02X became %02X by checking it", before, p.Checksum())
		}
	}
	good := frame(0xBB, 0x01, 0x10, 0, nil)
	g, _ := PacketFromBytes(good)
	if !g.VerifyChecksum() || g.Checksum() != good[59] {
		t.Errorf("a good frame: verified %v, checksum byte %02X, want true and %02X", g.VerifyChecksum(), g.Checksum(), good[59])
	}
}

func TestParserAcceptsOnlyWellFormedPackets(t *testing.T) {
	p := NewPacketParser()
	if _, err := p.ParsePacket(make([]byte, 59)); err != ErrInvalidPacketSize {
		t.Errorf("59 bytes: %v", err)
	}
	if _, err := p.ParsePacket(make([]byte, 61)); err != ErrInvalidPacketSize {
		t.Errorf("61 bytes: %v", err)
	}
	if _, err := p.ParsePacket(make([]byte, 60)); err != ErrInvalidStartByte {
		t.Errorf("start 00: %v", err)
	}
	badMarker := frame(0xAA, 1, 0, 0, nil)
	badMarker[58] = 0x00
	if p.IsValidPacket(badMarker) {
		t.Error("an 0xAA frame with marker 00 is valid")
	}
	bb0 := frame(0xBB, 1, 0, 0, nil)
	bb0[58] = 0x00
	if !p.IsValidPacket(bb0) {
		t.Error("an 0xBB frame with marker 00 is rejected")
	}
	bbBad := frame(0xBB, 1, 0, 0, nil)
	bbBad[58] = 0x7F
	if p.IsValidPacket(bbBad) {
		t.Error("an 0xBB frame with marker 7F is valid")
	}
	pl, err := p.ExtractPayload(frame(0xAA, 0x0A, 0, 0, []byte{7, 8, 9}))
	if err != nil || len(pl) != 52 || pl[0] != 7 || pl[2] != 9 {
		t.Errorf("ExtractPayload = %x, %v", pl, err)
	}
	if _, err := p.ExtractPayload(make([]byte, 5)); err != ErrInvalidPacketSize {
		t.Errorf("ExtractPayload of 5 bytes: %v", err)
	}
}

// DEFECT (not fixed): nothing on the receive path checks the checksum, and ErrInvalidChecksum is
// defined and never returned.
func TestParserRejectsABadChecksum(t *testing.T) {
	t.Skip("known defect, not fixed on purpose: enforcing the checksum on the receive path could reject real CR30 replies; it needs a captured CR30 frame or the owner's decision")
	f := frame(0xBB, 0x01, 0x10, 0, nil)
	f[59] ^= 0xFF
	if _, err := NewPacketParser().ParsePacket(f); !errors.Is(err, ErrInvalidChecksum) {
		t.Errorf("ParsePacket(bad checksum) = %v, want ErrInvalidChecksum", err)
	}
}

func TestSPDChunksAccumulate(t *testing.T) {
	p := NewPacketParser()
	stream := spdStream()
	for i, sub := range []byte{0x10, 0x11, 0x12} {
		pl := make([]byte, 52)
		copy(pl[2:50], stream[48*i:])
		info, err := p.ParseSPDChunk(frame(0xBB, 1, sub, 0, pl))
		if err != nil {
			t.Fatalf("chunk %02X: %v", sub, err)
		}
		if info.Subcmd != sub || info.SPDStart != 2 || info.SPDCount != 48 || len(info.SPDFloats) != 12 {
			t.Errorf("chunk %02X info = %+v", sub, info)
		}
	}
	if p.IsSPDComplete() {
		t.Error("complete before chunk 0x13")
	}
	info, err := p.ParseSPDChunk(frame(0xBB, 1, 0x13, 0, nil))
	if err != nil || info.SPDCount != 0 {
		t.Fatalf("chunk 13: %+v, %v", info, err)
	}
	if !p.IsSPDComplete() {
		t.Error("not complete after chunks 10-13")
	}
	if got := p.GetAccumulatedSPD(); !bytes.Equal(got, stream) {
		t.Errorf("accumulated %d bytes, want the 144-byte stream", len(got))
	}
	if _, err := p.ParseSPDChunk(frame(0xBB, 1, 0x11, 0, make([]byte, 52))); err == nil {
		t.Error("a chunk received twice was accepted")
	}
	if _, err := p.ParseSPDChunk(frame(0xBB, 1, 0x14, 0, nil)); err == nil {
		t.Error("an unknown chunk subcommand was accepted")
	}
	if _, err := p.ParseSPDChunk(make([]byte, 10)); err != ErrInvalidPacketSize {
		t.Errorf("short chunk: %v", err)
	}
	p.ResetSPDCollection()
	if p.IsSPDComplete() || len(p.GetAccumulatedSPD()) != 0 {
		t.Error("ResetSPDCollection left state behind")
	}
	if _, err := p.ParseSPDChunk(frame(0xBB, 1, 0x10, 0, make([]byte, 52))); err != nil {
		t.Errorf("chunk 0x10 after a reset: %v", err)
	}
}

func TestParseFloatsIsLittleEndian(t *testing.T) {
	// 1.5f = 0x3FC00000.
	got := parseFloats([]byte{0x00, 0x00, 0xC0, 0x3F, 0x00, 0x00, 0x80, 0xBF})
	if len(got) != 2 || got[0] != 1.5 || got[1] != -1 {
		t.Errorf("parseFloats = %v, want [1.5 -1]", got)
	}
	if parseFloats(make([]byte, 6)) != nil {
		t.Error("a length that is not a multiple of 4 must give nil")
	}
	if parseSPDFloats(make([]byte, 123)) != nil {
		t.Error("parseSPDFloats must refuse fewer than 124 bytes")
	}
	if s := parseSPDFloats(spdStream()[:124]); len(s) != 31 || s[30] != 8.5 {
		t.Errorf("parseSPDFloats = %v", s)
	}
}

// ---- device ------------------------------------------------------------------------------------

func TestHandshakeSendsTheDesignDocSequenceAndReadsTheInfo(t *testing.T) {
	s := &fakeSerial{respond: device{}.respond}
	d := New(s)
	if d.Connected() {
		t.Fatal("connected before Connect")
	}
	if err := d.Connect(); err != nil || !d.Connected() {
		t.Fatalf("Connect: %v, connected %v", err, d.Connected())
	}
	check := make([]byte, 12)
	copy(check, "Check")
	want := [][]byte{
		frame(0xAA, 0x0A, 0x00, 0x00, nil), // name
		frame(0xAA, 0x0A, 0x01, 0x00, nil), // serial
		frame(0xAA, 0x0A, 0x02, 0x00, nil), // firmware
		frame(0xAA, 0x0A, 0x03, 0x00, nil), // build
		frame(0xBB, 0x17, 0x00, 0x00, nil), // init
		frame(0xBB, 0x13, 0x00, 0x00, check),
		frame(0xBB, 0x28, 0x00, 0x00, nil), frame(0xBB, 0x28, 0x00, 0x01, nil),
		frame(0xBB, 0x28, 0x00, 0x02, nil), frame(0xBB, 0x28, 0x00, 0x03, nil),
		frame(0xBB, 0x28, 0x00, 0xFF, nil),
	}
	if len(s.writes) != len(want) {
		t.Fatalf("%d frames written, want %d", len(s.writes), len(want))
	}
	for i := range want {
		if !bytes.Equal(s.writes[i], want[i]) {
			t.Errorf("frame %d = %x\nwant    %x", i+1, s.writes[i], want[i])
		}
	}
	info := d.DeviceInfo()
	if info.Name != "CR30 Colorimeter" || info.Model != "CR30-A" || info.Serial != "SN1234 - 7654321" ||
		info.Build != "Build 20240101" || info.Firmware != "v1.2.3" {
		t.Errorf("DeviceInfo = %+v", info)
	}

	// Connect again does nothing; Disconnect clears the flag.
	n := len(s.writes)
	if err := d.Connect(); err != nil || len(s.writes) != n {
		t.Errorf("a second Connect wrote %d frames (%v)", len(s.writes)-n, err)
	}
	_ = d.Disconnect()
	if d.Connected() {
		t.Error("still connected after Disconnect")
	}
}

func TestHandshakeShortSerialNumber(t *testing.T) {
	d := New(&fakeSerial{})
	d.parseSerial(make([]byte, 51))
	d.parseName(make([]byte, 44))
	d.parseFirmware(make([]byte, 29))
	if d.info != (Info{}) {
		t.Errorf("a payload that is too short must leave Info empty, got %+v", d.info)
	}
	p := make([]byte, 52)
	text(p, 16, "ONLY")
	d.parseSerial(p)
	if d.info.Serial != "ONLY" {
		t.Errorf("serial without a second part = %q, want ONLY", d.info.Serial)
	}
}

func TestRecvAssemblesAShortReadAndTimesOut(t *testing.T) {
	// The device dribbles the 60 bytes out 7 at a time.
	s := &fakeSerial{rx: frame(0xAA, 0x0A, 0, 0, []byte("hi")), maxRead: 7}
	d := New(s)
	got, err := d.recv(time.Second)
	if err != nil || !bytes.Equal(got, frame(0xAA, 0x0A, 0, 0, []byte("hi"))) {
		t.Fatalf("recv = %x, %v", got, err)
	}

	// A 59-byte answer never completes: ErrTimeout at the deadline.
	s = &fakeSerial{rx: frame(0xAA, 0x0A, 0, 0, nil)[:59]}
	begin := time.Now()
	if _, err := New(s).recv(60 * time.Millisecond); err != ErrTimeout {
		t.Fatalf("short read: %v, want ErrTimeout", err)
	}
	if took := time.Since(begin); took < 60*time.Millisecond || took > time.Second {
		t.Errorf("timed out after %v", took)
	}

	// A frame that is not a packet.
	s = &fakeSerial{rx: make([]byte, 60)}
	if _, err := New(s).recv(time.Second); err != ErrInvalidResponse {
		t.Errorf("garbage: %v, want ErrInvalidResponse", err)
	}
	// io.EOF counts as "no data yet", another error is returned.
	s = &fakeSerial{readErr: io.EOF}
	if _, err := New(s).recv(30 * time.Millisecond); err != ErrTimeout {
		t.Errorf("EOF: %v, want ErrTimeout", err)
	}
	boom := errors.New("port gone")
	s = &fakeSerial{readErr: boom}
	if _, err := New(s).recv(time.Second); err != boom {
		t.Errorf("read error: %v", err)
	}
	if err := New(&fakeSerial{writeErr: boom}).send(0xBB, 1, 0, 0, nil); err != boom {
		t.Errorf("write error: %v", err)
	}
	if err := New(&fakeSerial{}).send(0xCC, 1, 0, 0, nil); err != ErrInvalidStartByte {
		t.Errorf("send with a bad start byte: %v", err)
	}
}

func TestRecvCtxHonoursTheContext(t *testing.T) {
	d := New(&fakeSerial{})
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer cancel()
	if _, err := d.recvCtx(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("silent device: %v, want DeadlineExceeded", err)
	}
	ctx, cancel = context.WithCancel(context.Background())
	cancel()
	if _, err := d.recvCtx(ctx); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled: %v, want Canceled", err)
	}
	s := &fakeSerial{rx: make([]byte, 60)}
	if _, err := New(s).recvCtx(context.Background()); err != ErrInvalidResponse {
		t.Errorf("garbage: %v", err)
	}
	boom := errors.New("port gone")
	if _, err := New(&fakeSerial{readErr: boom}).recvCtx(context.Background()); err != boom {
		t.Errorf("read error: %v", err)
	}
}

func TestWavelengths(t *testing.T) {
	d := New(&fakeSerial{})
	if d.NumWavelengths() != 31 {
		t.Errorf("NumWavelengths = %d", d.NumWavelengths())
	}
	wl := vec.New(31)
	d.Wavelengths(wl)
	for i, v := range wl {
		if v != 400+10*float32(i) {
			t.Fatalf("wavelength %d = %v, want %v", i, v, 400+10*float32(i))
		}
	}
	if wl[30] != 700 {
		t.Errorf("last wavelength = %v, want 700", wl[30])
	}
	short := vec.New(3)
	d.Wavelengths(short)
	if short[0] != 400 || short[1] != 410 || short[2] != 420 {
		t.Errorf("short destination = %v", short)
	}
}

func TestMeasureNeedsAConnection(t *testing.T) {
	d := New(&fakeSerial{})
	if err := d.Measure(context.Background(), mat.New(1, 31)); err != ErrNotConnected {
		t.Errorf("Measure: %v", err)
	}
	if err := d.WaitMeasurement(context.Background(), mat.New(1, 31)); err != ErrNotConnected {
		t.Errorf("WaitMeasurement: %v", err)
	}
}

func TestMeasureSendsTheTriggerAndFourChunkRequests(t *testing.T) {
	s, d := newConnected(t, device{})
	dst := mat.New(1, 31)
	if err := d.Measure(context.Background(), dst); err != nil {
		t.Fatal(err)
	}
	want := [][]byte{
		frame(0xBB, 0x01, 0x00, 0x00, nil),
		frame(0xBB, 0x01, 0x10, 0x00, nil), frame(0xBB, 0x01, 0x11, 0x00, nil),
		frame(0xBB, 0x01, 0x12, 0x00, nil), frame(0xBB, 0x01, 0x13, 0x00, nil),
	}
	if len(s.writes) != len(want) {
		t.Fatalf("%d frames written, want %d", len(s.writes), len(want))
	}
	for i := range want {
		if !bytes.Equal(s.writes[i], want[i]) {
			t.Errorf("frame %d = %x\nwant    %x", i+1, s.writes[i], want[i])
		}
	}
	row := dst.Row(0).View().(vec.Vector)
	for i, v := range spectrum() {
		if row[i] != v {
			t.Fatalf("spectrum[%d] = %v, want %v", i, row[i], v)
		}
	}
}

func TestMeasureWithWavelengthRow(t *testing.T) {
	_, d := newConnected(t, device{})
	dst := mat.New(2, 31)
	if err := d.Measure(context.Background(), dst); err != nil {
		t.Fatal(err)
	}
	wl := dst.Row(0).View().(vec.Vector)
	sp := dst.Row(1).View().(vec.Vector)
	for i := 0; i < 31; i++ {
		if wl[i] != 400+10*float32(i) || sp[i] != spectrum()[i] {
			t.Fatalf("band %d: wavelength %v spectrum %v", i, wl[i], sp[i])
		}
	}
}

func TestMeasureErrors(t *testing.T) {
	// A chunk the device garbles: its 48 bytes are missing, so the 124 needed are not there.
	_, d := newConnected(t, device{skip: map[byte]bool{0x12: true}})
	if err := d.Measure(context.Background(), mat.New(1, 31)); err != ErrIncompleteData {
		t.Errorf("garbled chunk: %v, want ErrIncompleteData", err)
	}
	// Garbling the last chunk loses nothing the spectrum needs (chunks 10-12 carry 144 bytes).
	_, d = newConnected(t, device{skip: map[byte]bool{0x13: true}})
	if err := d.Measure(context.Background(), mat.New(1, 31)); err != nil {
		t.Errorf("garbled chunk 0x13: %v", err)
	}
	// Destination too narrow.
	_, d = newConnected(t, device{})
	if err := d.Measure(context.Background(), mat.New(1, 30)); err == nil {
		t.Error("a 30-column destination was accepted")
	}
	// The device never answers the trigger: the context decides.
	s := &fakeSerial{}
	d = New(s)
	d.connected = true
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer cancel()
	if err := d.Measure(ctx, mat.New(1, 31)); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("silent device: %v, want DeadlineExceeded", err)
	}
	// A write failure is returned.
	boom := errors.New("port gone")
	d = New(&fakeSerial{writeErr: boom})
	d.connected = true
	if err := d.Measure(context.Background(), mat.New(1, 31)); err != boom {
		t.Errorf("write failure: %v", err)
	}
}

func TestWaitMeasurementTakesTheDevicesHeader(t *testing.T) {
	s, d := newConnected(t, device{})
	s.rx = frame(0xBB, 0x01, 0x09, 0, nil) // the button was pressed
	dst := mat.New(1, 31)
	if err := d.WaitMeasurement(context.Background(), dst); err != nil {
		t.Fatal(err)
	}
	// No trigger is sent: the first frame written is the first chunk request.
	if len(s.writes) != 4 || !bytes.Equal(s.writes[0], frame(0xBB, 0x01, 0x10, 0, nil)) {
		t.Errorf("%d frames written; first %x", len(s.writes), s.writes[0])
	}
	if dst.Row(0).View().(vec.Vector)[30] != 8.5 {
		t.Errorf("last band = %v, want 8.5", dst.Row(0).View().(vec.Vector)[30])
	}

	// Anything that is not a measurement header is refused.
	s, d = newConnected(t, device{})
	s.rx = frame(0xBB, 0x01, 0x10, 0, nil)
	if err := d.WaitMeasurement(context.Background(), mat.New(1, 31)); err != ErrInvalidResponse {
		t.Errorf("a chunk as the header: %v, want ErrInvalidResponse", err)
	}
	// No button press: the context ends the wait.
	_, d = newConnected(t, device{})
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer cancel()
	if err := d.WaitMeasurement(ctx, mat.New(1, 31)); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("no press: %v, want DeadlineExceeded", err)
	}
}

func TestHandshakeIgnoresAnswersThatAreNotPackets(t *testing.T) {
	// The device answers every request with 60 zero bytes: each answer is rejected, Handshake
	// carries on and reports no error, and Info stays empty.
	s := &fakeSerial{respond: func([]byte) []byte { return make([]byte, 60) }}
	d := New(s)
	if err := d.Handshake(); err != nil {
		t.Fatal(err)
	}
	if len(s.writes) != 11 || d.DeviceInfo() != (Info{}) {
		t.Errorf("%d requests, info %+v", len(s.writes), d.DeviceInfo())
	}
}

func TestFlushDrainsPendingBytes(t *testing.T) {
	s := &fakeSerial{rx: make([]byte, 3000), maxRead: 1024}
	New(s).flush()
	if len(s.rx) != 0 {
		t.Errorf("%d bytes left after flush", len(s.rx))
	}
}
