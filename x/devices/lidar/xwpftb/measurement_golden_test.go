package xwpftb

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/itohio/EasyRobot/x/math/mat"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

// The golden test of the measurement decoding: fixed synthetic frames (in the format the decoder implements: 55 AA, type 0x23, count 0x10, speed, start
// angle, 16 points of three bytes, end angle, a 16-bit additive checksum) are fed through the device's read loop, in chunks of every size, as a serial
// port delivers them. The record is the state after every read and every scan the device delivers. It is compared with testdata/, which was written by
// the code before consumeMeasurement was split into steps: the split is a refactor, so the record must not change.
//
// Two goldens:
//   - golden_discrete.txt: after every read, a hash of every integer of the state (the bytes waiting, the write index, the slices of the rotation, the
//     scans delivered) and of the distances written: exact, and the same on every architecture (a distance is one multiplication, rounded to float32).
//   - golden_float.txt: the angles, every goldenAngleStride-th point of each scan and of the scan in progress at the end, within a tolerance: an angle
//     is a sum and a product in 64 bits, and a compiler may fuse them (arm64 does). The tolerance is goldenAngleTol degrees; 0 and 360 degrees are
//     different values here (an angle of exactly 0 stays 0). Recorded on darwin/arm64; also passes on amd64.
//
// XWPFTB_GOLDEN_UPDATE=1 rewrites both files from the current code.

const (
	// goldenAngleStride is the number of points between the recorded angles of a scan.
	goldenAngleStride = 3
	// goldenAngleTol is the largest difference, in degrees, allowed between a recorded angle and the run's.
	goldenAngleTol = 1e-3
)

// testFrameSize and the fields of a synthetic frame (they restate the protocol on purpose: the test must not share the decoder's constants).
const (
	testFrameSize  = 60
	testPointCount = 16
)

// angleRaw returns the two bytes of an angle field for a raw value; high sets the top bit of the high byte, which the decoder ignores.
func angleBytes(raw uint16, high bool) (byte, byte) {
	h := byte(raw >> 8)
	if high {
		h |= 0x80
	}
	return byte(raw), h
}

type testFrame struct {
	speed      uint16
	start, end uint16
	startHigh  bool
	endHigh    bool
	// points are the three bytes of each point: distance low, distance high, intensity.
	points [testPointCount][3]byte
	// typ and count default to 0x23 and 0x10 when zero.
	typ, count byte
	// crcDelta is added to the checksum.
	crcDelta int
}

// bytes returns the 60 bytes of the frame, with a valid checksum unless crcDelta says otherwise.
func (f testFrame) bytes() []byte {
	b := make([]byte, testFrameSize)
	b[0], b[1] = 0x55, 0xAA
	b[2], b[3] = 0x23, 0x10
	if f.typ != 0 {
		b[2] = f.typ
	}
	if f.count != 0 {
		b[3] = f.count
	}
	binary.LittleEndian.PutUint16(b[4:6], f.speed)
	b[6], b[7] = angleBytes(f.start, f.startHigh)
	for i, p := range f.points {
		copy(b[8+3*i:], p[:])
	}
	b[56], b[57] = angleBytes(f.end, f.endHigh)
	var sum uint32
	for _, v := range b[:58] {
		sum += uint32(v)
	}
	binary.LittleEndian.PutUint16(b[58:], uint16(int(sum)+f.crcDelta))
	return b
}

// distBytes returns the low and high byte of a raw distance field (the unit is 0.1 mm; the top two bits of the high byte are not part of the distance).
func distBytes(raw uint16) [3]byte { return [3]byte{byte(raw), byte(raw >> 8), 0} }

// rng is xorshift32: integer arithmetic only, so the streams are the same on every architecture.
type rng uint32

func (r *rng) next() uint32 {
	x := uint32(*r)
	x ^= x << 13
	x ^= x >> 17
	x ^= x << 5
	*r = rng(x)
	return x
}

// slices returns n frames whose start angles step by stepRaw (in 0.01 degrees) from firstRaw, each spanning spanRaw, and with distances and intensities
// from the generator.
func slices(r *rng, n int, firstRaw, stepRaw, spanRaw uint16) []testFrame {
	var out []testFrame
	for i := 0; i < n; i++ {
		f := testFrame{speed: uint16(0x0140 + i), start: firstRaw + uint16(i)*stepRaw, end: firstRaw + uint16(i)*stepRaw + spanRaw}
		for j := range f.points {
			p := distBytes(uint16(r.next()) & 0x3FFF)
			p[2] = byte(r.next())
			f.points[j] = p
		}
		out = append(out, f)
	}
	return out
}

// join concatenates the frames' bytes.
func join(frames []testFrame) []byte {
	var out []byte
	for _, f := range frames {
		out = append(out, f.bytes()...)
	}
	return out
}

type goldenScenario struct {
	name string
	// stream is what the serial port delivers, in chunks of chunk bytes (0: all at once). errAt, when positive, makes the read after that many reads
	// return an error that is not the end of the stream.
	stream []byte
	chunk  int
	errAt  int
	// maxPoints is the capacity of the device (0: 2048).
	maxPoints int
	// noCallback leaves OnRead unset.
	noCallback bool
	// motor puts a motor on the device: motorCalibrating has it measure the point counts, motorPID has it steer toward targetPoints. The duty the PID
	// computes depends on the time between rotations, so only whether the motor was set (and, for the extreme targets, to what) is recorded.
	motor        int
	targetPoints int
	// direct, when set, replaces the stream: each element is handed to consumeMeasurement as it is.
	direct [][]byte
}

// chunks splits the stream into the reads the scenario describes.
func (s goldenScenario) chunks() [][]byte {
	if s.chunk <= 0 || len(s.stream) == 0 {
		if len(s.stream) == 0 {
			return nil
		}
		return [][]byte{s.stream}
	}
	var out [][]byte
	for i := 0; i < len(s.stream); i += s.chunk {
		j := i + s.chunk
		if j > len(s.stream) {
			j = len(s.stream)
		}
		out = append(out, s.stream[i:j])
	}
	return out
}

const (
	motorNone = iota
	motorCalibrating
	motorPID
)

// stubPWM counts what the device sets.
type stubPWM struct {
	calls int
	last  float32
}

func (m *stubPWM) Set(duty float32) error       { m.calls++; m.last = duty; return nil }
func (m *stubPWM) SetMicroseconds(uint32) error { return nil }
func (m *stubPWM) Stop() error                  { return nil }

func goldenScenarios() []goldenScenario {
	var sc []goldenScenario
	add := func(s goldenScenario) { sc = append(sc, s) }

	// Whole rotations: 15 slices of 16 points, from 0 to 240 degrees (the angle field reaches 245.75 degrees at most), clean.
	base := func(seed uint32, n int) []byte {
		r := rng(seed)
		return join(slices(&r, n, 0x2000, 0x0640, 0x0640))
	}
	for _, n := range []int{1, 14, 15, 16, 29, 30, 31, 45} {
		add(goldenScenario{name: fmt.Sprintf("slices_%d", n), stream: base(1, n)})
	}

	// The same stream delivered in reads of every size: a frame is split anywhere, several frames arrive in one read, a read is 1000 bytes.
	for _, c := range []int{1, 2, 3, 7, 13, 29, 30, 31, 58, 59, 60, 61, 62, 119, 120, 121, 500, 1000, 1023, 1024, 1025} {
		add(goldenScenario{name: fmt.Sprintf("chunk_%d", c), stream: base(2, 31), chunk: c})
	}

	// Start and end angles: the field has 15 bits and the offset 0x2000 (0 degrees); the start above the end wraps through 360 degrees, equal ones span
	// nothing, and the top bit of the high byte is not part of the angle.
	starts := []uint16{0x0000, 0x0001, 0x1FFF, 0x2000, 0x2001, 0x2100, 0x3000, 0x7FFE, 0x7FFF}
	ends := []uint16{0x0000, 0x1000, 0x1FFF, 0x2000, 0x2800, 0x7FFF}
	for _, st := range starts {
		for _, en := range ends {
			f := testFrame{speed: 300, start: st, end: en}
			for j := range f.points {
				f.points[j] = distBytes(uint16(1000 + 7*j))
			}
			var frames []testFrame
			for i := 0; i < 15; i++ {
				frames = append(frames, f)
			}
			add(goldenScenario{name: fmt.Sprintf("angles_start_%04x_end_%04x", st, en), stream: join(frames)})
		}
	}
	for _, st := range []uint16{0x2000, 0x2640, 0x7FFF} {
		f := testFrame{speed: 300, start: st, end: st + 0x0640, startHigh: true, endHigh: true}
		for j := range f.points {
			f.points[j] = distBytes(uint16(2000 + 11*j))
		}
		var frames []testFrame
		for i := 0; i < 15; i++ {
			frames = append(frames, f)
		}
		add(goldenScenario{name: fmt.Sprintf("angles_top_bit_set_start_%04x", st), stream: join(frames)})
		g := f
		g.endHigh = false
		frames = frames[:0]
		for i := 0; i < 15; i++ {
			frames = append(frames, g)
		}
		add(goldenScenario{name: fmt.Sprintf("angles_top_bit_on_start_only_%04x", st), stream: join(frames)})
	}
	// An angle that lands exactly on 0 and on 360: the start 0 degrees with a step that returns to it.
	for i, span := range []uint16{0x0000, 0x0010, 0x0640, 0x4650 - 0x2000, 0x5E40 - 0x2000} {
		f := testFrame{speed: 300, start: 0x2000, end: 0x2000 + span}
		for j := range f.points {
			f.points[j] = distBytes(uint16(500 + j))
		}
		var frames []testFrame
		for k := 0; k < 15; k++ {
			frames = append(frames, f)
		}
		add(goldenScenario{name: fmt.Sprintf("angles_from_zero_span_%d", i), stream: join(frames)})
	}

	// Distances: every value at the edges of the 14-bit field, the two bits above it set, and the intensity (not used) at its edges.
	var edge testFrame
	edge.speed = 0xFFFF
	raws := []uint16{0x0000, 0x0001, 0x00FF, 0x0100, 0x3FFE, 0x3FFF, 0x4000, 0x4001, 0x7FFF, 0x8000, 0xBFFF, 0xC000, 0xC001, 0xFFFE, 0xFFFF, 0x1234}
	for j := range edge.points {
		edge.points[j] = distBytes(raws[j])
		edge.points[j][2] = []byte{0x00, 0x01, 0x7F, 0x80, 0xFF}[j%5]
	}
	edge.start, edge.end = 0x2000, 0x2640
	var edgeFrames []testFrame
	for i := 0; i < 15; i++ {
		edgeFrames = append(edgeFrames, edge)
	}
	add(goldenScenario{name: "distances_edges", stream: join(edgeFrames)})
	r := rng(77)
	add(goldenScenario{name: "distances_random_30_slices", stream: join(slices(&r, 30, 0x2000, 0x0640, 0x0640))})
	// A point's bytes are read from the right offset: every point has its own distance, and a different one in the next frame.
	var offsetFrames []testFrame
	for i := 0; i < 15; i++ {
		f := testFrame{speed: uint16(i), start: 0x2000 + uint16(i)*0x0100, end: 0x2000 + uint16(i)*0x0100 + 0x0100}
		for j := range f.points {
			f.points[j] = distBytes(uint16(100*(i+1) + j))
			f.points[j][2] = byte(200 + j)
		}
		offsetFrames = append(offsetFrames, f)
	}
	add(goldenScenario{name: "offsets_distinct_values", stream: join(offsetFrames)})

	// The checksum, and the other tests of a frame: a flipped bit anywhere, a checksum off by one, two bytes swapped (the sum is the same, so the frame
	// passes), a type and a count other than the protocol's.
	good := func() []testFrame { rr := rng(9); return slices(&rr, 16, 0x2000, 0x0640, 0x0640) }
	for _, pos := range []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 30, 55, 56, 57, 58, 59} {
		frames := good()
		b := join(frames)
		at := 5*testFrameSize + pos
		b[at] ^= 0x04
		add(goldenScenario{name: fmt.Sprintf("flip_bit_in_frame_5_byte_%d", pos), stream: b})
	}
	for _, d := range []int{-2, -1, 1, 2, 256, -256, 65536} {
		frames := good()
		frames[3].crcDelta = d
		add(goldenScenario{name: fmt.Sprintf("checksum_off_by_%d", d), stream: join(frames)})
	}
	{
		b := join(good())
		at := 4 * testFrameSize
		b[at+10], b[at+11] = b[at+11], b[at+10] // the sum is unchanged
		add(goldenScenario{name: "bytes_swapped_same_sum", stream: b})
		c := join(good())
		c[at+10]++
		c[at+11]--
		add(goldenScenario{name: "bytes_changed_same_sum", stream: c})
	}
	for _, typ := range []byte{0x00, 0x22, 0x24, 0xFF} {
		frames := good()
		frames[2].typ = typ
		add(goldenScenario{name: fmt.Sprintf("type_%02x", typ), stream: join(frames)})
	}
	for _, cnt := range []byte{0x01, 0x0F, 0x11, 0xFF} {
		frames := good()
		frames[2].count = cnt
		add(goldenScenario{name: fmt.Sprintf("count_%02x", cnt), stream: join(frames)})
	}
	for k := 0; k < 4; k++ { // k bad frames in a row, before the 15 good ones
		var frames []testFrame
		rr := rng(30)
		frames = append(frames, slices(&rr, k, 0x2000, 0x0640, 0x0640)...)
		for i := range frames {
			frames[i].crcDelta = 1
		}
		frames = append(frames, slices(&rr, 15, 0x2000, 0x0640, 0x0640)...)
		add(goldenScenario{name: fmt.Sprintf("bad_frames_before_rotation_%d", k), stream: join(frames)})
		add(goldenScenario{name: fmt.Sprintf("bad_frames_before_rotation_%d_chunk_7", k), stream: join(frames), chunk: 7})
	}

	// Garbage between and around frames: the decoder resynchronizes on the next 55 AA; false headers inside the garbage are skipped; a frame cut at the
	// end of the stream is not emitted.
	garbages := [][]byte{
		{0x00},
		{0x55},
		{0xAA},
		{0xAA, 0x55},
		{0x55, 0x55, 0xAA},
		{0x55, 0xAA},
		{0x55, 0xAA, 0x23},
		{0x55, 0xAA, 0x23, 0x10},
		{0x55, 0xAA, 0x23, 0x10, 0x01, 0x02, 0x03, 0x04, 0x05},
		{0x55, 0xAA, 0x24, 0x10, 0x00},
		{0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F},
	}
	for gi, g := range garbages {
		for _, c := range []int{0, 5} {
			b := append(append([]byte{}, g...), join(good())...)
			add(goldenScenario{name: fmt.Sprintf("garbage_before_%d_chunk_%d", gi, c), stream: b, chunk: c})
		}
		b := join(good()[:8])
		b = append(b, g...)
		b = append(b, join(good()[8:])...)
		add(goldenScenario{name: fmt.Sprintf("garbage_between_%d", gi), stream: b})
		add(goldenScenario{name: fmt.Sprintf("garbage_after_%d", gi), stream: append(join(good()), g...)})
	}
	add(goldenScenario{name: "garbage_only_long", stream: bytesOf(0x5A, 3000)})
	add(goldenScenario{name: "garbage_55_55_55", stream: bytesOf(0x55, 200)})
	for _, cut := range []int{1, 2, 3, 30, 58, 59} {
		b := join(good())
		add(goldenScenario{name: fmt.Sprintf("stream_cut_%d_bytes_short", cut), stream: b[:len(b)-cut]})
	}
	add(goldenScenario{name: "empty_stream"})
	add(goldenScenario{name: "frame_embedded_in_garbage_bytes", stream: append(append(bytesOf(0x55, 59), join(good()[:2])...), bytesOf(0xAA, 61)...), chunk: 11})

	// The capacity: the write index reaching it throws the rotation away (16 points a slice, 240 a rotation).
	for _, mp := range []int{1, 15, 16, 17, 100, 239, 240, 241, 256} {
		add(goldenScenario{name: fmt.Sprintf("max_points_%d", mp), stream: base(5, 31), maxPoints: mp})
		add(goldenScenario{name: fmt.Sprintf("max_points_%d_chunk_61", mp), stream: base(5, 31), maxPoints: mp, chunk: 61})
	}
	add(goldenScenario{name: "motor_calibrating", stream: base(7, 46), motor: motorCalibrating, chunk: 97})
	add(goldenScenario{name: "motor_calibrating_partial", stream: base(7, 14), motor: motorCalibrating})
	add(goldenScenario{name: "motor_pid_target_above", stream: base(7, 46), motor: motorPID, targetPoints: 100000, chunk: 97})
	add(goldenScenario{name: "motor_pid_target_below", stream: base(7, 46), motor: motorPID, targetPoints: 1, chunk: 97})
	add(goldenScenario{name: "motor_pid_no_target", stream: base(7, 46), motor: motorPID, targetPoints: 0})
	add(goldenScenario{name: "no_callback", stream: base(6, 31), noCallback: true})
	add(goldenScenario{name: "error_in_the_middle", stream: base(6, 31), chunk: 100, errAt: 5})
	add(goldenScenario{name: "error_first", stream: base(6, 16), chunk: 100, errAt: 1})

	// consumeMeasurement itself, handed data of every length: the frame's bytes after the header (type to end angle, 56 bytes), a shorter one is dropped.
	one := testFrame{speed: 600, start: 0x2100, end: 0x2400}
	for j := range one.points {
		one.points[j] = distBytes(uint16(1500 + 3*j))
	}
	body := one.bytes()[2:58]
	for _, n := range []int{0, 1, 2, 5, 55, 56} {
		add(goldenScenario{name: fmt.Sprintf("direct_length_%d", n), direct: [][]byte{body[:n]}})
	}
	long := append(append([]byte{}, body...), 0xEE, 0xEE, 0xEE, 0xEE)
	add(goldenScenario{name: "direct_length_60_with_trailer", direct: [][]byte{long}})
	var fifteen [][]byte
	for i := 0; i < 16; i++ {
		fifteen = append(fifteen, body)
	}
	add(goldenScenario{name: "direct_sixteen_slices", direct: fifteen})
	add(goldenScenario{name: "direct_short_between_slices", direct: append(append(append([][]byte{}, fifteen[:7]...), body[:20]), fifteen[7:]...)})
	return sc
}

func bytesOf(v byte, n int) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = v
	}
	return b
}

// scriptedSerial returns the chunks one per read (a chunk longer than the buffer is returned in pieces), then io.EOF. before is called at the start of
// every read: the state then is the state after the previous one.
type scriptedSerial struct {
	chunks [][]byte
	pos    int // in the current chunk
	reads  int
	errAt  int
	before func()
}

func (s *scriptedSerial) Read(p []byte) (int, error) {
	s.before()
	s.reads++
	if s.errAt > 0 && s.reads == s.errAt {
		return 0, errors.New("transient")
	}
	if len(s.chunks) == 0 {
		return 0, io.EOF
	}
	n := copy(p, s.chunks[0][s.pos:])
	s.pos += n
	if s.pos >= len(s.chunks[0]) {
		s.chunks = s.chunks[1:]
		s.pos = 0
	}
	return n, nil
}

func (s *scriptedSerial) Write(p []byte) (int, error) { return len(p), nil }
func (s *scriptedSerial) Buffered() int               { return 0 }

type goldenTrace struct {
	reads    int
	discrete []string    // after every read: a short hash of the integers of the state and the distances written
	floating [][]float64 // the angles recorded: each row is a label (the number of the scan, -1 for the one in progress) and the angles
}

// snapshotInts hashes the integers of the device's state and the distances written so far (as float32 bits).
func snapshotInts(d *Device, scans int) string {
	var b []byte
	put := func(v int) { b = binary.LittleEndian.AppendUint64(b, uint64(int64(v))) }
	put(len(d.buf))
	put(d.slicesInRotate)
	put(d.writeIdx)
	put(d.count)
	put(scans)
	put(len(d.mat2xN[0]))
	put(len(d.mat2xN[1]))
	for i := 0; i < d.writeIdx && i < len(d.mat2xN[0]); i++ {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(d.mat2xN[0][i]))
	}
	b = append(b, d.buf...)
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])[:8]
}

func anglesOf(row []float32, n int) []float64 {
	var out []float64
	for i := 0; i < n && i < len(row); i += goldenAngleStride {
		out = append(out, float64(row[i]))
	}
	if n > 0 && n <= len(row) && (n-1)%goldenAngleStride != 0 {
		out = append(out, float64(row[n-1]))
	}
	return out
}

func quietLogs(t testing.TB) {
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(io.Discard, &slog.HandlerOptions{Level: slog.LevelError + 1})))
	t.Cleanup(func() { slog.SetDefault(old) })
}

// runGolden feeds the scenario to a device through its read loop, and returns the traces.
func runGolden(t testing.TB, sc goldenScenario) goldenTrace {
	quietLogs(t)
	maxPoints := sc.maxPoints
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	tr := goldenTrace{}
	scans := 0
	var d *Device
	ser := &scriptedSerial{chunks: sc.chunks(), errAt: sc.errAt}
	var motor *stubPWM
	switch sc.motor {
	case motorNone:
		d = New(ctx, ser, nil, 0, maxPoints)
	case motorCalibrating:
		motor = &stubPWM{}
		d = New(ctx, ser, motor, 0, maxPoints)
		d.calibrating = true
	case motorPID:
		motor = &stubPWM{}
		d = New(ctx, ser, motor, sc.targetPoints, maxPoints)
		d.initPID()
	}
	record := func() {
		s := snapshotInts(d, scans)
		if motor != nil {
			s += fmt.Sprintf("/%d,%d,%d,%g", d.minPoints, d.maxPoints, motor.calls, motor.last)
		}
		tr.discrete = append(tr.discrete, s)
	}
	ser.before = record
	if !sc.noCallback {
		d.OnRead(func(m matTypes.Matrix) {
			scans++
			cols := m.Cols()
			tr.discrete = append(tr.discrete, fmt.Sprintf("scan%d:%d", scans, cols))
			view := m.View().(mat.Matrix)
			tr.discrete = append(tr.discrete, distHash(view[0][:cols]))
			tr.floating = append(tr.floating, append([]float64{float64(scans)}, anglesOf(view[1], cols)...))
		})
	}
	if sc.direct != nil {
		for _, data := range sc.direct {
			d.consumeMeasurement(data)
			record()
		}
	} else {
		d.readLoop()
		record()
	}
	tr.reads = len(tr.discrete)
	tr.floating = append(tr.floating, append([]float64{-1}, anglesOf(d.backing[d.maxSamples:], d.writeIdx)...))
	return tr
}

// distHash hashes a row of distances as float32 bits.
func distHash(row []float32) string {
	h := sha256.New()
	var b [4]byte
	for _, v := range row {
		binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
		h.Write(b[:])
	}
	return hex.EncodeToString(h.Sum(nil))[:8]
}

func goldenFloatLines(name string, rows [][]float64) []string {
	var out []string
	for _, r := range rows {
		s := []string{name, strconv.Itoa(int(r[0]))}
		for _, v := range r[1:] {
			s = append(s, strconv.FormatFloat(v, 'f', 4, 64))
		}
		out = append(out, strings.Join(s, " "))
	}
	return out
}

func readGolden(path string) map[string][]string {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	out := map[string][]string{}
	for _, ln := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		if f := strings.Fields(ln); len(f) >= 2 && !strings.HasPrefix(ln, "#") {
			out[f[0]] = append(out[f[0]], strings.Join(f[1:], " "))
		}
	}
	return out
}

func TestMeasurementGolden(t *testing.T) {
	update := os.Getenv("XWPFTB_GOLDEN_UPDATE") != ""
	discretePath := filepath.Join("testdata", "golden_discrete.txt")
	floatPath := filepath.Join("testdata", "golden_float.txt")
	wantDiscrete := readGolden(discretePath)
	wantFloat := readGolden(floatPath)
	var discreteLines, floatLines []string
	names := map[string]bool{}
	for _, sc := range goldenScenarios() {
		require.False(t, names[sc.name], "duplicate scenario %s", sc.name)
		names[sc.name] = true
		tr := runGolden(t, sc)
		discreteLines = append(discreteLines, fmt.Sprintf("%s %s", sc.name, strings.Join(tr.discrete, " ")))
		fl := goldenFloatLines(sc.name, tr.floating)
		floatLines = append(floatLines, fl...)
		if update {
			continue
		}
		if rows, ok := wantDiscrete[sc.name]; !ok {
			t.Errorf("%s: no discrete golden for this scenario", sc.name)
		} else if got := strings.Join(tr.discrete, " "); got != rows[0] {
			g, w := strings.Fields(got), strings.Fields(rows[0])
			at := 0
			for at < len(g) && at < len(w) && g[at] == w[at] {
				at++
			}
			t.Errorf("%s: %d records, golden %d; first difference at record %d: %q, golden %q", sc.name, len(g), len(w), at, at2(g, at), at2(w, at))
		}
		w := wantFloat[sc.name]
		if len(w) != len(tr.floating) {
			t.Errorf("%s: %d angle rows, golden has %d", sc.name, len(tr.floating), len(w))
			continue
		}
		for i, row := range tr.floating {
			f := strings.Fields(w[i])
			if len(f) != len(row) || f[0] != strconv.Itoa(int(row[0])) {
				t.Errorf("%s: angle row %d has %d values, golden %q", sc.name, i, len(row)-1, w[i])
				break
			}
			for j := 1; j < len(row); j++ {
				g, err := strconv.ParseFloat(f[j], 64)
				require.NoError(t, err)
				if math.Abs(row[j]-g) > goldenAngleTol {
					t.Errorf("%s: scan %v point %d: angle %.4f, golden %.4f", sc.name, row[0], (j-1)*goldenAngleStride, row[j], g)
					break
				}
			}
		}
	}
	if update {
		require.NoError(t, os.MkdirAll("testdata", 0o755))
		hdr := "# written by XWPFTB_GOLDEN_UPDATE=1 go test -run TestMeasurementGolden (see measurement_golden_test.go)\n"
		require.NoError(t, os.WriteFile(discretePath, []byte(hdr+"# one line per scenario: after every read a hash of the integer state and the distances written; scanN:columns and a hash of the distances for every scan delivered\n"+strings.Join(discreteLines, "\n")+"\n"), 0o644))
		require.NoError(t, os.WriteFile(floatPath, []byte(hdr+"# one line per scan: scenario, scan number (-1: the scan in progress at the end), then every third angle and the last, in degrees\n"+strings.Join(floatLines, "\n")+"\n"), 0o644))
		return
	}
	var golden []string
	for n := range wantDiscrete {
		golden = append(golden, n)
	}
	sort.Strings(golden)
	for _, n := range golden {
		if !names[n] {
			t.Errorf("golden has scenario %q that the test no longer runs", n)
		}
	}
}

func at2(s []string, i int) string {
	if i < len(s) {
		return s[i]
	}
	return "<end>"
}

// measurementAllocs is the number of allocations one frame costs through consumeOneFrame, as measured on the code before consumeMeasurement was split:
// the split must not add any.
const measurementAllocs = 9

// TestMeasurementAllocationsDoNotGrow runs a whole slice through consumeOneFrame, and counts the allocations.
func TestMeasurementAllocationsDoNotGrow(t *testing.T) {
	quietLogs(t)
	r := rng(3)
	frame := slices(&r, 1, 0x2000, 0x0640, 0x0640)[0].bytes()
	d := New(context.Background(), nil, nil, 0, 4096)
	d.OnRead(func(matTypes.Matrix) {})
	allocs := testing.AllocsPerRun(50, func() {
		d.buf = append(d.buf[:0], frame...)
		d.consumeOneFrame()
	})
	t.Logf("allocations per frame: %v", allocs)
	require.LessOrEqual(t, int(allocs), measurementAllocs)
}

// TestGoldenReaches checks that the scenarios as a whole deliver scans of every kind the decoder can: with the wrap of an angle, with the distance limits.
func TestGoldenReaches(t *testing.T) {
	scans, wrapped, dropped := 0, 0, 0
	for _, sc := range goldenScenarios() {
		tr := runGolden(t, sc)
		for _, r := range tr.floating {
			if r[0] > 0 {
				scans++
				for _, a := range r[1:] {
					if a > 359 || a < 1 {
						wrapped++
						break
					}
				}
			}
		}
		if len(sc.stream) > 0 && len(tr.floating) == 1 {
			dropped++
		}
	}
	require.Greater(t, scans, 100)
	require.Greater(t, wrapped, 10)
	require.Greater(t, dropped, 10)
	t.Logf("scans over all scenarios: %d, near the wrap of the angle: %d; scenarios that delivered none: %d", scans, wrapped, dropped)
}
