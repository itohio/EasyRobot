//go:build integration

package link

import (
	"context"
	"io"
	"sort"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/protobuf/proto"

	types "github.com/itohio/EasyRobot/types/control"
)

// What a 12-angle DIRECT message costs through dndm/edge, on the host. These are measurements, not tests: run them with
//
//	go test -tags integration -run '^$' -bench Direct12 -benchmem ./drivers/manipulator/link
//	go test -tags integration -run TestDirect12RoundTrip -v ./drivers/manipulator/link

const (
	// roundTrips is how many sequential round trips the latency test times, after warmup.
	roundTrips = 5000
	// warmup is how many are run first and dropped.
	warmup = 200
)

// directMessage is the gait host's message: 12 joint angles for a 12-servo arm in DIRECT mode.
func directMessage() *types.ManipulatorTarget {
	angles := make([]float32, MaxServosForTest)
	for i := range angles {
		angles[i] = 90 + float32(i)*1.5
	}
	return &types.ManipulatorTarget{Mode: types.ManipulatorMode_MANIPULATOR_MODE_DIRECT, JointAngles: angles}
}

// state12 is the arm's state for 12 servos: 12 angles and 12 velocities.
func state12() *types.ManipulatorState {
	s := &types.ManipulatorState{Timestamp: 1700000000000000000}
	for i := 0; i < MaxServosForTest; i++ {
		s.JointAngles = append(s.JointAngles, 90+float32(i))
		s.JointVelocities = append(s.JointVelocities, float32(i))
	}
	return s
}

// MaxServosForTest is the 12 servos of a gait robot.
const MaxServosForTest = 12

// countingRW counts the bytes written through it, in frames (one Write is one frame).
type countingRW struct {
	io.ReadWriter
	frames, bytes atomic.Int64
	last          atomic.Pointer[[]byte]
}

func (c *countingRW) Write(p []byte) (int, error) {
	c.frames.Add(1)
	c.bytes.Add(int64(len(p)))
	cp := append([]byte(nil), p...)
	c.last.Store(&cp)
	return c.ReadWriter.Write(p)
}

// edgePair is a host and an edge arm joined by the two ends of a line. The host end is counted.
type edgePair struct {
	h       *host
	arm     *Arm
	hostEnd *countingRW
	armEnd  *countingRW
	// closeLine closes both ends of the line.
	closeLine func()
}

// close ends the pair: the line first, because a node waits for its pending read when it is closed.
func (p *edgePair) close() {
	p.closeLine()
	p.arm.Node.Close()
	p.h.router.Close()
}

func newEdgePair(tb testing.TB, ctx context.Context, hostRW, devRW io.ReadWriter, closeLine func()) *edgePair {
	tb.Helper()
	counted := &countingRW{ReadWriter: hostRW}
	armCounted := &countingRW{ReadWriter: devRW}
	arm, err := Open(armCounted, "easyrobot.manipulator", armPath)
	if err != nil {
		tb.Fatal(err)
	}
	h, err := newHost(ctx, counted)
	if err != nil {
		tb.Fatal(err)
	}
	return &edgePair{h: h, arm: arm, hostEnd: counted, armEnd: armCounted, closeLine: closeLine}
}

// sendTarget sends m from the host until the arm's interest has crossed the line, then returns what the arm received.
func (p *edgePair) link(tb testing.TB, ctx context.Context, m *types.ManipulatorTarget) {
	tb.Helper()
	hostSendUntilLinked(tb, ctx, p.h.target, m)
	<-p.arm.Target.C()
	state := armState()
	deadline := time.Now().Add(linkDeadline)
	for {
		if err := p.arm.State.Send(state); err == nil {
			break
		}
		if time.Now().After(deadline) {
			tb.Fatal("the host's state interest never crossed the line")
		}
		time.Sleep(linkPoll)
	}
	<-p.h.state.C()
}

func bufferedPair(tb testing.TB, ctx context.Context) *edgePair {
	hostRW, devRW := newSerialLine()
	return newEdgePair(tb, ctx, hostRW, devRW, func() { hostRW.Close(); devRW.Close() })
}

// BenchmarkDirect12Encode is the encode half alone: a 12-angle target to protobuf bytes.
func BenchmarkDirect12Encode(b *testing.B) {
	m := directMessage()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if _, err := proto.Marshal(m); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkDirect12Decode is the decode half alone.
func BenchmarkDirect12Decode(b *testing.B) {
	raw, err := proto.Marshal(directMessage())
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		var m types.ManipulatorTarget
		if err := proto.Unmarshal(raw, &m); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkDirect12HostToArm is one message end to end through the edge, in memory: the host's Send (encode, frame, write)
// and the arm's receive (read, decode, deliver on its channel), one at a time. Allocations are both sides' together.
func BenchmarkDirect12HostToArm(b *testing.B) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	p := bufferedPair(b, ctx)
	defer p.close()
	m := directMessage()
	p.link(b, ctx, m)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := p.h.target.Send(ctx, m); err != nil {
			b.Fatal(err)
		}
		<-p.arm.Target.C()
	}
}

// BenchmarkDirect12ArmReceive is the arm's receive alone: the frame the host wrote is written to the arm's end of the line
// again and again, and the arm reads, decodes and delivers it. Allocations are the arm's (the replay allocates nothing).
func BenchmarkDirect12ArmReceive(b *testing.B) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	hostRW, devRW := newSerialLine()
	p := newEdgePair(b, ctx, hostRW, devRW, func() { hostRW.Close(); devRW.Close() })
	defer p.close()
	m := directMessage()
	p.link(b, ctx, m)
	if err := p.h.target.Send(ctx, m); err != nil {
		b.Fatal(err)
	}
	<-p.arm.Target.C()
	frame := *p.hostEnd.last.Load()
	b.ReportMetric(float64(len(frame)), "frame-bytes")
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := hostRW.w.Write(frame); err != nil {
			b.Fatal(err)
		}
		<-p.arm.Target.C()
	}
}

// percentiles of a sorted sample.
func percentile(sorted []time.Duration, q float64) time.Duration {
	return sorted[int(float64(len(sorted)-1)*q)]
}

// roundTrip times the host's DIRECT message out and the arm's state back, sequentially, and returns the sorted samples.
func roundTrip(t *testing.T, p *edgePair, ctx context.Context) []time.Duration {
	t.Helper()
	m := directMessage()
	state := state12()
	p.link(t, ctx, m)
	samples := make([]time.Duration, 0, roundTrips)
	for i := 0; i < warmup+roundTrips; i++ {
		t0 := time.Now()
		if err := p.h.target.Send(ctx, m); err != nil {
			t.Fatal(err)
		}
		<-p.arm.Target.C()
		if err := p.arm.State.Send(state); err != nil {
			t.Fatal(err)
		}
		<-p.h.state.C()
		if i >= warmup {
			samples = append(samples, time.Since(t0))
		}
	}
	sort.Slice(samples, func(i, j int) bool { return samples[i] < samples[j] })
	return samples
}

func report(t *testing.T, name string, s []time.Duration, hostFrame, armFrame int64) {
	t.Helper()
	t.Logf("%s: %d round trips of a 12-angle DIRECT message out and a state back: p50 %v, p90 %v, p99 %v, max %v; host frame (DIRECT message) %d B, arm frame (12-joint state) %d B",
		name, len(s), percentile(s, 0.5), percentile(s, 0.9), percentile(s, 0.99), s[len(s)-1], hostFrame, armFrame)
}

// TestDirect12RoundTrip measures the host's round trip: in memory, and over a pty when the host has one.
func TestDirect12RoundTrip(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	p := bufferedPair(t, ctx)
	s := roundTrip(t, p, ctx)
	p.close()
	report(t, "in memory", s, lastFrameLen(p.hostEnd), lastFrameLen(p.armEnd))

	master, slave := ptyPair(t)
	q := newEdgePair(t, ctx, master, slave, func() {})
	s = roundTrip(t, q, ctx)
	report(t, "pty", s, lastFrameLen(q.hostEnd), lastFrameLen(q.armEnd))
	// The pty pair is not closed: a Close on either end waits for the read pending on it, and a read on a pty ends only when
	// the other end closes. The process ends with the test.
}

func lastFrameLen(c *countingRW) int64 { return int64(len(*c.last.Load())) }
