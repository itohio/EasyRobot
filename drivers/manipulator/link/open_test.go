package link

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"runtime/pprof"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/itohio/dndm"
	"github.com/itohio/dndm/edge"
	"github.com/itohio/dndm/endpoint/remote"
	"github.com/itohio/dndm/network/stream"
	"github.com/itohio/dndm/x/bus"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"

	types "github.com/itohio/EasyRobot/types/control"
)

const (
	// armPath is the arm's raw-mode intent path, as the firmware registers it.
	armPath = "easyrobot.manipulator.raw"
	// linkDeadline bounds every wait for something to cross the line.
	linkDeadline = 5 * time.Second
	// linkPoll is the polling period of those waits.
	linkPoll = 5 * time.Millisecond
	// sendDeadline bounds a Send, which never waits: one that takes longer blocked.
	sendDeadline = time.Second

	// The Container arm's remote endpoint settings, as the firmware had them before the edge.
	queueSize   = 10
	pingEvery   = 10 * time.Second
	pingTimeout = 3 * time.Second
)

// buffer is one direction of a serial line: a Write returns at once and a Read waits for bytes, as on a UART with a
// FIFO. An io.Pipe would block the writer until the other end reads, which no serial port does.
type buffer struct {
	mu     sync.Mutex
	ready  *sync.Cond
	data   []byte
	closed bool
}

func newBuffer() *buffer {
	b := &buffer{}
	b.ready = sync.NewCond(&b.mu)
	return b
}

func (b *buffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		return 0, io.ErrClosedPipe
	}
	b.data = append(b.data, p...)
	b.ready.Broadcast()
	return len(p), nil
}

func (b *buffer) Read(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	for len(b.data) == 0 && !b.closed {
		b.ready.Wait()
	}
	if len(b.data) == 0 {
		return 0, io.EOF
	}
	n := copy(p, b.data)
	b.data = b.data[n:]
	return n, nil
}

func (b *buffer) close() {
	b.mu.Lock()
	b.closed = true
	b.mu.Unlock()
	b.ready.Broadcast()
}

// serialLine is one end of an in-memory serial line.
type serialLine struct {
	r, w *buffer
}

func (l serialLine) Read(p []byte) (int, error)  { return l.r.Read(p) }
func (l serialLine) Write(p []byte) (int, error) { return l.w.Write(p) }
func (l serialLine) Close() error {
	l.r.close()
	l.w.close()
	return nil
}

func newSerialLine() (host, device serialLine) {
	h2d, d2h := newBuffer(), newBuffer()
	return serialLine{r: d2h, w: h2d}, serialLine{r: h2d, w: d2h}
}

// tap records each Write the arm makes: one is one frame.
type tap struct {
	io.ReadWriter
	mu     sync.Mutex
	frames [][]byte
}

func (t *tap) Write(p []byte) (int, error) {
	t.mu.Lock()
	t.frames = append(t.frames, append([]byte(nil), p...))
	t.mu.Unlock()
	return t.ReadWriter.Write(p)
}

// Close closes the line under the tap, as a node closing its link does: a node whose link is not a Closer waits for a
// pending Read to return instead.
func (t *tap) Close() error {
	if c, ok := t.ReadWriter.(io.Closer); ok {
		return c.Close()
	}
	return nil
}

func (t *tap) count() int {
	t.mu.Lock()
	defer t.mu.Unlock()
	return len(t.frames)
}

func (t *tap) from(n int) [][]byte {
	t.mu.Lock()
	defer t.mu.Unlock()
	return append([][]byte(nil), t.frames[n:]...)
}

// host is the host side as cmd/manipulator builds it: a Router over a remote endpoint on a stream, with a state
// consumer and a config and a target producer.
type host struct {
	router *dndm.Router
	state  *bus.Consumer[*types.ManipulatorState]
	config *bus.Producer[*types.ManipulatorConfig]
	target *bus.Producer[*types.ManipulatorTarget]
}

func newHost(ctx context.Context, rw io.ReadWriter) (*host, error) {
	return newHostAt(ctx, rw, armPath)
}

// newHostAt is newHost with the arm's routes under path instead of armPath.
func newHostAt(ctx context.Context, rw io.ReadWriter, path string) (*host, error) {
	self, err := dndm.PeerFromString("serial:///easyrobot.host")
	if err != nil {
		return nil, err
	}
	peer, err := dndm.PeerFromString("serial:///easyrobot.manipulator")
	if err != nil {
		return nil, err
	}
	ep := remote.New(self, stream.NewWithContext(ctx, self, peer, rw, nil), 10, 10*time.Second, 3*time.Second)
	router, err := dndm.New(dndm.WithContext(ctx), dndm.WithQueueSize(10), dndm.WithEndpoint(ep))
	if err != nil {
		return nil, err
	}
	h := &host{router: router}
	// Each route registers over the line and returns once the other end has a matching one: create them side by side.
	var wg sync.WaitGroup
	errs := make([]error, 3)
	wg.Add(3)
	go func() {
		defer wg.Done()
		h.state, errs[0] = bus.NewConsumer[*types.ManipulatorState](ctx, router, path)
	}()
	go func() {
		defer wg.Done()
		h.config, errs[1] = bus.NewProducer[*types.ManipulatorConfig](ctx, router, path+".config")
	}()
	go func() {
		defer wg.Done()
		h.target, errs[2] = bus.NewProducer[*types.ManipulatorTarget](ctx, router, path+".target")
	}()
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("host route %d: %w", i, err)
		}
	}
	return h, nil
}

// connect builds the arm and the host on the two ends of one line, and returns the tap on the arm's end. The edge arm
// registers its routes without waiting, so it is built first and the host after it (a host interest that reaches the
// arm before the arm's route exists is not matched later). The Container arm's routes return only once the host has
// matching ones, so with concurrent=true the two are built side by side.
func connect(t *testing.T, ctx context.Context, concurrent bool, buildArm func(io.ReadWriter) armEnd) (*host, armEnd, *tap) {
	t.Helper()
	hostRW, devRW := newSerialLine()
	t.Cleanup(func() {
		hostRW.Close()
		devRW.Close()
	})
	type result struct {
		h   *host
		err error
	}
	done := make(chan result, 1)
	buildHost := func() {
		h, err := newHost(ctx, hostRW)
		done <- result{h, err}
	}
	tp := &tap{ReadWriter: devRW}
	var arm armEnd
	if concurrent {
		go buildHost()
		arm = buildArm(tp)
	} else {
		arm = buildArm(tp)
		go buildHost()
	}
	r := <-done
	if r.err != nil {
		t.Fatalf("host: %v", r.err)
	}
	t.Cleanup(func() { r.h.router.Close() })
	t.Cleanup(arm.close)
	return r.h, arm, tp
}

// armEnd is what a test needs of an arm, whichever way it is built: send a state, take a config and a target.
type armEnd struct {
	send   func(*types.ManipulatorState) error
	config func() <-chan proto.Message
	target func() <-chan proto.Message
	close  func()
}

// openArm is the arm as the firmware now builds it, on the device end of a line.
func openArm(t *testing.T, rw io.ReadWriter) armEnd {
	t.Helper()
	a, err := Open(rw, "easyrobot.manipulator", armPath)
	if err != nil {
		t.Fatal(err)
	}
	return armEnd{
		send:   a.State.Send,
		config: a.Config.C,
		target: a.Target.C,
		close:  func() { a.Node.Close() },
	}
}

// containerArm is the arm as the firmware built it before: a Router over a Container holding one remote endpoint on the
// stream, with a bus producer and two bus consumers. It is the reference the wire is compared with.
func containerArm(t *testing.T, ctx context.Context, rw io.ReadWriter) armEnd {
	t.Helper()
	local, err := dndm.PeerFromString("serial:///easyrobot.manipulator")
	if err != nil {
		t.Fatal(err)
	}
	container := dndm.NewContainer("manipulator", queueSize)
	router, err := dndm.New(dndm.WithContext(ctx), dndm.WithQueueSize(queueSize), dndm.WithEndpoint(container))
	if err != nil {
		t.Fatal(err)
	}
	conn := stream.NewWithContext(ctx, local, local, rw, nil)
	if err := container.Add(remote.New(local, conn, queueSize, pingEvery, pingTimeout)); err != nil {
		t.Fatal(err)
	}
	var (
		state  *bus.Producer[*types.ManipulatorState]
		config *bus.Consumer[*types.ManipulatorConfig]
		target *bus.Consumer[*types.ManipulatorTarget]
		wg     sync.WaitGroup
		errs   [3]error
	)
	wg.Add(3)
	go func() {
		defer wg.Done()
		state, errs[0] = bus.NewProducer[*types.ManipulatorState](ctx, router, armPath)
	}()
	go func() {
		defer wg.Done()
		config, errs[1] = bus.NewConsumer[*types.ManipulatorConfig](ctx, router, armPath+".config")
	}()
	go func() {
		defer wg.Done()
		target, errs[2] = bus.NewConsumer[*types.ManipulatorTarget](ctx, router, armPath+".target")
	}()
	wg.Wait()
	if err := errors.Join(errs[:]...); err != nil {
		t.Fatalf("container arm routes: %v", err)
	}
	// The consumers' channels carry the typed message; the test wants proto.Message.
	cfgC := make(chan proto.Message, 1)
	tgtC := make(chan proto.Message, 1)
	go func() {
		for m := range config.C() {
			cfgC <- m
		}
	}()
	go func() {
		for m := range target.C() {
			tgtC <- m
		}
	}()
	return armEnd{
		send: func(m *types.ManipulatorState) error {
			ctx, cancel := context.WithTimeout(ctx, sendDeadline)
			defer cancel()
			return state.Send(ctx, m)
		},
		config: func() <-chan proto.Message { return cfgC },
		target: func() <-chan proto.Message { return tgtC },
		close:  func() { router.Close() },
	}
}

// within runs f and fails the test if it takes longer than sendDeadline.
func within(t *testing.T, what string, f func() error) error {
	t.Helper()
	done := make(chan error, 1)
	go func() { done <- f() }()
	select {
	case err := <-done:
		return err
	case <-time.After(sendDeadline):
		t.Fatalf("%s blocked for more than %v", what, sendDeadline)
		return nil
	}
}

// sendUntilLinked sends state until the host's interest has crossed the line, and returns how many frames the arm had
// written before the successful Send.
func sendUntilLinked(t *testing.T, tp *tap, arm armEnd, state *types.ManipulatorState) (before int) {
	t.Helper()
	deadline := time.Now().Add(linkDeadline)
	for {
		before = tp.count()
		err := within(t, "Send", func() error { return arm.send(state) })
		if err == nil {
			return before
		}
		if time.Now().After(deadline) {
			t.Fatalf("the host's interest never crossed the line: last Send error %v", err)
		}
		time.Sleep(linkPoll)
	}
}

// hostSendUntilLinked sends on a host producer until the arm's interest has crossed the line.
func hostSendUntilLinked[T proto.Message](t *testing.T, ctx context.Context, p *bus.Producer[T], m T) {
	t.Helper()
	deadline := time.Now().Add(linkDeadline)
	for {
		c, cancel := context.WithTimeout(ctx, 100*time.Millisecond)
		err := p.Send(c, m)
		cancel()
		if err == nil {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("the arm's interest never crossed the line: last Send error %v", err)
		}
		time.Sleep(linkPoll)
	}
}

func armState() *types.ManipulatorState {
	return &types.ManipulatorState{JointAngles: []float32{10, 20, 30}, JointVelocities: []float32{1, 2, 3}, Timestamp: 42}
}

func armTarget() *types.ManipulatorTarget {
	return &types.ManipulatorTarget{JointAngles: []float32{45, 90, 135}, DurationMs: 500}
}

func armConfig() *types.ManipulatorConfig {
	return &types.ManipulatorConfig{Motors: []*types.ServoMotorConfig{{Pad: "D8", MinUs: 500, MaxUs: 2500, DefaultUs: 1500, MaxAngle: 180, DefaultAngle: 90}}}
}

// armGoroutines is the goroutine count and the stacks of the goroutines labelled side=arm.
func armGoroutines(t *testing.T) (n int, stacks string) {
	t.Helper()
	var buf bytes.Buffer
	if err := pprof.Lookup("goroutine").WriteTo(&buf, 1); err != nil {
		t.Fatal(err)
	}
	// debug=1 prints one block per distinct stack: "N @ pc pc ...", then "# labels: {...}" if it has labels, then the
	// stack, one "#" line per frame.
	count, size, labelled := 0, 0, false
	sc := bufio.NewScanner(&buf)
	for sc.Scan() {
		s := sc.Text()
		if head, _, ok := strings.Cut(s, " @ "); ok {
			if v, err := strconv.Atoi(head); err == nil {
				size, labelled = v, false
				continue
			}
		}
		if strings.HasPrefix(s, "# labels:") && strings.Contains(s, `"side":"arm"`) {
			labelled = true
			count += size
		}
		if labelled {
			stacks += s + "\n"
		}
	}
	return count, stacks
}

// The arm on a XIAO RP2040 has 264 KiB of RAM and every goroutine costs a stack. With the edge the arm has no Router and
// no Container: its goroutines are the link reader, the registration renewal and one per route the host registers.
// The host here subscribes to the state and publishes the config and the target: 2 + 1 + 2 = 5.
func TestOpenStartsOnlyTheEdgesGoroutines(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	// Only the arm's goroutines carry the label: the host is built outside it.
	h, arm, tp := connect(t, ctx, false, func(rw io.ReadWriter) (a armEnd) {
		pprof.Do(context.Background(), pprof.Labels("side", "arm"), func(context.Context) { a = openArm(t, rw) })
		return a
	})

	sendUntilLinked(t, tp, arm, armState())
	hostSendUntilLinked(t, ctx, h.config, armConfig())
	hostSendUntilLinked(t, ctx, h.target, armTarget())

	const want = 5
	var got int
	var stacks string
	deadline := time.Now().Add(linkDeadline)
	for {
		got, stacks = armGoroutines(t)
		if got == want || time.Now().After(deadline) {
			break
		}
		time.Sleep(linkPoll)
	}
	if got != want {
		t.Fatalf("arm goroutines = %d, want %d:\n%s", got, want, stacks)
	}
	for _, banned := range []string{"dndm.(*Router)", "dndm.(*Container)"} {
		if strings.Contains(stacks, banned) {
			t.Errorf("the arm runs %s:\n%s", banned, stacks)
		}
	}
}

// The arm's control loop must never wait for a host: before the host subscribes, Send drops the state at once.
func TestSendBeforeTheHostSubscribesReturnsErrNoInterest(t *testing.T) {
	_, devRW := newSerialLine()
	defer devRW.Close()
	arm := openArm(t, devRW)
	defer arm.close()

	err := within(t, "Send", func() error { return arm.send(armState()) })
	if !errors.Is(err, edge.ErrNoInterest) {
		t.Fatalf("Send before the host subscribed = %v, want %v", err, edge.ErrNoInterest)
	}
}

// exchange runs the arm's messages through a line with the host unchanged: the arm sends a state, the host sends a config
// and a target. It returns what crossed in each direction and the frame the arm wrote for the state.
func exchange(t *testing.T, concurrent bool, build func(*testing.T, context.Context, io.ReadWriter) armEnd) (state *types.ManipulatorState, config, target proto.Message, stateFrame [][]byte) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	h, arm, tp := connect(t, ctx, concurrent, func(rw io.ReadWriter) armEnd { return build(t, ctx, rw) })

	before := sendUntilLinked(t, tp, arm, armState())
	select {
	case state = <-h.state.C():
	case <-time.After(linkDeadline):
		t.Fatal("the host received no state")
	}
	stateFrame = tp.from(before)

	hostSendUntilLinked(t, ctx, h.config, armConfig())
	hostSendUntilLinked(t, ctx, h.target, armTarget())
	for name, dst := range map[string]*proto.Message{"config": &config, "target": &target} {
		ch := arm.config()
		if name == "target" {
			ch = arm.target()
		}
		select {
		case *dst = <-ch:
		case <-time.After(linkDeadline):
			t.Fatalf("the arm received no %s", name)
		}
	}
	return state, config, target, stateFrame
}

// timestampField is the number of the frame header's timestamp field, the only part of a frame that differs between runs.
const timestampField = 2

// withoutTimestamp returns frame with the header's timestamp dropped. A frame is a 4-byte magic, a 4-byte frame length, a
// 4-byte header length, the header (protobuf) and the payload.
func withoutTimestamp(t *testing.T, frame []byte) []byte {
	t.Helper()
	const prefix = 12
	if len(frame) < prefix {
		t.Fatalf("frame of %d bytes is shorter than its prefix", len(frame))
	}
	headerLen := int(binary.BigEndian.Uint32(frame[8:prefix]))
	if len(frame) < prefix+headerLen {
		t.Fatalf("frame of %d bytes is shorter than its %d-byte header", len(frame), headerLen)
	}
	var header []byte
	for rest := frame[prefix : prefix+headerLen]; len(rest) > 0; {
		num, _, n := protowire.ConsumeField(rest)
		if n < 0 {
			t.Fatalf("frame header does not parse: %v", protowire.ParseError(n))
		}
		if num != timestampField {
			header = append(header, rest[:n]...)
		}
		rest = rest[n:]
	}
	return append(append([]byte(nil), header...), frame[prefix+headerLen:]...)
}

// The host does not change, so the arm must say the same things on the wire: the same messages arrive in both
// directions, and the frame carrying the state has the same bytes as the Container arm wrote.
func TestWireMatchesTheContainerArm(t *testing.T) {
	wantState, wantConfig, wantTarget, wantFrame := exchange(t, true, containerArm)
	gotState, gotConfig, gotTarget, gotFrame := exchange(t, false, func(t *testing.T, _ context.Context, rw io.ReadWriter) armEnd {
		return openArm(t, rw)
	})

	if !proto.Equal(gotState, wantState) || !proto.Equal(gotState, armState()) {
		t.Errorf("state at the host: got %v, container arm %v", gotState, wantState)
	}
	if !proto.Equal(gotConfig, wantConfig) || !proto.Equal(gotConfig, armConfig()) {
		t.Errorf("config at the arm: got %v, container arm %v", gotConfig, wantConfig)
	}
	if !proto.Equal(gotTarget, wantTarget) || !proto.Equal(gotTarget, armTarget()) {
		t.Errorf("target at the arm: got %v, container arm %v", gotTarget, wantTarget)
	}
	if len(gotFrame) == 0 || len(gotFrame) != len(wantFrame) {
		t.Fatalf("frames written for the state: got %d, container arm %d", len(gotFrame), len(wantFrame))
	}
	for i := range gotFrame {
		got, want := withoutTimestamp(t, gotFrame[i]), withoutTimestamp(t, wantFrame[i])
		if !bytes.Equal(got, want) {
			t.Errorf("frame %d differs:\n got %x\nwant %x", i, got, want)
		}
	}
}
