package tx

import (
	"context"
	"fmt"
	"slices"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/crsf"
)

// Errors of the command API. Each wraps a sentinel of package devices, so
// callers can test either; the errors a call returns also name the device.
var (
	ErrNotRunning      = fmt.Errorf("crsf/tx: module not running: %w", devices.ErrInvalidState)
	ErrNotReady        = fmt.Errorf("crsf/tx: module not ready: %w", devices.ErrInvalidState)
	ErrBusy            = fmt.Errorf("crsf/tx: another request is in progress: %w", devices.ErrInvalidState)
	ErrCommandNotFound = fmt.Errorf("crsf/tx: command not found: %w", devices.ErrInvalidValue)
	ErrCommandTimeout  = fmt.Errorf("crsf/tx: command timed out: %w", devices.ErrTimeout)
)

const (
	maxFieldRetries   = 3  // unanswered reads before a field is skipped
	defaultFieldLimit = 64 // fields walked when the device info has no count
)

// WithCommandTimeout bounds a whole RunCommand.
func WithCommandTimeout(d time.Duration) ModuleOption {
	return func(m *Module) { m.commandTimeout = d }
}

// WithRetryInterval sets when an unanswered parameter request is resent.
func WithRetryInterval(d time.Duration) ModuleOption { return func(m *Module) { m.retryInterval = d } }

// WithProbeTimeout bounds a Module.Probe and a standalone Probe.
func WithProbeTimeout(d time.Duration) ModuleOption {
	return func(m *Module) { m.probeTimeout, m.connectTimeout = d, d }
}

type reqKind uint8

const (
	reqBind reqKind = iota + 1
	reqCommand
	reqProbe
	reqSuspend
	reqResume
)

type result struct {
	info crsf.DeviceInfo
	err  error
}

// request is one call from another goroutine to the Run loop. The loop owns
// everything else; reply is buffered so it never blocks.
type request struct {
	kind  reqKind
	names []string
	reply chan result
}

// openRequests creates the channels of one Run and publishes them.
func (m *Module) openRequests() (reqs, cancel chan *request) {
	reqs, cancel = make(chan *request), make(chan *request)
	m.reqMu.Lock()
	m.reqs, m.cancel, m.runDone = reqs, cancel, make(chan struct{})
	m.reqMu.Unlock()
	return reqs, cancel
}

// closeRequests stops new requests from being accepted.
func (m *Module) closeRequests() {
	m.reqMu.Lock()
	if m.runDone != nil {
		close(m.runDone)
	}
	m.reqs, m.cancel, m.runDone = nil, nil, nil
	m.reqMu.Unlock()
}

// failPending answers whatever the loop still held when Run ended.
func (m *Module) failPending() {
	fail := func(r *request) {
		if r != nil {
			r.reply <- result{err: m.wrap(ErrNotRunning, "")}
		}
	}
	fail(m.ctrlReply)
	if m.op != nil {
		fail(m.op.req)
	}
	fail(m.probe)
	m.ctrlReply, m.op, m.probe, m.ctrlLen = nil, nil, nil, 0
}

// wrap names the device in err: crsf/tx "<device name>": <what>: err.
func (m *Module) wrap(err error, what string) error {
	m.mu.Lock()
	name := m.pub.info.Name
	m.mu.Unlock()
	return m.wrapNamed(name, err, what)
}

func (m *Module) wrapNamed(name string, err error, what string) error {
	if name == "" {
		name = "unknown device"
	}
	if what == "" {
		return fmt.Errorf("crsf/tx %q: %w", name, err)
	}
	return fmt.Errorf("crsf/tx %q: %s: %w", name, what, err)
}

// submit hands r to the running loop and waits for its answer.
func (m *Module) submit(ctx context.Context, r *request, what string) (result, error) {
	m.reqMu.Lock()
	reqs, cancel, done := m.reqs, m.cancel, m.runDone
	m.reqMu.Unlock()
	if reqs == nil {
		return result{}, m.wrap(ErrNotRunning, what)
	}
	r.reply = make(chan result, 1)
	select {
	case reqs <- r:
	case <-done:
		return result{}, m.wrap(ErrNotRunning, what)
	case <-ctx.Done():
		return result{}, m.wrap(ctx.Err(), what)
	}
	select {
	case res := <-r.reply:
		if res.err != nil {
			return res, m.wrap(res.err, what)
		}
		return res, nil
	case <-ctx.Done():
		select { // free the loop's slot
		case cancel <- r:
		case <-done:
		}
		return result{}, m.wrap(ctx.Err(), what)
	}
}

// Bind makes the TX module enter bind mode: it sends the bind command
// (type 0x32, [0x10 0x01]) in the next RC slot and returns once it was
// written. The module must be ready.
func (m *Module) Bind(ctx context.Context) error {
	_, err := m.submit(ctx, &request{kind: reqBind}, "bind")
	return err
}

// RunCommand runs the module's COMMAND parameter called one of names (exact
// matches; firmware versions name the same command differently, so the caller
// lists every name it accepts). The first command in the module's parameter
// order that matches runs, whichever name matched. It reads the parameters in
// field order, joining multi-frame entries, clicks the command, confirms when
// the module asks, and returns nil once the module reports the command
// executing. Requests go out in the RC slots, one per period, so RC pacing
// continues during the walk; an unanswered request is resent. It returns
// ErrCommandNotFound when no command has any of the names, ErrCommandTimeout
// after the command timeout, and an error wrapping devices.ErrInvalidValue
// when names is empty.
func (m *Module) RunCommand(ctx context.Context, names ...string) error {
	what := "run command " + commandLabel(names)
	if len(names) == 0 {
		return m.wrap(fmt.Errorf("no command name given: %w", devices.ErrInvalidValue), what)
	}
	_, err := m.submit(ctx, &request{kind: reqCommand, names: names}, what)
	return err
}

// commandLabel names the commands asked for in messages: "name" for one, a
// list for several.
func commandLabel(names []string) string {
	if len(names) == 1 {
		return fmt.Sprintf("%q", names[0])
	}
	return fmt.Sprintf("%q", names)
}

// Suspend stops the RC frames and the silence check and keeps the port
// session, for a module that stops speaking CRSF on purpose, such as one that
// was told to enter an update or Wi-Fi mode (RunCommand). Until Resume, Run
// does not return ErrSilent; State is StateSuspended, nothing is sent, and
// cancelling Run's context still ends it. The module must be ready and have no
// request open (ErrNotReady, ErrBusy). Suspending a suspended module does
// nothing.
func (m *Module) Suspend(ctx context.Context) error {
	_, err := m.submit(ctx, &request{kind: reqSuspend}, "suspend")
	return err
}

// Resume undoes Suspend: RC frames start again at once and the silence timeout
// counts from now. Resuming a module that is not suspended does nothing.
func (m *Module) Resume(ctx context.Context) error {
	_, err := m.submit(ctx, &request{kind: reqResume}, "resume")
	return err
}

// Probe asks the running module for a fresh device info: a device ping in the
// next RC slot, answered by the next device info frame (the info received
// earlier is not an answer). It returns an error wrapping devices.ErrTimeout
// after the probe timeout.
func (m *Module) Probe(ctx context.Context) (crsf.DeviceInfo, error) {
	res, err := m.submit(ctx, &request{kind: reqProbe}, "probe")
	return res.info, err
}

// Probe asks the module on port for its device info without running it: it
// only sends device pings, never RC frames, and returns the first device info
// addressed to the handset, with the firmware version
// (DeviceInfo.SoftwareVersionString). Time comes from WithClock; the default
// timeout is DefaultProbeTimeout (WithProbeTimeout). A module that never
// answers gives an error wrapping ErrNoDevice and devices.ErrTimeout.
func Probe(ctx context.Context, port Port, opts ...ModuleOption) (crsf.DeviceInfo, error) {
	opts = append([]ModuleOption{WithProbeTimeout(DefaultProbeTimeout)}, opts...)
	opts = append(opts, func(m *Module) { m.probeOnly = true })
	m := NewModule(port, nil, nil, opts...)
	err := m.Run(ctx)
	if err != nil {
		return crsf.DeviceInfo{}, fmt.Errorf("crsf/tx: probe: %w", err)
	}
	if !m.probed {
		return crsf.DeviceInfo{}, fmt.Errorf("crsf/tx: probe: %w", ctx.Err())
	}
	return m.Device(), nil
}

// handleRequest runs in the loop.
func (m *Module) handleRequest(r *request, now time.Time) {
	switch {
	case r.kind == reqResume:
		if m.state == StateSuspended {
			m.state, m.lastRx, m.next, m.offset = StateReady, now, now, 0
		}
		r.reply <- result{}
		return
	case r.kind == reqSuspend && m.state == StateSuspended:
		r.reply <- result{}
		return
	}
	if m.state != StateReady {
		r.reply <- result{err: ErrNotReady}
		return
	}
	if m.op != nil || m.probe != nil || m.ctrlLen > 0 {
		r.reply <- result{err: ErrBusy}
		return
	}
	switch r.kind {
	case reqBind:
		m.ctrlLen = crsf.EncodeBindTo(&m.ctrl, byte(crsf.AddrTransmitter), crsf.AddrTransmitter, crsf.AddrRemoteControl)
		m.ctrlReply = r
	case reqProbe:
		m.ctrlLen = crsf.EncodeFrameTo(&m.ctrl, byte(crsf.AddrTransmitter), crsf.TypePingDevices,
			[]byte{byte(crsf.AddrTransmitter), byte(crsf.AddrRemoteControl)})
		m.probe = r
		m.probeAt = now.Add(m.probeTimeout)
	case reqSuspend:
		m.state, m.wake = StateSuspended, now.Add(suspendedWake)
		r.reply <- result{}
	case reqCommand:
		m.op = newCommandOp(m, r, now)
		m.op.start(m, now)
	}
}

// cancelRequest drops a request whose caller gave up.
func (m *Module) cancelRequest(r *request) {
	switch {
	case m.op != nil && m.op.req == r:
		m.op, m.ctrlLen = nil, 0
	case m.probe == r:
		m.probe, m.ctrlLen = nil, 0
	case m.ctrlReply == r:
		m.ctrlReply, m.ctrlLen = nil, 0
	}
}

// sendCtrl writes the pending control frame in place of an RC frame.
func (m *Module) sendCtrl() error {
	n := copy(m.frame[:], m.ctrl[:m.ctrlLen])
	m.ctrlLen = 0
	if err := m.write(n); err != nil {
		return err
	}
	m.stats.CtrlSent++
	if m.ctrlReply != nil {
		m.ctrlReply.reply <- result{}
		m.ctrlReply = nil
	}
	return nil
}

// pollRequests resends unanswered requests and enforces the timeouts.
func (m *Module) pollRequests(now time.Time) {
	if m.op != nil {
		m.op.poll(m, now)
	}
	if m.probe != nil && !now.Before(m.probeAt) {
		m.probe.reply <- result{err: fmt.Errorf("no fresh device info within %v: %w", m.probeTimeout, ErrNoDevice)}
		m.probe, m.ctrlLen = nil, 0
	}
}

type commandPhase uint8

const (
	phaseWalk    commandPhase = iota // reading parameter entries
	phaseExecute                     // command found; clicking and confirming it
)

// commandOp is one RunCommand: walk the parameters to find the command, then
// run it. Only the loop touches it.
type commandOp struct {
	req      *request
	phase    commandPhase
	field    uint8 // field being read or executed
	last     uint8 // highest field to read
	asm      crsf.ParamAssembler
	deadline time.Time
	retryAt  time.Time
	retries  int
	frame    [crsf.MaxFrameSize]byte // last request, for resending
	frameLen int
}

func newCommandOp(m *Module, r *request, now time.Time) *commandOp {
	last := m.info.ParamCount
	if last == 0 {
		last = defaultFieldLimit
	}
	return &commandOp{req: r, field: 1, last: last, deadline: now.Add(m.commandTimeout)}
}

func (o *commandOp) start(m *Module, now time.Time) {
	o.asm.Reset(o.field)
	o.read(m, now)
}

// read requests the next chunk of the current field.
func (o *commandOp) read(m *Module, now time.Time) {
	o.frameLen = crsf.EncodeParamReadTo(&o.frame, byte(crsf.AddrTransmitter), crsf.AddrTransmitter, crsf.AddrRemoteControl, o.field, o.asm.NextChunk())
	o.send(m, now)
}

// writeStep writes a command step to the current field.
func (o *commandOp) writeStep(m *Module, step uint8, now time.Time) {
	if step != crsf.CommandStepQuery {
		o.asm.Reset(o.field) // the answer is a fresh entry
	}
	o.frameLen = crsf.EncodeParamWriteByteTo(&o.frame, byte(crsf.AddrTransmitter), crsf.AddrTransmitter, crsf.AddrRemoteControl, o.field, step)
	o.send(m, now)
}

func (o *commandOp) send(m *Module, now time.Time) {
	m.ctrlLen = copy(m.ctrl[:], o.frame[:o.frameLen])
	o.retryAt = now.Add(m.retryInterval)
}

func (o *commandOp) finish(m *Module, err error) {
	o.req.reply <- result{err: err}
	m.op, m.ctrlLen = nil, 0
}

// nextField moves the walk on, or fails when every field was read.
func (o *commandOp) nextField(m *Module, now time.Time) {
	if o.field >= o.last {
		o.finish(m, fmt.Errorf("no command %s among %d parameters: %w", commandLabel(o.req.names), o.last, ErrCommandNotFound))
		return
	}
	o.field++
	o.retries = 0
	o.asm.Reset(o.field)
	o.read(m, now)
}

func (o *commandOp) onChunk(m *Module, c crsf.ParamChunk, now time.Time) {
	if c.Index != o.field {
		return
	}
	done, ok := o.asm.Add(c)
	if !ok {
		return
	}
	o.retries = 0
	if !done {
		if o.phase == phaseWalk {
			o.read(m, now)
		} else {
			o.writeStep(m, crsf.CommandStepQuery, now) // further status chunks come on query
		}
		return
	}
	e, err := crsf.ParseParamEntry(o.field, o.asm.Data())
	if o.phase == phaseWalk {
		if err == nil && e.Type == crsf.ParamCommand && slices.Contains(o.req.names, e.Name) {
			o.phase = phaseExecute
			o.writeStep(m, crsf.CommandStepClick, now)
			return
		}
		o.nextField(m, now)
		return
	}
	cmd, err := e.Command()
	if err != nil {
		return
	}
	switch cmd.Step {
	case crsf.CommandStepAskConfirm:
		o.writeStep(m, crsf.CommandStepConfirmed, now)
	case crsf.CommandStepExecuting:
		o.finish(m, nil)
	default:
		// Idle or another step: wait; the retry resends the last request.
		o.asm.Reset(o.field)
	}
}

// poll resends an unanswered request and enforces the overall timeout.
func (o *commandOp) poll(m *Module, now time.Time) {
	if !now.Before(o.deadline) {
		o.finish(m, fmt.Errorf("%s not finished within %v: %w", commandLabel(o.req.names), m.commandTimeout, ErrCommandTimeout))
		return
	}
	if now.Before(o.retryAt) {
		return
	}
	o.retries++
	if o.phase == phaseWalk && o.retries > maxFieldRetries {
		o.nextField(m, now)
		return
	}
	o.send(m, now)
}
