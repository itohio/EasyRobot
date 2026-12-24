package motor

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/encoder"
)

// The behaviour pinned here is the one README.md of this package documents: TypeDirPWM (Dir pin high =
// forward, PWM duty = speed), TypeABPWM (PinA = forward duty, PinB = reverse duty, the other 0) and
// TypeABDirPWM (PinA high = forward, PinB the opposite, one PWM duty). The PID output (P*error, clamped to
// +-MaxOutput) is the duty; its sign is the direction. The pin and PWM fakes record what the motor does.

var errBoom = errors.New("boom")

// fakePin records its level. Pin writes go to the shared log as "name=1"/"name=0".
type fakePin struct {
	name  string
	level bool
	log   *eventLog
}

func (p *fakePin) Get() bool { return p.level }
func (p *fakePin) Set(v bool) {
	p.level = v
	b := 0
	if v {
		b = 1
	}
	p.log.add(fmt.Sprintf("%s=%d", p.name, b))
}
func (p *fakePin) High()                                                   { p.Set(true) }
func (p *fakePin) Low()                                                    { p.Set(false) }
func (p *fakePin) SetInterrupt(devices.PinChange, func(devices.Pin)) error { return nil }

// eventLog is the ordered record of pin and PWM writes; wake is signalled on every event.
type eventLog struct {
	mu   sync.Mutex
	list []string
	wake chan struct{}
}

func newLog() *eventLog { return &eventLog{wake: make(chan struct{}, 1024)} }

func (l *eventLog) add(s string) {
	l.mu.Lock()
	l.list = append(l.list, s)
	l.mu.Unlock()
	select {
	case l.wake <- struct{}{}:
	default:
	}
}

func (l *eventLog) snapshot() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]string(nil), l.list...)
}

func (l *eventLog) clear() {
	l.mu.Lock()
	l.list = nil
	l.mu.Unlock()
}

// waitFor blocks until an event equal to want has been logged or the deadline passes.
func (l *eventLog) waitFor(want string, deadline time.Duration) bool {
	end := time.After(deadline)
	for {
		for _, e := range l.snapshot() {
			if e == want {
				return true
			}
		}
		select {
		case <-l.wake:
		case <-end:
			return false
		}
	}
}

// fakeChannel is one PWM channel: its last duty is `duty`, every Set is logged as "pwm(name)=0.500".
type fakeChannel struct {
	name string
	duty float32
	log  *eventLog
}

func (c *fakeChannel) Set(d float32) error {
	c.duty = d
	c.log.add(fmt.Sprintf("pwm(%s)=%.3f", c.name, d))
	return nil
}
func (c *fakeChannel) SetMicroseconds(uint32) error { return nil }
func (c *fakeChannel) Stop() error                  { return nil }

type fakePWM struct {
	log          *eventLog
	configured   []uint32
	configureErr error
	channelErr   map[string]error // by pin name
	requested    []string
	channels     map[string]*fakeChannel
}

func newPWM(log *eventLog) *fakePWM {
	return &fakePWM{log: log, channelErr: map[string]error{}, channels: map[string]*fakeChannel{}}
}

func (f *fakePWM) Configure(freq uint32) error {
	f.configured = append(f.configured, freq)
	return f.configureErr
}
func (f *fakePWM) SetFrequency(uint32) error { return nil }
func (f *fakePWM) Channel(pin devices.Pin) (devices.PWM, error) {
	name := pin.(*fakePin).name
	f.requested = append(f.requested, name)
	if err := f.channelErr[name]; err != nil {
		return nil, err
	}
	c := &fakeChannel{name: name, log: f.log}
	f.channels[name] = c
	return c, nil
}

// rig is one motor with its fakes.
type rig struct {
	log         *eventLog
	pwm         *fakePWM
	dir, pwmPin *fakePin
	pinA, pinB  *fakePin
	cfg         Config
}

func newRig(typ Type) *rig {
	log := newLog()
	r := &rig{log: log, pwm: newPWM(log)}
	r.dir, r.pwmPin = &fakePin{name: "dir", log: log}, &fakePin{name: "pwm", log: log}
	r.pinA, r.pinB = &fakePin{name: "a", log: log}, &fakePin{name: "b", log: log}
	cfg := DefaultConfig()
	cfg.Type = typ
	cfg.PIDGains.P, cfg.PIDGains.I, cfg.PIDGains.D = 0.01, 0, 0 // output = 0.01*(target-0) with a still encoder
	// The encoder reads 0 RPM: nothing moves its position.
	cfg.Encoder = encoder.New(&fakePin{name: "ea", log: newLog()}, &fakePin{name: "eb", log: newLog()}, encoder.Config{})
	switch typ {
	case TypeDirPWM:
		cfg.Dir, cfg.PWM = r.dir, r.pwmPin
	case TypeABPWM:
		cfg.PinA, cfg.PinB = r.pinA, r.pinB
	case TypeABDirPWM:
		cfg.PinA, cfg.PinB, cfg.PWM = r.pinA, r.pinB, r.pwmPin
	}
	r.cfg = cfg
	return r
}

func (r *rig) motor(t *testing.T) *Motor {
	t.Helper()
	m, err := New(r.pwm, r.cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return m
}

// step makes one control update at the given target, as the control loop would.
func (r *rig) step(m *Motor, rpm float32) {
	m.mu.Lock()
	m.enabled = true
	m.mu.Unlock()
	_ = m.SetSpeed(rpm)
	m.update()
}

func (r *rig) duty(name string) float32 { return r.pwm.channels[name].duty }

func TestNewConfiguresThePWMAndAsksForTheRightChannels(t *testing.T) {
	for typ, want := range map[Type]string{
		TypeDirPWM:   "pwm",
		TypeABPWM:    "a,b",
		TypeABDirPWM: "pwm",
	} {
		r := newRig(typ)
		r.motor(t)
		if len(r.pwm.configured) != 1 || r.pwm.configured[0] != 20000 {
			t.Errorf("type %d: PWM configured %v, want [20000]", typ, r.pwm.configured)
		}
		if got := strings.Join(r.pwm.requested, ","); got != want {
			t.Errorf("type %d: channels requested %q, want %q", typ, got, want)
		}
	}
}

func TestNewRejectsAnIncompleteConfig(t *testing.T) {
	type mut struct {
		name string
		typ  Type
		f    func(*Config)
	}
	cases := []mut{
		{"DirPWM without Dir", TypeDirPWM, func(c *Config) { c.Dir = nil }},
		{"DirPWM without PWM", TypeDirPWM, func(c *Config) { c.PWM = nil }},
		{"ABPWM without PinA", TypeABPWM, func(c *Config) { c.PinA = nil }},
		{"ABPWM without PinB", TypeABPWM, func(c *Config) { c.PinB = nil }},
		{"ABDirPWM without PinA", TypeABDirPWM, func(c *Config) { c.PinA = nil }},
		{"ABDirPWM without PinB", TypeABDirPWM, func(c *Config) { c.PinB = nil }},
		{"ABDirPWM without PWM", TypeABDirPWM, func(c *Config) { c.PWM = nil }},
		{"no encoder", TypeDirPWM, func(c *Config) { c.Encoder = nil }},
		{"zero sample period", TypeDirPWM, func(c *Config) { c.SamplePeriod = 0 }},
		{"negative sample period", TypeDirPWM, func(c *Config) { c.SamplePeriod = -1 }},
		{"zero max RPM", TypeDirPWM, func(c *Config) { c.MaxRPM = 0 }},
		{"unknown type", Type(99), func(c *Config) {}},
	}
	for _, c := range cases {
		r := newRig(c.typ)
		c.f(&r.cfg)
		m, err := New(r.pwm, r.cfg)
		if err == nil || m != nil {
			t.Errorf("%s: New = %v, %v, want an error", c.name, m, err)
		}
		if len(r.pwm.configured) != 0 {
			t.Errorf("%s: the PWM was configured for a config that was refused", c.name)
		}
	}
	if _, err := New(nil, newRig(TypeDirPWM).cfg); err == nil {
		t.Error("New with a nil PWM device succeeded")
	}
}

func TestNewReturnsPWMErrors(t *testing.T) {
	r := newRig(TypeDirPWM)
	r.pwm.configureErr = errBoom
	if _, err := New(r.pwm, r.cfg); !errors.Is(err, errBoom) {
		t.Errorf("Configure error: %v, want it wrapped", err)
	}
	for typ, pin := range map[Type]string{TypeDirPWM: "pwm", TypeABPWM: "b", TypeABDirPWM: "pwm"} {
		r := newRig(typ)
		r.pwm.channelErr[pin] = errBoom
		if _, err := New(r.pwm, r.cfg); !errors.Is(err, errBoom) {
			t.Errorf("type %d, channel %q error: %v, want it wrapped", typ, pin, err)
		}
	}
	r = newRig(TypeABPWM)
	r.pwm.channelErr["a"] = errBoom
	if _, err := New(r.pwm, r.cfg); !errors.Is(err, errBoom) {
		t.Errorf("channel A error: %v", err)
	}
}

func TestSetSpeedClampsToMaxRPM(t *testing.T) {
	m := newRig(TypeDirPWM).motor(t)
	for _, c := range []struct{ in, want float32 }{
		{50, 50}, {-50, -50}, {100, 100}, {250, 100}, {-150, -100}, {-250, -100}, {0, 0},
	} {
		if err := m.SetSpeed(c.in); err != nil {
			t.Fatal(err)
		}
		if got := m.TargetSpeed(); got != c.want {
			t.Errorf("SetSpeed(%v): target %v, want %v", c.in, got, c.want)
		}
	}
	if m.Speed() != 0 {
		t.Errorf("Speed before any update = %v", m.Speed())
	}
}

func TestSetSpeedDirectionHasADeadBand(t *testing.T) {
	m := newRig(TypeDirPWM).motor(t)
	for _, c := range []struct {
		rpm  float32
		want int
	}{{0.11, 1}, {0.1, 0}, {0.05, 0}, {0, 0}, {-0.05, 0}, {-0.1, 0}, {-0.11, -1}, {50, 1}, {-50, -1}} {
		_ = m.SetSpeed(c.rpm)
		if m.direction != c.want {
			t.Errorf("SetSpeed(%v): direction %d, want %d", c.rpm, m.direction, c.want)
		}
	}
}

func TestUpdateDirPWM(t *testing.T) {
	r := newRig(TypeDirPWM)
	m := r.motor(t)
	// P = 0.01 and a still encoder: duty = 0.01*rpm.
	for _, c := range []struct {
		rpm  float32
		dir  bool
		duty float32
	}{
		{50, true, 0.5},
		{-50, false, 0.5}, // reverse: Dir low, the duty is the magnitude
		{100, true, 1},    // the PID output limit (MaxOutput 1)
		{-100, false, 1},
		{0, true, 0}, // zero is "forward" at no duty
	} {
		r.step(m, c.rpm)
		if r.dir.level != c.dir || r.duty("pwm") != c.duty {
			t.Errorf("rpm %v: Dir=%v duty=%v, want Dir=%v duty=%v", c.rpm, r.dir.level, r.duty("pwm"), c.dir, c.duty)
		}
	}
	// One update writes the direction and then the duty.
	r.log.clear()
	r.step(m, 50)
	if got := strings.Join(r.log.snapshot(), " "); got != "dir=1 pwm(pwm)=0.500" {
		t.Errorf("one update wrote %q", got)
	}
}

func TestUpdateRespectsMaxOutput(t *testing.T) {
	r := newRig(TypeDirPWM)
	r.cfg.MaxOutput = 0.8
	r.cfg.PIDGains.P = 0.1 // 10 for 100 RPM, limited to 0.8
	m := r.motor(t)
	r.step(m, 100)
	if r.duty("pwm") != 0.8 {
		t.Errorf("duty = %v, want the MaxOutput limit 0.8", r.duty("pwm"))
	}
	r.step(m, -100)
	if r.duty("pwm") != 0.8 || r.dir.level {
		t.Errorf("reverse: duty = %v Dir=%v, want 0.8 and low", r.duty("pwm"), r.dir.level)
	}
}

func TestUpdateABPWM(t *testing.T) {
	r := newRig(TypeABPWM)
	m := r.motor(t)
	for _, c := range []struct {
		rpm  float32
		a, b float32
	}{
		{50, 0.5, 0},  // forward on A
		{-50, 0, 0.5}, // reverse on B
		{0, 0, 0},
		{100, 1, 0},
		{-100, 0, 1},
	} {
		r.step(m, c.rpm)
		if r.duty("a") != c.a || r.duty("b") != c.b {
			t.Errorf("rpm %v: A=%v B=%v, want A=%v B=%v", c.rpm, r.duty("a"), r.duty("b"), c.a, c.b)
		}
	}
}

func TestUpdateABDirPWM(t *testing.T) {
	r := newRig(TypeABDirPWM)
	m := r.motor(t)
	for _, c := range []struct {
		rpm  float32
		a, b bool
		duty float32
	}{
		{50, true, false, 0.5},
		{-50, false, true, 0.5},
		{100, true, false, 1},
		{-100, false, true, 1},
		{0, true, false, 0}, // zero is "forward" at no duty
	} {
		r.step(m, c.rpm)
		if r.pinA.level != c.a || r.pinB.level != c.b || r.duty("pwm") != c.duty {
			t.Errorf("rpm %v: A=%v B=%v duty=%v, want A=%v B=%v duty=%v", c.rpm, r.pinA.level, r.pinB.level, r.duty("pwm"), c.a, c.b, c.duty)
		}
	}
}

func TestUpdateDoesNothingWhileDisabled(t *testing.T) {
	r := newRig(TypeDirPWM)
	m := r.motor(t)
	_ = m.SetSpeed(50)
	m.update()
	if got := r.log.snapshot(); len(got) != 0 {
		t.Errorf("a disabled motor wrote %v", got)
	}
}

func TestDisableStopsTheOutputs(t *testing.T) {
	for _, typ := range []Type{TypeDirPWM, TypeABPWM, TypeABDirPWM} {
		r := newRig(typ)
		m := r.motor(t)
		// Enable would start the control loop, whose Disable race is a known defect (below), so the
		// enabled state is set directly and the test drives update itself.
		m.enabled = true
		_ = m.SetSpeed(60)
		m.update()
		if err := m.Disable(); err != nil {
			t.Fatal(err)
		}
		if m.TargetSpeed() != 0 || m.direction != 0 || m.enabled {
			t.Errorf("type %d after Disable: target %v direction %d enabled %v", typ, m.TargetSpeed(), m.direction, m.enabled)
		}
		for name, c := range r.pwm.channels {
			if c.duty != 0 {
				t.Errorf("type %d: channel %s duty %v after Disable, want 0", typ, name, c.duty)
			}
		}
		if r.dir.level || (typ == TypeABDirPWM && (r.pinA.level || r.pinB.level)) {
			t.Errorf("type %d: direction pins still driven after Disable", typ)
		}
		// Updates after Disable do nothing.
		r.log.clear()
		m.update()
		if got := r.log.snapshot(); len(got) != 0 {
			t.Errorf("type %d: update after Disable wrote %v", typ, got)
		}
		if err := m.Disable(); err != nil { // disabling twice is fine
			t.Errorf("second Disable: %v", err)
		}
	}
}

func TestDisableOfAMotorNeverEnabledTouchesNothing(t *testing.T) {
	r := newRig(TypeDirPWM)
	m := r.motor(t)
	if err := m.Close(); err != nil || len(r.log.snapshot()) != 0 {
		t.Errorf("Close of an idle motor: %v, wrote %v", err, r.log.snapshot())
	}
}

func TestControlLoopDrivesTheOutputs(t *testing.T) {
	r := newRig(TypeDirPWM)
	r.cfg.SamplePeriod = 0.005
	m := r.motor(t)
	if err := m.Enable(); err != nil {
		t.Fatal(err)
	}
	if err := m.Enable(); err != nil { // already enabled
		t.Fatal(err)
	}
	_ = m.SetSpeed(50)
	if !r.log.waitFor("pwm(pwm)=0.500", 5*time.Second) {
		t.Fatalf("the control loop never drove the duty to 0.5: %v", r.log.snapshot())
	}
	// The motor is not Disabled here: see TestDisableWhileTheControlLoopRuns.
}

// Disable while the loop is ticking must stop it cleanly: the loop used to read m.ticker and m.stopCh
// without the lock while Disable set the ticker to nil, a data race and a nil dereference at motor.go:262.
func TestDisableWhileTheControlLoopRuns(t *testing.T) {
	r := newRig(TypeDirPWM)
	r.cfg.SamplePeriod = 0.002
	m := r.motor(t)
	_ = m.Enable()
	_ = m.SetSpeed(50)
	if !r.log.waitFor("pwm(pwm)=0.500", 5*time.Second) {
		t.Fatal("the loop never ran")
	}
	if err := m.Disable(); err != nil {
		t.Fatal(err)
	}
	if r.duty("pwm") != 0 || r.dir.level {
		t.Errorf("after Disable: duty %v Dir %v, want 0 and low", r.duty("pwm"), r.dir.level)
	}
}

// Enable, Disable, Enable, Close must leave no control loop behind: Disable returns only once the
// loop has stopped, and the second Enable starts a fresh one.
func TestEnableDisableEnableCloseLeavesNoGoroutine(t *testing.T) {
	before := runtime.NumGoroutine()
	r := newRig(TypeDirPWM)
	r.cfg.SamplePeriod = 0.002
	m := r.motor(t)
	for round := 0; round < 3; round++ {
		if err := m.Enable(); err != nil {
			t.Fatal(err)
		}
		_ = m.SetSpeed(50)
		if !r.log.waitFor("pwm(pwm)=0.500", 5*time.Second) {
			t.Fatalf("round %d: the loop never ran", round)
		}
		if err := m.Disable(); err != nil {
			t.Fatal(err)
		}
	}
	if err := m.Enable(); err != nil {
		t.Fatal(err)
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for runtime.NumGoroutine() > before && time.Now().Before(deadline) {
		runtime.Gosched()
	}
	if got := runtime.NumGoroutine(); got > before {
		t.Errorf("%d goroutines after Close, %d before: a control loop is still running", got, before)
	}
}

// ---- array --------------------------------------------------------------------------------------

func newArray(t *testing.T) (*MotorArray, []*rig) {
	t.Helper()
	log := newLog()
	pwm := newPWM(log)
	var rigs []*rig
	var cfgs []Config
	for i := 0; i < 2; i++ {
		r := newRig(TypeDirPWM)
		r.log, r.pwm = log, pwm
		r.dir = &fakePin{name: fmt.Sprintf("dir%d", i), log: log}
		r.pwmPin = &fakePin{name: fmt.Sprintf("pwm%d", i), log: log}
		r.cfg.Dir, r.cfg.PWM = r.dir, r.pwmPin
		r.cfg.SamplePeriod = 3600
		rigs = append(rigs, r)
		cfgs = append(cfgs, r.cfg)
	}
	a, err := NewMotorArray(pwm, cfgs)
	if err != nil {
		t.Fatal(err)
	}
	return a, rigs
}

func TestMotorArrayConstruction(t *testing.T) {
	if _, err := NewMotorArray(nil, []Config{newRig(TypeDirPWM).cfg}); err == nil {
		t.Error("nil PWM accepted")
	}
	if _, err := NewMotorArray(newPWM(newLog()), nil); err == nil {
		t.Error("no configs accepted")
	}
	bad := newRig(TypeDirPWM).cfg
	bad.MaxRPM = 0
	_, err := NewMotorArray(newPWM(newLog()), []Config{newRig(TypeDirPWM).cfg, bad})
	if err == nil || !strings.Contains(err.Error(), "motor 1") {
		t.Errorf("a bad second config: %v, want an error naming motor 1", err)
	}
}

func TestMotorArraySetsEachMotorsSpeed(t *testing.T) {
	a, _ := newArray(t)
	if err := a.SetSpeeds([]float32{30, -250}); err != nil {
		t.Fatal(err)
	}
	if got := a.TargetSpeeds(); got[0] != 30 || got[1] != -100 {
		t.Errorf("TargetSpeeds = %v, want [30 -100] (the second clamped to MaxRPM)", got)
	}
	if got := a.Speeds(); got[0] != 0 || got[1] != 0 {
		t.Errorf("Speeds = %v", got)
	}
	for _, bad := range [][]float32{nil, {1}, {1, 2, 3}} {
		if err := a.SetSpeeds(bad); err == nil {
			t.Errorf("SetSpeeds(%v) accepted a wrong count", bad)
		}
	}
	if got := a.TargetSpeeds(); got[0] != 30 || got[1] != -100 {
		t.Errorf("a refused SetSpeeds changed the targets: %v", got)
	}
}

func TestMotorArrayCloseStopsEveryMotor(t *testing.T) {
	a, rigs := newArray(t)
	for _, m := range a.motors { // not Enable: that starts the control loop, see the defect test above
		m.enabled = true
	}
	_ = a.SetSpeeds([]float32{50, 50})
	for _, m := range a.motors {
		m.update()
	}
	if got := rigs[0].pwm.channels["pwm1"].duty; got != 0.5 {
		t.Errorf("second motor duty %v, want 0.5", got)
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	for i, m := range a.motors {
		if m.enabled || m.TargetSpeed() != 0 {
			t.Errorf("motor %d after Close: enabled %v target %v", i, m.enabled, m.TargetSpeed())
		}
	}
	if d0, d1 := rigs[0].pwm.channels["pwm0"].duty, rigs[0].pwm.channels["pwm1"].duty; d0 != 0 || d1 != 0 {
		t.Errorf("duties after Close: %v %v", d0, d1)
	}
}

func TestMotorArrayEnableEnablesEveryMotor(t *testing.T) {
	a, _ := newArray(t) // SamplePeriod 3600 s: the loops start and never tick
	if err := a.Enable(); err != nil {
		t.Fatal(err)
	}
	for i, m := range a.motors {
		m.mu.Lock()
		on := m.enabled
		m.mu.Unlock()
		if !on {
			t.Errorf("motor %d not enabled", i)
		}
	}
	// Not closed: Disable while a freshly started loop runs is the known defect.
}
