package ssd1306

import "time"

// Link is the panel as a Keeper sees it: how many bus writes have failed, whether the
// address answers, and a way to run the init commands again. A *Device is one.
type Link interface {
	Errors() uint32
	Probe() bool
	Init() error
}

// Event is what a Tick found.
type Event uint8

const (
	// EventNone: nothing to report.
	EventNone Event = iota
	// EventLost: a write failed or the panel stopped answering; the Keeper is looking for it.
	EventLost
	// EventRecovered: the panel answered again and was re-initialised; the caller redraws.
	EventRecovered
)

// How long the bus can hold the caller (on an RP2040: TinyGo 0.43.0's I2C, machine_rp2_i2c.go): every transaction has a deadline of 4 ms plus 100 us per
// byte, capped at 500 ms, checked while it waits for the transmit FIFO, the STOP condition and a read byte; time spent in gosched() is
// added back to the deadline, so other goroutines never make it expire early but a stuck bus cannot hold it forever; every transaction
// first disables the controller with its own 4 ms limit. So a chunk write of 33 bytes is bounded by about 4 + 3.3 + 4 = 11.3 ms, a probe
// (one byte read) by about 4.1 + 4 = 8.1 ms, and Init (16 commands of 2 or 3 bytes) by about 16 x 8.3 = 133 ms, with a stuck bus; the
// Keeper runs Init at most once per Every, so for a caller that does not draw while the panel is away the worst time spent on the panel
// in one call is a Tick that probes and inits, about 8 + 133 = 141 ms (an SH1106's Init has 15 commands, about 125 ms).
//
// A Keeper makes the panel recover by itself when it loses power or its wires, with the board
// running: a failed write sends it looking, the address is probed every Every while it is
// away (and while it is there, to notice a panel that went without a write failing), and the
// first answer runs Init again. Each Tick does at most a probe and an init, a few
// milliseconds of bus time when the panel is there, so a caller's watchdog loop is never kept away.
type Keeper struct {
	link      Link
	every     time.Duration
	seen      uint32
	down      bool
	next      time.Duration // when to probe next
	lastInit  time.Duration
	lostAt    time.Duration
	recovered uint32
	initFails uint32
}

// NewKeeper returns a Keeper for link that probes every every (2 s is a good period). The panel is
// assumed to be up now and to have been initialised by the caller.
func NewKeeper(link Link, every time.Duration, now time.Duration) *Keeper {
	return &Keeper{link: link, every: every, seen: link.Errors(), next: now + every, lastInit: now}
}

// Down reports whether the panel is currently missing.
func (k *Keeper) Down() bool { return k.down }

// InitFailures is how many times the panel answered a probe but failed its init (it stays down and is tried again).
func (k *Keeper) InitFailures() uint32 { return k.initFails }

// Recoveries is how many times the panel has come back.
func (k *Keeper) Recoveries() uint32 { return k.recovered }

// Downtime is how long the panel was away when the last recovery happened (valid after EventRecovered).
func (k *Keeper) Downtime(now time.Duration) time.Duration { return now - k.lostAt }

// Tick is called from the caller's main loop with the time since boot.
func (k *Keeper) Tick(now time.Duration) Event {
	if !k.down {
		if e := k.link.Errors(); e != k.seen { // a write failed
			k.seen, k.down, k.lostAt = e, true, now
			// look at once, but run Init at most once per period, whatever the errors do
			k.next = max(now, k.lastInit+k.every)
			return EventLost
		}
		if now < k.next {
			return EventNone
		}
		k.next = now + k.every
		if k.link.Probe() {
			return EventNone
		}
		k.down, k.lostAt = true, now
		return EventLost
	}
	if now < k.next {
		return EventNone
	}
	k.next = now + k.every
	if !k.link.Probe() {
		return EventNone
	}
	err := k.link.Init()
	k.seen = k.link.Errors() // the init's own failures are not a new loss
	k.lastInit = now
	if err != nil { // the panel answers but would not take its init: it stays down, and the next probe tries again
		k.initFails++
		return EventNone
	}
	k.down = false
	k.recovered++
	return EventRecovered
}

// A Device is a Link.
var _ Link = (*Device)(nil)
