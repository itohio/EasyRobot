//go:build rp2040

package i2s

import (
	"device/rp"
	"fmt"
	"machine"
	"runtime/volatile"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/dma"
	"github.com/itohio/EasyRobot/x/devices/sysfreq"
)

// ClockPins names the pins of the clocks every chip shares. BCK and the pin after it (LRCK) must be consecutive: the state machine drives
// both with one side-set. The data pins and a master clock pin belong to the chips (RXLine, TXLine).
type ClockPins struct {
	BCK Pin // bit clock; LRCK is BCK+1
}

// RP2040 is a full-duplex I2S master on PIO0 and DMA channels 0 to 3: it makes MCLK, BCK and LRCK and moves 24-bit stereo samples in and
// out with PIO and DMA, without the CPU touching a sample until Take hands over a block. It knows no chip: the chips declare their lines
// (SetRX, SetTX).
//
// The buffers are fields of the value New returns, so they exist once, from New on, and are never moved or freed: the DMA registers are
// invisible to the garbage collector, so while the port runs a package variable (active) keeps the value reachable. Nothing is allocated
// after Configure. The chip has one such port: PIO0 and the DMA channels are fixed.
//
// Transfers are ping-pong: while the CPU holds one block (Take until Release) the DMA moves the other. The block the CPU gets is the pair of
// halves whose receive half just completed; its receive words are valid until the DMA comes back to that half one block time later (1.31 ms at
// 48,828 Hz and 64 frames), and the transmit half is read by the DMA after the block in flight, 2*BlockFrames-4 word times after the completion:
// the transmit FIFO is 4 words deep and the DMA keeps it full, so the DMA reads transmit word w of the half 4 words before the state machine
// pulls it. A caller that writes the transmit half front to back faster than one word per word time (any caller) is safe if it starts inside
// that budget; at 48,828 Hz and 64-frame blocks the first word is read 124 word times, 1.27 ms, after the completion. (Derived from the DMA and
// FIFO arithmetic, not measured.) Release reports nothing about this; Stats.LateReleases counts the blocks released after the DMA had started
// on their halves again.
//
// The CPU re-arms the DMA (decision: it stays so, not a self-reloading chain). A finished block's two channels (receive and transmit of that
// half) are chained to the other half's and start it by themselves, but they are re-armed by the CPU (service, called by Ready, Take or the
// DMA interrupt): their addresses and counts are written again, once per block, and the bound is ONE BLOCK TIME, BlockFrames/fs (1.33 ms at
// 48 kHz, 1.31 ms at 48,828 Hz, 1.33 ms at 48,046.875 Hz). The channels of half h must be re-armed before the other half has finished, or the
// chain starts a channel whose count has run down to 0: it moves nothing, the state machine finds the transmit FIFO empty or the receive
// FIFO full, and the block is lost (counted in TXStall, RXStall and, when the re-arm finds the channel still running, BusyHits).
// Stats.NoticeLagMax is how much of that bound the polling core has used. A polled port is as late as the audio core is; with the interrupt
// (not polled) it is the interrupt latency. A fully self-reloading chain would need no CPU for this and was not built: the CPU re-arm also
// checks that no channel is running, and a missed re-arm is counted, not silent. (From the register semantics of the DMA, not measured.)
type RP2040 struct {
	clocks  ClockPins
	rxLine  RXLine
	txLine  TXLine
	haveRX  bool
	haveTX  bool
	cfg     Config
	clock   Clock
	polled  bool
	started bool
	lead    int32 // the offset of a port whose directions are in step (txLead)
	park    uint32
	mclkPin Pin // the master clock pin the declared lines ask for, or NoPin (set by Configure)
	bufs
}

// bufs are the DMA buffers and the counters the interrupt shares with the caller. done is written by the service (the interrupt, or Take
// when polled), taken and the other book fields by the caller of Take only; the health counters by Take only.
type bufs struct {
	guardBeforeTX i2sGuard // canary words around the DMA buffers: they exist only in a build with the tag i2sdebug (guard_rp2040.go), zero size otherwise
	tx            [2][MaxBlockFrames * 2]uint32
	guardBetween  i2sGuard
	rx            [2][MaxBlockFrames * 2]uint32
	guardAfterRX  i2sGuard
	book
	// Health counters: written by Take (the audio core) only, read by Stats (any core) through volatile loads. The counters (rxBad,
	// skewOdd, and in book the others) only grow: nothing resets them, a reader takes differences. The window extremes (noticeLagMax, offMin,
	// offMax) are restarted by the audio core when windowReq has moved (NewWindow), and by nobody else.
	windowReq    uint32 // incremented by NewWindow (any one core); never reset
	windowSeen   uint32 // the windowReq value the audio core last acted on
	noticeLagMax uint32 // the most words the next receive channel had moved when Take noticed a finished block, this window
	offMin       uint32 // the smallest (an int32 kept as bits) words taken from the transmit FIFO minus words put into the receive FIFO, this window
	offMax       uint32 // the largest (an int32 kept as bits)
	rxBad        uint32 // blocks whose received words had bits set in their low byte
	rxBadWord    uint32 // the first such word of the latest block that had any
	rxBadIndex   uint32 // its index in the block (even: left, odd: right)
	txStall      uint32 // blocks in which the data state machine stalled on an empty transmit FIFO (the DMA did not keep it filled: an underrun)
	rxStall      uint32 // blocks in which it stalled on a full receive FIFO (the DMA did not empty it: an overrun)
	skewOdd      uint32 // runs of i2sOddRun blocks in a row sampled with an odd word skew between transmit and receive
	oddRun       uint32 // the odd-skew blocks in a row so far; written by Take only
}

// active is the port whose DMA is running: the root that keeps its buffers alive, the claim on PIO0 and the DMA channels, and the way the
// interrupt and the RAM loop find the state. Set by Start, cleared by Stop.
var active *RP2040

// errTakeBeforeStart is Take's error before Start, built once so that Take, which is in RAM, calls nothing to make it.
var errTakeBeforeStart = fmt.Errorf("i2s: take before start: %w", devices.ErrInvalidState)

// DMA channels: TX ping-pong on 0 and 1, RX on 2 and 3.
const (
	i2sTXChan = 0
	i2sRXChan = 2

	dmaDREQPIO0TX0 = 0
	dmaDREQPIO0RX0 = 4

	smData = 0
	smMCLK = 1
)

// Guard areas that CheckGuards returns.
const (
	GuardBeforeTX = 1 << iota // the words in front of the transmit buffers
	GuardBetween              // between the transmit and the receive buffers
	GuardAfterRX              // behind the receive buffers
)

type dmaChannel struct {
	readAddr   volatile.Register32
	writeAddr  volatile.Register32
	transCount volatile.Register32
	ctrlTrig   volatile.Register32 // writing starts the channel
	al1Ctrl    volatile.Register32 // same control word, no start
}

func dmaCh(n uint32) *dmaChannel {
	return (*dmaChannel)(unsafe.Add(unsafe.Pointer(rp.DMA), uintptr(n)*0x40))
}

// dmaCtrl is a channel control word: enabled, 32-bit transfers, chained to
// chain when done, paced by the data request treq.
func dmaCtrl(treq, chain uint32, incrRead, incrWrite bool) uint32 {
	v := uint32(rp.DMA_CH0_CTRL_TRIG_EN) | 2<<rp.DMA_CH0_CTRL_TRIG_DATA_SIZE_Pos |
		chain<<rp.DMA_CH0_CTRL_TRIG_CHAIN_TO_Pos | treq<<rp.DMA_CH0_CTRL_TRIG_TREQ_SEL_Pos
	if incrRead {
		v |= rp.DMA_CH0_CTRL_TRIG_INCR_READ_Msk
	}
	if incrWrite {
		v |= rp.DMA_CH0_CTRL_TRIG_INCR_WRITE_Msk
	}
	return v
}

// PIO CTRL register fields (RP2040 data sheet 3.7, PIO0_CTRL), each four bits wide with one bit per state machine: the bit of state machine n is
// 1<<n inside the field, so a field value is pioBit(n) shifted to the field's position. The names are the data sheet's.
const (
	pioCtrlSMEnable      = rp.PIO0_CTRL_SM_ENABLE_Pos      // SM_ENABLE, bits 3:0: the state machine runs (cleared: it stops, its state is kept)
	pioCtrlSMRestart     = rp.PIO0_CTRL_SM_RESTART_Pos     // SM_RESTART, bits 7:4: clears the state machine's internal state (shift counters, ISR, delay counter, a stalled instruction), not its FIFOs, OSR or x/y; self-clearing
	pioCtrlClkdivRestart = rp.PIO0_CTRL_CLKDIV_RESTART_Pos // CLKDIV_RESTART, bits 11:8: restarts the clock divider's phase, so dividers started together stay in phase; self-clearing
	pioAllSMs            = 1<<4 - 1                        // the four state machines of one PIO, as a field value
)

// pioBit is the field value for state machine sm.
func pioBit(sm int) uint32 { return 1 << sm }

type pioSM struct {
	clkdiv, execctrl, shiftctrl, addr, instr, pinctrl volatile.Register32
}

func smRegs(n int) *pioSM {
	return (*pioSM)(unsafe.Add(unsafe.Pointer(&rp.PIO0.SM0_CLKDIV), uintptr(n)*0x18))
}

// setPindirs makes count pins from base outputs or inputs, by running a set
// instruction on the state machine.
func (s *pioSM) setPindirs(base, count uint32, out bool) {
	saved := s.pinctrl.Get()
	s.pinctrl.Set(count<<rp.PIO0_SM0_PINCTRL_SET_COUNT_Pos | base<<rp.PIO0_SM0_PINCTRL_SET_BASE_Pos)
	var v uint16
	if out {
		v = 1<<count - 1
	}
	s.instr.Set(uint32(pioSetPindirs(v)))
	s.pinctrl.Set(saved)
}

// New returns the port on the given clock pins. Nothing is touched until Configure.
//
// It claims the port's four DMA channels from dma.Chip: the transmit ping-pong first, then the receive one, so that on a chip where nothing
// else has claimed a channel they are the chain pairs 0,1 and 2,3 that i2sTXChan and i2sRXChan name. The audio path uses those numbers as
// constants (no field, no load: the RAM loop's code is what it was), so a New that is handed other channels fails and gives them back, and a
// port claims its channels for the life of the program: there is no Close, and Stop does not release them.
func New(pins ClockPins) (*RP2040, error) {
	if pins.BCK+1 > lastPin {
		return nil, fmt.Errorf("i2s: BCK %d and LRCK %d are not both GPIOs of the chip: %w", pins.BCK, pins.BCK+1, devices.ErrInvalidValue)
	}
	tx0, tx1, err := dma.Chip.ClaimPair()
	if err != nil {
		return nil, fmt.Errorf("i2s: transmit DMA channels: %w", err)
	}
	rx0, rx1, err := dma.Chip.ClaimPair()
	if err != nil {
		dma.Chip.ReleasePair(tx0, tx1)
		return nil, fmt.Errorf("i2s: receive DMA channels: %w", err)
	}
	if tx0.Num() != i2sTXChan || rx0.Num() != i2sRXChan { // the audio path's numbers: not adaptable at run time
		dma.Chip.ReleasePair(tx0, tx1)
		dma.Chip.ReleasePair(rx0, rx1)
		return nil, fmt.Errorf("i2s: the DMA channels free are %d,%d and %d,%d, the port needs %d,%d and %d,%d: %w",
			tx0, tx1, rx0, rx1, i2sTXChan, i2sTXChan+1, i2sRXChan, i2sRXChan+1, devices.ErrInvalidState)
	}
	return &RP2040{clocks: pins, mclkPin: NoPin}, nil
}

var _ Lines = (*RP2040)(nil)

// SetRX declares the receive line, before Configure.
func (p *RP2040) SetRX(l RXLine) error {
	if p.started {
		return fmt.Errorf("i2s: declare a line while running: %w", devices.ErrInvalidState)
	}
	if err := checkLine(p.clocks.BCK, l.Pin, l.MCLK, l.MCLKPin); err != nil {
		return err
	}
	if l.Format > LeftJustified {
		return fmt.Errorf("i2s: receive format %d: %w", l.Format, devices.ErrInvalidValue)
	}
	p.rxLine, p.haveRX = l, true
	return nil
}

// SetTX declares the transmit line, before Configure. Its pin may be the receive line's: the port then reads back what it sends (a digital
// loop with no converter), and both lines should have the same format.
func (p *RP2040) SetTX(l TXLine) error {
	if p.started {
		return fmt.Errorf("i2s: declare a line while running: %w", devices.ErrInvalidState)
	}
	if err := checkLine(p.clocks.BCK, l.Pin, l.MCLK, l.MCLKPin); err != nil {
		return err
	}
	if l.Format > LeftJustified {
		return fmt.Errorf("i2s: transmit format %d: %w", l.Format, devices.ErrInvalidValue)
	}
	p.txLine, p.haveTX = l, true
	return nil
}

// SetPolled selects polled mode, before Start: the DMA completion interrupt is not enabled, and Take services the DMA itself while it waits.
// Use it to run the port on the second core: Start (any core) and Take (the audio core only) then need no interrupt on that core. In polled
// mode only one core may call Take.
func (p *RP2040) SetPolled(on bool) error {
	if p.started {
		return fmt.Errorf("i2s: set polled while running: %w", devices.ErrInvalidState)
	}
	p.polled = on
	return nil
}

// Clock is the clock plan the port runs, valid after Configure: the system clock, the divider and the rates.
func (p *RP2040) Clock() Clock { return p.clock }

// SampleRate is the frame rate the port runs at, in Hz, as the clock plan makes it. Anything that depends on the rate (a filter cutoff, a
// tone, a delay in seconds) is designed from this: 48,046.875 at a 196.8 MHz system clock, not 48,000.
func (p *RP2040) SampleRate() float64 { return p.clock.FSHz() }

// Configure derives the clock plan from the system clock as the chip runs it now (sysfreq.Hz reads it from the clock registers; the program set
// it with sysclock.Set before this) and Config.SampleRate, loads the programs and sets the state machine clocks and pins. Both lines must be declared. It writes no
// system clock state: when no integer divider makes the rate asked for within Config.MaxErrorPPM it returns ErrInvalidValue before it
// touches the chip. Clock returns the plan it made.
func (p *RP2040) Configure(cfg Config) error {
	if p.started {
		return fmt.Errorf("i2s: configure while running: %w", devices.ErrInvalidState)
	}
	if err := cfg.Validate(); err != nil {
		return err
	}
	if !p.haveRX || !p.haveTX {
		return fmt.Errorf("i2s: declare both lines (SetRX, SetTX) before Configure: %w", devices.ErrInvalidState)
	}
	mclk, err := resolveMCLK(p.rxLine, p.txLine)
	if err != nil {
		return err
	}
	p.mclkPin = mclk
	needMCLK := mclk != NoPin
	if active != nil && active != p {
		return fmt.Errorf("i2s: PIO0 and the DMA channels are in use by another port: %w", devices.ErrInvalidState)
	}
	sysHz, err := sysfreq.Hz() // the clock the chip runs at, read from its registers; the port never writes it
	if err != nil {
		return err
	}
	clock, err := cfg.Resolve(sysHz)
	if err != nil {
		return err
	}
	p.cfg, p.clock = cfg, clock
	p.lead = txLead(p.rxLine.Format, p.txLine.Format)

	// Bring PIO0 and the DMA out of reset.
	const blocks = rp.RESETS_RESET_PIO0 | rp.RESETS_RESET_DMA
	rp.RESETS.RESET.ClearBits(blocks)
	for !rp.RESETS.RESET_DONE.HasBits(blocks) {
	}

	rp.PIO0.CTRL.ClearBits(pioAllSMs << pioCtrlSMEnable) // SM_ENABLE: all state machines off

	mem := (*[32]volatile.Register32)(unsafe.Pointer(&rp.PIO0.INSTR_MEM0))
	data := i2sPIOData()
	for i, w := range data {
		mem[i].Set(uint32(w))
	}
	mclkProg := i2sPIOMCLK()
	for i, w := range mclkProg {
		mem[i2sMCLKOrigin+i].Set(uint32(w))
	}

	for _, pin := range [...]machine.Pin{machine.Pin(p.clocks.BCK), machine.Pin(p.clocks.BCK + 1), machine.Pin(p.txLine.Pin), machine.Pin(p.rxLine.Pin)} {
		pin.Configure(machine.PinConfig{Mode: machine.PinPIO0})
	}

	div := clock.Div << rp.PIO0_SM0_CLKDIV_INT_Pos // integer divider: the fraction is 0
	d := smRegs(smData)
	d.clkdiv.Set(div)
	d.execctrl.Set(i2sDataWrapBottom<<rp.PIO0_SM0_EXECCTRL_WRAP_BOTTOM_Pos | i2sDataWrapTop<<rp.PIO0_SM0_EXECCTRL_WRAP_TOP_Pos)
	d.shiftctrl.Set(1<<rp.PIO0_SM0_SHIFTCTRL_AUTOPUSH_Pos | 1<<rp.PIO0_SM0_SHIFTCTRL_AUTOPULL_Pos) // shift left, 32-bit threshold
	d.pinctrl.Set(uint32(p.txLine.Pin)<<rp.PIO0_SM0_PINCTRL_OUT_BASE_Pos |
		uint32(p.clocks.BCK)<<rp.PIO0_SM0_PINCTRL_SIDESET_BASE_Pos |
		uint32(p.rxLine.Pin)<<rp.PIO0_SM0_PINCTRL_IN_BASE_Pos |
		1<<rp.PIO0_SM0_PINCTRL_OUT_COUNT_Pos |
		2<<rp.PIO0_SM0_PINCTRL_SIDESET_COUNT_Pos)
	d.setPindirs(uint32(p.clocks.BCK), 2, true)
	d.setPindirs(uint32(p.rxLine.Pin), 1, false)
	d.setPindirs(uint32(p.txLine.Pin), 1, true) // last: when the lines share a pin it stays an output, and the input reads the pad

	if needMCLK {
		m := smRegs(smMCLK)
		machine.Pin(p.mclkPin).Configure(machine.PinConfig{Mode: machine.PinPIO0})
		m.clkdiv.Set(div)
		m.execctrl.Set(i2sMCLKOrigin<<rp.PIO0_SM0_EXECCTRL_WRAP_BOTTOM_Pos | (i2sMCLKOrigin+i2sMCLKLen-1)<<rp.PIO0_SM0_EXECCTRL_WRAP_TOP_Pos)
		m.shiftctrl.Set(0)
		m.pinctrl.Set(uint32(p.mclkPin)<<rp.PIO0_SM0_PINCTRL_SIDESET_BASE_Pos | 1<<rp.PIO0_SM0_PINCTRL_SIDESET_COUNT_Pos)
		m.setPindirs(uint32(p.mclkPin), 1, true)
	}

	p.armGuards()
	p.words = uint32(cfg.BlockFrames * 2)
	return nil
}

// Start clears the transfers, arms the DMA and starts all state machines in the same clock cycle. The transmitted audio is silence until the
// caller writes a block. The first block received holds no valid audio (the converter is still synchronising): take it and drop it.
func (p *RP2040) Start() error {
	if p.started {
		return fmt.Errorf("i2s: already running: %w", devices.ErrInvalidState)
	}
	if p.clock.Div == 0 {
		return fmt.Errorf("i2s: start before configure: %w", devices.ErrInvalidState)
	}
	if active != nil && active != p {
		return fmt.Errorf("i2s: PIO0 and the DMA channels are in use by another port: %w", devices.ErrInvalidState)
	}
	active = p
	words := p.words
	for b := range 2 {
		clear(p.tx[b][:])
		clear(p.rx[b][:])
	}
	p.restart(words) // the bookkeeping: every count zero, the first block is block 0, nothing held
	e := i2sExtremesRestart()
	p.noticeLagMax, p.offMin, p.offMax = e.lagMax, e.offMin, e.offMax
	p.windowSeen = volatile.LoadUint32(&p.windowReq)
	p.rxBad, p.rxBadWord, p.rxBadIndex, p.skewOdd, p.oddRun, p.txStall, p.rxStall = 0, 0, 0, 0, 0, 0, 0
	volatile.StoreUint32(&p.park, 0)

	// State machines: reset the FIFOs (join twice drops their contents), restart, preload x and the shift registers for the two formats, and
	// jump to the start.
	d := smRegs(smData)
	const fjoinRX = 1 << rp.PIO0_SM0_SHIFTCTRL_FJOIN_RX_Pos
	d.shiftctrl.SetBits(fjoinRX)
	d.shiftctrl.ClearBits(fjoinRX)
	rp.PIO0.CTRL.SetBits(pioBit(smData) << pioCtrlSMRestart) // SM_RESTART for the data state machine
	d.instr.Set(uint32(pioSetX(i2sInitialX)))
	for _, ins := range i2sRXPreload(p.rxLine.Format) {
		d.instr.Set(uint32(ins))
	}
	for _, ins := range i2sTXPreload(p.txLine.Format) {
		d.instr.Set(uint32(ins))
	}
	d.instr.Set(uint32(pioJmp(0)))
	enable := pioBit(smData)
	if p.mclkPin != NoPin {
		rp.PIO0.CTRL.SetBits(pioBit(smMCLK) << pioCtrlSMRestart) // SM_RESTART
		smRegs(smMCLK).instr.Set(uint32(pioJmp(i2sMCLKOrigin)))
		enable |= pioBit(smMCLK)
	}

	// DMA: ping-pong TX on 0/1 and RX on 2/3, each pair chained to the other.
	txFIFO := uint32(uintptr(unsafe.Pointer(&rp.PIO0.TXF0)))
	rxFIFO := uint32(uintptr(unsafe.Pointer(&rp.PIO0.RXF0)))
	for b := range uint32(2) {
		tx, rx := dmaCh(i2sTXChan+b), dmaCh(i2sRXChan+b)
		tx.readAddr.Set(uint32(uintptr(unsafe.Pointer(&p.tx[b][0]))))
		tx.writeAddr.Set(txFIFO)
		tx.transCount.Set(words)
		tx.al1Ctrl.Set(dmaCtrl(dmaDREQPIO0TX0, i2sTXChan+1-b, true, false))
		rx.readAddr.Set(rxFIFO)
		rx.writeAddr.Set(uint32(uintptr(unsafe.Pointer(&p.rx[b][0]))))
		rx.transCount.Set(words)
		rx.al1Ctrl.Set(dmaCtrl(dmaDREQPIO0RX0, i2sRXChan+1-b, false, true))
	}
	rp.DMA.INTR.Set(0xF) // clear stale completions
	// the interrupt of the two receive channels goes through the DMA device: only their bits of INTE0, and its vector
	if !p.polled {
		for b := range dma.Channel(2) {
			if err := dma.EnableInterrupt(dma.Channel(i2sRXChan)+b, i2sDMAHandler); err != nil {
				for ; b > 0; b-- {
					dma.DisableInterrupt(dma.Channel(i2sRXChan) + b - 1)
				}
				active = nil // nothing is running yet: the transfers are triggered below
				return fmt.Errorf("i2s: receive interrupt: %w", err)
			}
		}
	}
	// Trigger the first channel of each pair; the chain does the rest.
	dmaCh(i2sRXChan).ctrlTrig.Set(dmaCtrl(dmaDREQPIO0RX0, i2sRXChan+1, false, true))
	dmaCh(i2sTXChan).ctrlTrig.Set(dmaCtrl(dmaDREQPIO0TX0, i2sTXChan+1, true, false))

	// Go: one write enables the state machines (SM_ENABLE) and restarts their clock dividers (CLKDIV_RESTART) in the same cycle, so the clocks
	// stay in phase.
	rp.PIO0.CTRL.SetBits(enable<<pioCtrlSMEnable | enable<<pioCtrlClkdivRestart)
	p.started = true
	return nil
}

// Stop halts the state machines and the DMA and lets go of the chip's port: another port, or this one again, can Configure and Start.
func (p *RP2040) Stop() error {
	if !p.started {
		if active == p {
			active = nil
		}
		return nil
	}
	rp.PIO0.CTRL.ClearBits(pioAllSMs << pioCtrlSMEnable) // SM_ENABLE: the state machines stop
	if !p.polled {
		dma.DisableInterrupt(i2sRXChan)
		dma.DisableInterrupt(i2sRXChan + 1)
	}
	rp.DMA.CHAN_ABORT.Set(0xF)
	for rp.DMA.CHAN_ABORT.Get() != 0 {
	}
	p.started = false
	active = nil
	return nil
}

// Ready services the DMA (polled port: it re-arms a finished block's channels) and reports whether a received block is waiting: the next
// Take returns at once. The audio core polls it, so a cycle count that starts at the poll which found the block covers the port's own work
// too (the re-arm here, Take and Release), not only the caller's. On a port that is not polled it only reports.
//
//go:section .ramfuncs
//go:noinline
func (p *RP2040) Ready() bool {
	if p == nil { // explicit, so the compiler adds no nil-check panic call (a call into flash)
		return false
	}
	if p.polled {
		service(p, rp.DMA.INTR.Get()&(1<<i2sRXChan|1<<(i2sRXChan+1)))
	}
	return volatile.LoadUint32(&p.done) != p.taken
}

// Take waits for the next received block, servicing the DMA itself when the port is polled, and hands it out: the words just received and
// the words to fill for transmission, BlockFrames*2 each, yours until Release. The transmit words are what the DMA played two blocks ago
// until you write them: write all of them, in time (see RP2040). Take returns ErrBlockHeld while a block is out.
//
// Take spins: it never yields to the scheduler (runtime.Gosched is a call into flash). A caller that shares its core with other goroutines
// waits with its own loop (for !port.Ready() { runtime.Gosched() }), after which Take returns at once.
//
// A caller that was too late for blocks gets the newest one; the blocks skipped are counted (Stats.Skips) and the transmit halves they
// would have refilled play again. The port never writes a half the DMA may be reading.
//
// Take, Release, Ready and what they call (service, health, rearm and the book) are RAM-resident and call nothing in flash: an audio core
// that polls the port and runs its own work from RAM fetches nothing from flash, so the other core's use of the flash cache cannot slow it,
// and a flash erase or program does not stop it. Every compiler-inserted check (nil, bounds, slice) is written so that none is emitted, and
// scripts/check-ramfuncs.sh fails the build of an image when one is. The only flash these read is an error's type word, which they return
// and never read, and the memory-mapped registers.
//
//go:section .ramfuncs
//go:noinline
func (p *RP2040) Take() (Block, error) {
	if p == nil || !p.started { // the nil test is explicit, so the compiler adds no nil-check panic call (a call into flash)
		return Block{}, errTakeBeforeStart
	}
	if p.held {
		return Block{}, ErrBlockHeld
	}
	for volatile.LoadUint32(&p.done) == p.taken {
		if p.polled {
			service(p, rp.DMA.INTR.Get()&(1<<i2sRXChan|1<<(i2sRXChan+1)))
		}
	}
	blk, err := handOut(&p.book, &p.rx, &p.tx, volatile.LoadUint32(&p.done)) // skips what a late core or a refused re-arm left behind (book.go), writes nothing
	if err != nil {
		return Block{}, err
	}
	p.health(blk.Seq&1, blk.RX)
	return blk, nil
}

// Release gives the block back. The port reads the DMA's state to tell whether the block came back in time and counts it if not
// (Stats.LateReleases); an error means the block was not held (never taken, released twice, an old copy), and nothing changed.
//
//go:section .ramfuncs
//go:noinline
func (p *RP2040) Release(b Block) error {
	if p == nil { // explicit, so the compiler adds no nil-check panic call (a call into flash)
		return ErrNotHeld
	}
	tx := dmaCh(i2sTXChan + b.Seq&1)
	_, err := p.release(b.Seq, volatile.LoadUint32(&p.done), i2sBusy(tx.al1Ctrl.Get()))
	return err
}

// health samples the DMA at the moment a finished block is noticed: how far the other receive channel has already got (the lateness: it must
// stay well under a block, or a re-arm can come after the chain fired), the offset between the words the state machine has taken from the
// transmit FIFO and the words it has pushed into the receive FIFO (the lead while the two stay in step: see txLead), and whether the received
// words look like whole 24-bit samples (the low byte must be zero). The offset is read as the DMA progress, the FIFO levels, and the progress
// again, retried (at most i2sSampleTries times) until no word moved between the reads; a sample that never settles is dropped, not counted. A
// few register reads and a loop, no allocation; Take calls it, so the audio core only.
//
//go:section .ramfuncs
//go:noinline
func (p *RP2040) health(b uint32, rx []uint32) {
	e := i2sExtremes{volatile.LoadUint32(&p.noticeLagMax), volatile.LoadUint32(&p.offMin), volatile.LoadUint32(&p.offMax)}
	var restart bool
	if p.windowSeen, restart = i2sNewWindow(volatile.LoadUint32(&p.windowReq), p.windowSeen); restart {
		e = i2sExtremesRestart()
	}
	o := 1 - b
	var s i2sProgress
	for try := 0; try < i2sSampleTries; try++ {
		s = i2sReadProgress(o, int32(p.words))
		if s.stable() {
			break
		}
	}
	e = e.lag(uint32(s.pr0))
	if s.stable() {
		off := s.offset()
		e = e.offset(off)
		var counted bool
		if p.oddRun, counted = i2sSkewRun(p.oddRun, skewOdd(off, p.lead)); counted {
			volatile.StoreUint32(&p.skewOdd, volatile.LoadUint32(&p.skewOdd)+1)
		}
	}
	volatile.StoreUint32(&p.noticeLagMax, e.lagMax)
	volatile.StoreUint32(&p.offMin, e.offMin)
	volatile.StoreUint32(&p.offMax, e.offMax)
	if i, w, bad := firstLowByteWord(rx); bad {
		volatile.StoreUint32(&p.rxBadWord, w)
		volatile.StoreUint32(&p.rxBadIndex, uint32(i))
		volatile.StoreUint32(&p.rxBad, volatile.LoadUint32(&p.rxBad)+1)
	}
	// The state machine's stall flags are sticky: set when it waited for a transmit word that was not there (underrun) or a receive FIFO slot
	// that was not free (overrun). Block 0 holds no valid audio and the machines have just started: its flags are cleared, not counted.
	const stallMask = 1<<(rp.PIO0_FDEBUG_TXSTALL_Pos+smData) | 1<<(rp.PIO0_FDEBUG_RXSTALL_Pos+smData)
	tx, rxs := fifoStalls(rp.PIO0.FDEBUG.Get(), smData)
	if tx || rxs {
		rp.PIO0.FDEBUG.Set(stallMask) // write 1 to clear
		if p.seq != 0 {
			if tx {
				volatile.StoreUint32(&p.txStall, volatile.LoadUint32(&p.txStall)+1)
			}
			if rxs {
				volatile.StoreUint32(&p.rxStall, volatile.LoadUint32(&p.rxStall)+1)
			}
		}
	}
}

// i2sReadProgress reads the progress of the DMA channels of half o (transmit, receive), the FIFO levels of the data state machine, and the
// progress again, for i2sProgress. words is the block length.
//
//go:section .ramfuncs
//go:noinline
func i2sReadProgress(o uint32, words int32) (s i2sProgress) {
	tx, rx := dmaCh(i2sTXChan+o), dmaCh(i2sRXChan+o)
	s.pt0 = words - int32(tx.transCount.Get())
	s.pr0 = words - int32(rx.transCount.Get())
	fl := rp.PIO0.FLEVEL.Get() // levels of the data state machine: TX0 bits 3:0, RX0 bits 7:4
	s.txLevel = int32(fl & rp.PIO0_FLEVEL_TX0_Msk >> rp.PIO0_FLEVEL_TX0_Pos)
	s.rxLevel = int32(fl & rp.PIO0_FLEVEL_RX0_Msk >> rp.PIO0_FLEVEL_RX0_Pos)
	s.pt1 = words - int32(tx.transCount.Get())
	s.pr1 = words - int32(rx.transCount.Get())
	return s
}

// Stats returns the cumulative counters and the current window's extremes. Any core; each field is a volatile load, so the set is not one
// instant (a block may complete between two of them).
func (p *RP2040) Stats() Stats {
	return Stats{
		Blocks: volatile.LoadUint32(&p.done), Skips: volatile.LoadUint32(&p.skips), Drops: volatile.LoadUint32(&p.drops),
		Resyncs: volatile.LoadUint32(&p.resyncs), BusyHits: volatile.LoadUint32(&p.busyHits), LateReleases: volatile.LoadUint32(&p.late),
		RXBad: volatile.LoadUint32(&p.rxBad), RXBadWord: volatile.LoadUint32(&p.rxBadWord), RXBadIndex: volatile.LoadUint32(&p.rxBadIndex),
		SkewOdd: volatile.LoadUint32(&p.skewOdd), TXStall: volatile.LoadUint32(&p.txStall), RXStall: volatile.LoadUint32(&p.rxStall),
		NoticeLagMax: volatile.LoadUint32(&p.noticeLagMax), OffMin: int32(volatile.LoadUint32(&p.offMin)), OffMax: int32(volatile.LoadUint32(&p.offMax)),
		Lead: p.lead, Words: p.words, Seq: volatile.LoadUint32(&p.seq),
	}
}

// NewWindow starts a new window for the extremes NoticeLagMax, OffMin and OffMax: it only increments a request counter, and the audio core, the
// only writer of the extremes, restarts them at its next block (so Stats called right after it still shows the old window for up to one block).
// One core calls it (the increment is not atomic), once per report; the counters are not touched.
func (p *RP2040) NewWindow() {
	volatile.StoreUint32(&p.windowReq, volatile.LoadUint32(&p.windowReq)+1)
}

// i2sDMAHandler runs when a receive block is complete, called by the DMA device's interrupt with the channel (the device has already
// acknowledged it). It re-arms that receive channel and the transmit channel of the same block for their next turn: the other channel of each
// pair is running by then, and the chain restarts these two without the CPU.
func i2sDMAHandler(c dma.Channel) {
	if p := active; p != nil { // cleared by Stop, after the interrupt is disabled: a late one finds nothing to serve
		service(p, 1<<c.Num())
	}
}

// service re-arms the channels of each completed receive block in ints (bits for the receive channels) and counts the block. In polled mode
// ints is the raw status, and the bits are cleared here.
//
//go:section .ramfuncs
//go:noinline
func service(p *RP2040, ints uint32) {
	rp.DMA.INTR.Set(ints) // write 1 to clear the raw bits (INTS0 already cleared them in interrupt mode)
	for b := range uint32(2) {
		if ints&(1<<(i2sRXChan+b)) == 0 {
			continue
		}
		p.complete(!rearm(p, b, p.words))
	}
}
