//go:build rp2040

package devices

import (
	"device/rp"
	"fmt"
	"machine"
	"runtime"
	"runtime/interrupt"
	"runtime/volatile"
	"unsafe"
)

// RP2040I2SPins names the pins of the port. BCK and the pin after it (LRCK)
// must be consecutive: the state machine drives both with one side-set.
type RP2040I2SPins struct {
	BCK  machine.Pin // bit clock; LRCK is BCK+1
	DOUT machine.Pin // to the DAC's data input
	DIN  machine.Pin // from the ADC's data output
	// MCLK is the master clock for converters that need it (256 fs), or
	// machine.NoPin to leave it undriven.
	MCLK machine.Pin
	// HasFSYNC makes the port drive FSYNC on the pin FSYNC (any free GPIO), for
	// ADCs that need a frame-sync input: a 2 x LRCK pulse rising one BCK after
	// each LRCK edge. FSYNC is ignored while HasFSYNC is false.
	HasFSYNC bool
	FSYNC    machine.Pin
}

// RP2040I2S is a full-duplex I2S port in master mode: it makes MCLK, BCK and
// LRCK and moves 24-bit stereo samples in and out with PIO and DMA, without
// the CPU touching a sample until Next hands over a block.
//
// It uses PIO0 (state machine 0 for the data and clocks, 1 for MCLK), DMA
// channels 0 to 3 and the DMA_IRQ_0 interrupt, so there is one port per chip.
// Transfers are ping-pong: while the CPU works on one block the DMA moves the
// other.
//
// The state machines run from the system clock with a fractional divider, so
// MCLK and BCK carry up to one system-clock period of jitter. A converter with
// its own clock recovery (PCM5102) does not mind; one that clocks its
// modulator from MCLK (PCM1808, CS4344) trades some noise floor for it. That
// is a property of the divider, not measured here.
type RP2040I2S struct {
	pins    RP2040I2SPins
	cfg     I2SConfig
	div     uint32
	started bool
	polled  bool
}

var _ I2S = (*RP2040I2S)(nil)

// DMA channels: TX ping-pong on 0 and 1, RX on 2 and 3.
const (
	i2sTXChan = 0
	i2sRXChan = 2

	dmaDREQPIO0TX0 = 0
	dmaDREQPIO0RX0 = 4

	smData  = 0
	smMCLK  = 1
	smFSYNC = 2
)

// Shared with the interrupt handler. done is written by the handler only;
// taken, overruns and the other fields by the caller of Next only.
type i2sStateType struct {
	guardBeforeTX [i2sGuardWords]uint32
	tx            [2][I2SMaxBlockFrames * 2]uint32
	guardBetween  [i2sGuardWords]uint32
	rx            [2][I2SMaxBlockFrames * 2]uint32
	guardAfterRX  [i2sGuardWords]uint32
	words         uint32
	done          uint32
	taken         uint32
	overruns      uint32
	// Health counters: written by Next (the audio core) only, read by Stats (any core) through volatile loads.
	statReset uint32 // set by Stats(true); Next clears the counters and this word
	lateMax   uint32 // the most words the next receive channel had moved when Next noticed a finished block
	offMin    uint32 // the smallest (an int32 kept as bits) transmit-minus-receive progress of that channel, in words
	offMax    uint32 // the largest (an int32 kept as bits)
	rxBad     uint32 // blocks whose received words had bits set in their low byte (a misaligned or slipped frame)
	seq       uint32 // the sequence number (the DMA completion count, from 0 at Start) of the block Next returned last
	drops     uint32 // block pairs dropped because the audio core was late (their transmit twins were cleared, not replayed)
	resyncs   uint32 // late events (each drops one or more pairs)
	skewOdd   uint32 // blocks sampled with an odd word skew between transmit and receive (see I2SSkew)
	busyHits  uint32 // re-arms skipped because the channel was still running (a fault: see i2sRearm); written by the service, either core
	busySeen  uint32 // busyHits as Next last handled it
	// The left-justified realignment's state, shared by Next and I2SServeInRAM, so the stream stays continuous across a flash write.
	rxCarry [2]uint32 // the last two raw receive words
	rxLJ    uint32    // 1 when the receive words need I2SRealignLeftJustified
}

var i2sState i2sStateType

var i2sInUse bool

const (
	i2sGuardWords   = 4
	i2sGuardPattern = 0xC0DEF00D
)

// Guard areas that CheckGuards returns.
const (
	GuardBeforeTX = 1 << iota // the words in front of the transmit buffers
	GuardBetween              // between the transmit and the receive buffers
	GuardAfterRX              // behind the receive buffers
)

// CheckGuards returns which of the guard words around the DMA buffers were
// overwritten since Configure (a bit set of Guard...; 0 = all intact). A DMA
// transfer longer than its buffer, or a stray write, shows here.
func (p *RP2040I2S) CheckGuards() (hit int) {
	for i := range i2sGuardWords {
		if i2sState.guardBeforeTX[i] != i2sGuardPattern {
			hit |= GuardBeforeTX
		}
		if i2sState.guardBetween[i] != i2sGuardPattern {
			hit |= GuardBetween
		}
		if i2sState.guardAfterRX[i] != i2sGuardPattern {
			hit |= GuardAfterRX
		}
	}
	return hit
}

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

// NewRP2040I2S returns the port on the given pins. Nothing is configured
// until Configure.
func NewRP2040I2S(pins RP2040I2SPins) (*RP2040I2S, error) {
	if i2sInUse {
		return nil, fmt.Errorf("i2s: the PIO0 port is already in use: %w", ErrInvalidState)
	}
	const lastPin = 29
	for _, p := range []machine.Pin{pins.BCK + 1, pins.DOUT, pins.DIN} {
		if p > lastPin {
			return nil, fmt.Errorf("i2s: pin %d is not a GPIO of the chip: %w", p, ErrInvalidValue)
		}
	}
	if pins.MCLK != machine.NoPin && pins.MCLK > lastPin {
		return nil, fmt.Errorf("i2s: MCLK pin %d is not a GPIO of the chip: %w", pins.MCLK, ErrInvalidValue)
	}
	i2sInUse = true
	return &RP2040I2S{pins: pins}, nil
}

// Configure loads the programs and sets the clocks and pins. The system clock
// sets which rates are reachable; the rate the divider really gives is
// ActualRate.
func (p *RP2040I2S) Configure(cfg I2SConfig) error {
	if p.started {
		return fmt.Errorf("i2s: configure while running: %w", ErrInvalidState)
	}
	if err := cfg.Validate(); err != nil {
		return err
	}
	div, err := I2SClockDivider(machine.CPUFrequency(), cfg.SampleRate)
	if err != nil {
		return err
	}
	p.cfg, p.div = cfg, div

	// Bring PIO0 and the DMA out of reset.
	const blocks = rp.RESETS_RESET_PIO0 | rp.RESETS_RESET_DMA
	rp.RESETS.RESET.ClearBits(blocks)
	for !rp.RESETS.RESET_DONE.HasBits(blocks) {
	}

	rp.PIO0.CTRL.ClearBits(0xF) // all state machines off

	mem := (*[32]volatile.Register32)(unsafe.Pointer(&rp.PIO0.INSTR_MEM0))
	data := i2sPIOData()
	for i, w := range data {
		mem[i].Set(uint32(w))
	}
	mclk := i2sPIOMCLK()
	for i, w := range mclk {
		mem[i2sMCLKOrigin+i].Set(uint32(w))
	}

	for _, pin := range []machine.Pin{p.pins.BCK, p.pins.BCK + 1, p.pins.DOUT, p.pins.DIN} {
		pin.Configure(machine.PinConfig{Mode: machine.PinPIO0})
	}

	d := smRegs(smData)
	d.clkdiv.Set(div << 8)
	d.execctrl.Set(i2sDataWrapBottom<<rp.PIO0_SM0_EXECCTRL_WRAP_BOTTOM_Pos | i2sDataWrapTop<<rp.PIO0_SM0_EXECCTRL_WRAP_TOP_Pos)
	d.shiftctrl.Set(1<<rp.PIO0_SM0_SHIFTCTRL_AUTOPUSH_Pos | 1<<rp.PIO0_SM0_SHIFTCTRL_AUTOPULL_Pos) // shift left, 32-bit threshold
	d.pinctrl.Set(uint32(p.pins.DOUT)<<rp.PIO0_SM0_PINCTRL_OUT_BASE_Pos |
		uint32(p.pins.BCK)<<rp.PIO0_SM0_PINCTRL_SIDESET_BASE_Pos |
		uint32(p.pins.DIN)<<rp.PIO0_SM0_PINCTRL_IN_BASE_Pos |
		1<<rp.PIO0_SM0_PINCTRL_OUT_COUNT_Pos |
		2<<rp.PIO0_SM0_PINCTRL_SIDESET_COUNT_Pos)
	d.setPindirs(uint32(p.pins.BCK), 2, true)
	d.setPindirs(uint32(p.pins.DOUT), 1, true)
	d.setPindirs(uint32(p.pins.DIN), 1, false)

	m := smRegs(smMCLK)
	if p.pins.MCLK != machine.NoPin {
		p.pins.MCLK.Configure(machine.PinConfig{Mode: machine.PinPIO0})
		m.clkdiv.Set(div << 8)
		m.execctrl.Set(i2sMCLKOrigin<<rp.PIO0_SM0_EXECCTRL_WRAP_BOTTOM_Pos | (i2sMCLKOrigin+i2sMCLKLen-1)<<rp.PIO0_SM0_EXECCTRL_WRAP_TOP_Pos)
		m.shiftctrl.Set(0)
		m.pinctrl.Set(uint32(p.pins.MCLK)<<rp.PIO0_SM0_PINCTRL_SIDESET_BASE_Pos | 1<<rp.PIO0_SM0_PINCTRL_SIDESET_COUNT_Pos)
		m.setPindirs(uint32(p.pins.MCLK), 1, true)
	}

	if p.pins.HasFSYNC {
		fs := i2sPIOFSYNC()
		for i, w := range fs {
			mem[i2sFSYNCOrigin+i].Set(uint32(w))
		}
		p.pins.FSYNC.Configure(machine.PinConfig{Mode: machine.PinPIO0})
		f := smRegs(smFSYNC)
		f.clkdiv.Set(div << 8)
		f.execctrl.Set(i2sFSYNCOrigin<<rp.PIO0_SM0_EXECCTRL_WRAP_BOTTOM_Pos | (i2sFSYNCOrigin+i2sFSYNCLen-1)<<rp.PIO0_SM0_EXECCTRL_WRAP_TOP_Pos)
		f.shiftctrl.Set(0)
		f.pinctrl.Set(1<<rp.PIO0_SM0_PINCTRL_SET_COUNT_Pos | uint32(p.pins.FSYNC)<<rp.PIO0_SM0_PINCTRL_SET_BASE_Pos)
		f.setPindirs(uint32(p.pins.FSYNC), 1, true)
	}

	for i := range i2sGuardWords {
		i2sState.guardBeforeTX[i] = i2sGuardPattern
		i2sState.guardBetween[i] = i2sGuardPattern
		i2sState.guardAfterRX[i] = i2sGuardPattern
	}
	i2sState.words = uint32(cfg.BlockFrames * 2)
	i2sState.rxLJ = 0
	if cfg.RXFormat == I2SLeftJustified {
		i2sState.rxLJ = 1
	}
	return nil
}

// SetPolled selects polled mode, before Start: the DMA completion interrupt
// is not enabled, and Next services the DMA itself while it waits. Use it to
// run the port on the second core: Start (any core) and Next (the audio core
// only) then need no interrupt on that core. In polled mode only one core may
// call Next.
func (p *RP2040I2S) SetPolled(on bool) error {
	if p.started {
		return fmt.Errorf("i2s: set polled while running: %w", ErrInvalidState)
	}
	p.polled = on
	return nil
}

// ActualRate returns the sample rate the clock divider really gives, in Hz.
// It is valid after Configure.
func (p *RP2040I2S) ActualRate() uint32 {
	return I2SActualRate(machine.CPUFrequency(), p.div)
}

// Start clears the transfers, arms the DMA and starts all state machines in
// the same clock cycle. The transmitted audio is silence until the caller
// writes a block.
func (p *RP2040I2S) Start() error {
	if p.started {
		return fmt.Errorf("i2s: already running: %w", ErrInvalidState)
	}
	if p.div == 0 {
		return fmt.Errorf("i2s: start before configure: %w", ErrInvalidState)
	}
	st := &i2sState
	words := st.words
	for b := range 2 {
		clear(st.tx[b][:])
		clear(st.rx[b][:])
	}
	volatile.StoreUint32(&st.done, 0)
	st.taken, st.overruns = 0, 0
	st.lateMax, st.offMin, st.offMax, st.rxBad = 0, 0x7FFFFFFF, 0x80000000, 0
	st.seq, st.drops, st.resyncs = 0, 0, 0
	st.skewOdd, st.busyHits, st.busySeen = 0, 0, 0
	st.rxCarry = [2]uint32{}

	// State machines: reset the FIFOs (join twice drops their contents),
	// restart, preload x and jump to the start.
	useMCLK := p.pins.MCLK != machine.NoPin
	d := smRegs(smData)
	const fjoinRX = 1 << rp.PIO0_SM0_SHIFTCTRL_FJOIN_RX_Pos
	d.shiftctrl.SetBits(fjoinRX)
	d.shiftctrl.ClearBits(fjoinRX)
	rp.PIO0.CTRL.SetBits(1 << 4) // SM_RESTART for state machine 0
	d.instr.Set(uint32(pioSetX(i2sInitialX)))
	d.instr.Set(uint32(pioJmp(0)))
	enable := uint32(1 << smData)
	if useMCLK {
		rp.PIO0.CTRL.SetBits(1 << (4 + smMCLK))
		smRegs(smMCLK).instr.Set(uint32(pioJmp(i2sMCLKOrigin)))
		enable |= 1 << smMCLK
	}

	if p.pins.HasFSYNC {
		rp.PIO0.CTRL.SetBits(1 << (4 + smFSYNC))
		smRegs(smFSYNC).instr.Set(uint32(pioSetX(i2sFSYNCInitialX)))
		smRegs(smFSYNC).instr.Set(uint32(pioJmp(i2sFSYNCOrigin)))
		enable |= 1 << smFSYNC
	}

	// DMA: ping-pong TX on 0/1 and RX on 2/3, each pair chained to the other.
	txFIFO := uint32(uintptr(unsafe.Pointer(&rp.PIO0.TXF0)))
	rxFIFO := uint32(uintptr(unsafe.Pointer(&rp.PIO0.RXF0)))
	for b := range uint32(2) {
		tx, rx := dmaCh(i2sTXChan+b), dmaCh(i2sRXChan+b)
		tx.readAddr.Set(uint32(uintptr(unsafe.Pointer(&st.tx[b][0]))))
		tx.writeAddr.Set(txFIFO)
		tx.transCount.Set(words)
		tx.al1Ctrl.Set(dmaCtrl(dmaDREQPIO0TX0, i2sTXChan+1-b, true, false))
		rx.readAddr.Set(rxFIFO)
		rx.writeAddr.Set(uint32(uintptr(unsafe.Pointer(&st.rx[b][0]))))
		rx.transCount.Set(words)
		rx.al1Ctrl.Set(dmaCtrl(dmaDREQPIO0RX0, i2sRXChan+1-b, false, true))
	}
	rp.DMA.INTR.Set(0xF) // clear stale completions
	if !p.polled {
		rp.DMA.INTE0.Set(1<<i2sRXChan | 1<<(i2sRXChan+1))
		interrupt.New(rp.IRQ_DMA_IRQ_0, i2sDMAHandler).Enable()
	}
	// Trigger the first channel of each pair; the chain does the rest.
	dmaCh(i2sRXChan).ctrlTrig.Set(dmaCtrl(dmaDREQPIO0RX0, i2sRXChan+1, false, true))
	dmaCh(i2sTXChan).ctrlTrig.Set(dmaCtrl(dmaDREQPIO0TX0, i2sTXChan+1, true, false))

	// Go: clock dividers restart and the state machines enable together.
	rp.PIO0.CTRL.SetBits(enable | enable<<8)
	p.started = true
	return nil
}

// Stop halts the state machines and the DMA.
func (p *RP2040I2S) Stop() error {
	if !p.started {
		return nil
	}
	rp.PIO0.CTRL.ClearBits(0xF)
	if !p.polled {
		interrupt.New(rp.IRQ_DMA_IRQ_0, i2sDMAHandler).Disable()
	}
	rp.DMA.INTE0.Set(0)
	rp.DMA.CHAN_ABORT.Set(0xF)
	for rp.DMA.CHAN_ABORT.Get() != 0 {
	}
	p.started = false
	return nil
}

// Next implements I2S. It waits by yielding to the scheduler.
func (p *RP2040I2S) Next() (rx, tx []uint32) {
	st := &i2sState
	for volatile.LoadUint32(&st.done) == st.taken {
		if p.polled {
			i2sService(rp.DMA.INTR.Get() & (1<<i2sRXChan | 1<<(i2sRXChan+1)))
			continue
		}
		runtime.Gosched()
	}
	done := volatile.LoadUint32(&st.done)
	if hits := volatile.LoadUint32(&st.busyHits); hits != st.busySeen { // a re-arm was refused: the transmit chain is off its block; take the drop path
		st.busySeen = hits
		clear(st.tx[0][:st.words]) // silence, not a replay
		clear(st.tx[1][:st.words])
		volatile.StoreUint32(&st.drops, volatile.LoadUint32(&st.drops)+1)
		volatile.StoreUint32(&st.resyncs, volatile.LoadUint32(&st.resyncs)+1)
		st.rxCarry = [2]uint32{}
		st.taken, _ = i2sRecover(st.taken, done)
	}
	if done-st.taken > 1 { // fell behind: drop the blocks that are too late, resync, and say so
		// The recovery, defined: every block is numbered (st.taken is its sequence number; the next one to return is taken, the newest finished
		// one is done-1). The blocks before the newest are dropped as PAIRS: their received words are not processed and their transmit twins
		// are cleared, because the DMA is about to play them and would otherwise replay what was written two blocks ago (a stale repeat, which
		// sounds like a garble). The left-justified realignment restarts (its carry belongs to a block that is no longer the one before this).
		// Each drop is counted (overruns, drops, resyncs); nothing is replayed silently.
		missed := i2sDropMissed(&st.tx, st.words, st.taken, done)
		st.overruns += missed
		volatile.StoreUint32(&st.drops, volatile.LoadUint32(&st.drops)+missed)
		volatile.StoreUint32(&st.resyncs, volatile.LoadUint32(&st.resyncs)+1)
		st.taken, _ = i2sRecover(st.taken, done)
		st.rxCarry = [2]uint32{}
	}
	volatile.StoreUint32(&st.seq, st.taken) // the sequence number of the block returned now
	b := st.taken & 1
	st.taken++
	rx = st.rx[b][:st.words]
	if p.cfg.RXFormat == I2SLeftJustified {
		I2SRealignLeftJustified(rx, &st.rxCarry)
	}
	st.health(b, rx)
	return rx, st.tx[b][:st.words]
}

// health samples the DMA at the moment a finished block is noticed: how far the other receive channel has already got
// (the lateness: it must stay well under a block, or a re-arm can come after the chain fired), the offset between its
// transmit twin's progress and its own (constant while the two stay in step), and whether the received words look like
// whole 24-bit samples (the low byte must be zero). A few loads and a loop; Next calls it, so the audio core only.
func (st *i2sStateType) health(b uint32, rx []uint32) {
	if volatile.LoadUint32(&st.statReset) != 0 {
		volatile.StoreUint32(&st.lateMax, 0)
		volatile.StoreUint32(&st.offMin, 0x7FFFFFFF)
		volatile.StoreUint32(&st.offMax, 0x80000000)
		volatile.StoreUint32(&st.rxBad, 0)
		volatile.StoreUint32(&st.skewOdd, 0)
		volatile.StoreUint32(&st.statReset, 0)
	}
	o := 1 - b
	pr := int32(st.words) - int32(dmaCh(i2sRXChan+o).transCount.Get())
	pt := int32(st.words) - int32(dmaCh(i2sTXChan+o).transCount.Get())
	if uint32(pr) > volatile.LoadUint32(&st.lateMax) {
		volatile.StoreUint32(&st.lateMax, uint32(pr))
	}
	off := pt - pr
	if off < int32(volatile.LoadUint32(&st.offMin)) {
		volatile.StoreUint32(&st.offMin, uint32(off))
	}
	if off > int32(volatile.LoadUint32(&st.offMax)) {
		volatile.StoreUint32(&st.offMax, uint32(off))
	}
	if I2SSkewOdd(off) {
		volatile.StoreUint32(&st.skewOdd, volatile.LoadUint32(&st.skewOdd)+1)
	}
	var or uint32
	for _, w := range rx {
		or |= w
	}
	if or&0xFF != 0 {
		volatile.StoreUint32(&st.rxBad, volatile.LoadUint32(&st.rxBad)+1)
	}
}

// I2SStats are the port's health counters since the last Stats(true).
type I2SStats struct {
	Blocks   uint32 // receive blocks completed since Start
	Skips    uint32 // blocks the audio core was too late for (it skipped them)
	LateMax  uint32 // the most words (of 2 x block frames) the next receive channel had moved when a finished block was noticed
	OffMin   int32  // the transmit channel's progress minus the receive channel's, smallest, in words
	OffMax   int32  // and largest: a constant pair means the two directions stay in step
	RXBad    uint32 // blocks whose received words had a non-zero low byte
	Words    uint32 // the block length in words
	Seq      uint32 // the sequence number of the last block the audio core took (it counts every block since Start: a jump of more than one is a drop)
	Drops    uint32 // block pairs dropped (late audio core), with their transmit twins cleared
	Resyncs  uint32 // recovery events
	SkewOdd  uint32 // blocks sampled with an odd transmit/receive word skew (the channels swap or mix); 0 on a healthy port
	BusyHits uint32 // block re-arms refused because the DMA channel was still running (never rewritten mid-block); 0 on a healthy port
}

// Stats returns the counters; reset asks the audio core to clear them (it does so at its next block). Any core.
func (p *RP2040I2S) Stats(reset bool) I2SStats {
	st := &i2sState
	s := I2SStats{
		Blocks: volatile.LoadUint32(&st.done), Skips: volatile.LoadUint32(&st.overruns), LateMax: volatile.LoadUint32(&st.lateMax),
		OffMin: int32(volatile.LoadUint32(&st.offMin)), OffMax: int32(volatile.LoadUint32(&st.offMax)), RXBad: volatile.LoadUint32(&st.rxBad), Words: st.words,
		Seq: volatile.LoadUint32(&st.seq), Drops: volatile.LoadUint32(&st.drops), Resyncs: volatile.LoadUint32(&st.resyncs),
		SkewOdd: volatile.LoadUint32(&st.skewOdd), BusyHits: volatile.LoadUint32(&st.busyHits),
	}
	if reset {
		volatile.StoreUint32(&st.statReset, 1)
	}
	return s
}

// Overruns implements I2S.
func (p *RP2040I2S) Overruns() uint32 { return i2sState.overruns }

// i2sDMAHandler runs when a receive block is complete. It re-arms that
// receive channel and the transmit channel of the same block for their next
// turn: the other channel of each pair is running by then, and the chain
// restarts these two without the CPU.
func i2sDMAHandler(interrupt.Interrupt) {
	ints := rp.DMA.INTS0.Get() & (1<<i2sRXChan | 1<<(i2sRXChan+1))
	rp.DMA.INTS0.Set(ints) // write 1 to clear
	i2sService(ints)
}

// i2sService re-arms the channels of each completed receive block in ints
// (bits for the receive channels) and counts the block. In polled mode ints is
// the raw status, and the bits are cleared here.
func i2sService(ints uint32) {
	st := &i2sState
	rp.DMA.INTR.Set(ints) // write 1 to clear the raw bits (INTS0 already cleared them in interrupt mode)
	for b := range uint32(2) {
		if ints&(1<<(i2sRXChan+b)) == 0 {
			continue
		}
		rx := dmaCh(i2sRXChan + b)
		tx := dmaCh(i2sTXChan + b)
		// Never write a running channel: its block would restart at an arbitrary word. A busy channel is a fault, counted and left alone.
		if i2sBusy(rx.al1Ctrl.Get()) || i2sBusy(tx.al1Ctrl.Get()) {
			volatile.StoreUint32(&st.busyHits, volatile.LoadUint32(&st.busyHits)+1)
		} else {
			rx.writeAddr.Set(uint32(uintptr(unsafe.Pointer(&st.rx[b][0]))))
			rx.transCount.Set(st.words)
			tx.readAddr.Set(uint32(uintptr(unsafe.Pointer(&st.tx[b][0]))))
			tx.transCount.Set(st.words)
		}
		volatile.StoreUint32(&st.done, st.done+1)
	}
}
