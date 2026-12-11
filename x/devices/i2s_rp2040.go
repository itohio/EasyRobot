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
	owns    bool // holds the chip's port claim (i2sInUse): taken by NewRP2040I2S, Configure and Start, given back by Stop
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
	guardBeforeTX i2sGuard // canary words around the DMA buffers: they exist only in a build with the tag i2sdebug (i2s_guard_rp2040.go), zero size otherwise
	tx            [2][I2SMaxBlockFrames * 2]uint32
	guardBetween  i2sGuard
	rx            [2][I2SMaxBlockFrames * 2]uint32
	guardAfterRX  i2sGuard
	i2sBook       // the block bookkeeping: words, done, taken, the drop counters, the left-justified carry (i2s_book.go)
	// Health counters: written by Next (the audio core) only, read by Stats (any core) through volatile loads.
	// The counters (rxBad, skewOdd, and in i2sBook the drop counters) only grow: nothing resets them, a reader takes differences. The window extremes
	// (lateMax, offMin, offMax) are restarted by the audio core when windowReq has moved (NewWindow), and by nobody else.
	windowReq  uint32 // incremented by NewWindow (any one core); never reset
	windowSeen uint32 // the windowReq value the audio core last acted on; Next/health only
	lateMax    uint32 // the most words the next receive channel had moved when Next noticed a finished block, this window
	offMin     uint32 // the smallest (an int32 kept as bits) words taken from the transmit FIFO minus words put into the receive FIFO (i2sProgress.offset), this window
	offMax     uint32 // the largest (an int32 kept as bits)
	rxBad      uint32 // blocks whose received words had bits set in their low byte (a misaligned or slipped frame)
	skewOdd    uint32 // runs of i2sOddRun blocks in a row sampled with an odd word skew between transmit and receive (see I2SSkew, i2sSkewRun)
	oddRun     uint32 // the odd-skew blocks in a row so far (i2sSkewRun); written by Next only
	// rxLJ is 1 when the receive words need I2SRealignLeftJustified; the carry it uses (i2sBook.rxCarry) is shared by Next and I2SServeInRAM, so
	// the stream stays continuous across a flash write.
	rxLJ uint32
}

var i2sState i2sStateType

// i2sInUse is the chip's port claim: PIO0 and the DMA channels serve one port value at a time. NewRP2040I2S takes it, Stop gives it back.
var i2sInUse bool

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
	p := &RP2040I2S{pins: pins}
	i2sAcquire(&i2sInUse, &p.owns) // free: checked above
	return p, nil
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
	if !i2sAcquire(&i2sInUse, &p.owns) { // after a Stop this port value gave the claim back: take it again, unless another port has it now
		return fmt.Errorf("i2s: the PIO0 port is in use by another port value: %w", ErrInvalidState)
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

	rp.PIO0.CTRL.ClearBits(pioAllSMs << pioCtrlSMEnable) // SM_ENABLE: all state machines off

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

	i2sState.armGuards()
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
	if !i2sAcquire(&i2sInUse, &p.owns) { // Stop then Start on the same port value, with no Configure between: take the claim again
		return fmt.Errorf("i2s: the PIO0 port is in use by another port value: %w", ErrInvalidState)
	}
	st := &i2sState
	words := st.words
	for b := range 2 {
		clear(st.tx[b][:])
		clear(st.rx[b][:])
	}
	st.restart(words) // the bookkeeping: every count zero, the first block is block 0, the carry clear
	e := i2sExtremesRestart()
	st.lateMax, st.offMin, st.offMax = e.lateMax, e.offMin, e.offMax
	st.windowSeen = volatile.LoadUint32(&st.windowReq)
	st.rxBad, st.skewOdd, st.oddRun = 0, 0, 0

	// State machines: reset the FIFOs (join twice drops their contents),
	// restart, preload x and jump to the start.
	useMCLK := p.pins.MCLK != machine.NoPin
	d := smRegs(smData)
	const fjoinRX = 1 << rp.PIO0_SM0_SHIFTCTRL_FJOIN_RX_Pos
	d.shiftctrl.SetBits(fjoinRX)
	d.shiftctrl.ClearBits(fjoinRX)
	rp.PIO0.CTRL.SetBits(pioBit(smData) << pioCtrlSMRestart) // SM_RESTART for the data state machine
	d.instr.Set(uint32(pioSetX(i2sInitialX)))
	d.instr.Set(uint32(pioJmp(0)))
	enable := pioBit(smData)
	if useMCLK {
		rp.PIO0.CTRL.SetBits(pioBit(smMCLK) << pioCtrlSMRestart) // SM_RESTART
		smRegs(smMCLK).instr.Set(uint32(pioJmp(i2sMCLKOrigin)))
		enable |= pioBit(smMCLK)
	}

	if p.pins.HasFSYNC {
		rp.PIO0.CTRL.SetBits(pioBit(smFSYNC) << pioCtrlSMRestart) // SM_RESTART
		smRegs(smFSYNC).instr.Set(uint32(pioSetX(i2sFSYNCInitialX)))
		smRegs(smFSYNC).instr.Set(uint32(pioJmp(i2sFSYNCOrigin)))
		enable |= pioBit(smFSYNC)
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

	// Go: one write enables the state machines (SM_ENABLE) and restarts their clock dividers (CLKDIV_RESTART) in the same cycle, so the clocks
	// stay in phase.
	rp.PIO0.CTRL.SetBits(enable<<pioCtrlSMEnable | enable<<pioCtrlClkdivRestart)
	p.started = true
	return nil
}

// Stop halts the state machines and the DMA, and gives the chip's port claim back, so a NewRP2040I2S after it works (the same port value can
// Configure and Start again: both take the claim anew). A port that was created and never started (a failed Configure, say) releases its claim
// too.
func (p *RP2040I2S) Stop() error {
	if !p.started {
		i2sRelease(&i2sInUse, &p.owns)
		return nil
	}
	rp.PIO0.CTRL.ClearBits(pioAllSMs << pioCtrlSMEnable) // SM_ENABLE: the state machines stop
	if !p.polled {
		interrupt.New(rp.IRQ_DMA_IRQ_0, i2sDMAHandler).Disable()
	}
	rp.DMA.INTE0.Set(0)
	rp.DMA.CHAN_ABORT.Set(0xF)
	for rp.DMA.CHAN_ABORT.Get() != 0 {
	}
	p.started = false
	i2sRelease(&i2sInUse, &p.owns)
	return nil
}

// Next implements I2S. It waits by yielding to the scheduler.
//
// The block returned in tx is the twin of the receive block just finished, and the DMA plays it after the block now in flight (the other half).
// The deadline for writing it is when the DMA reads its words, not when the next block completes: the transmit FIFO is 4 words deep and the
// DMA keeps it full, so the DMA reads transmit word X of that run 4 words before the state machine pulls it. At the instant the receive block
// completes the state machine has just pulled the first word of the block in flight (and the DMA has read its first five words: four in the FIFO,
// one in the state machine's shift register), so tx[0] is read 2*BlockFrames - 4 word times after that instant, and tx[w] w word times later
// than tx[0], one word time being 1/(2 x sample rate). At 48 kHz and 64-frame blocks (128 words) that is 124 word times = 62 frames = 1.29 ms
// for the first word (the block lasts 1.33 ms), and the last word is read 2.6 ms after the completion. From that budget subtract what passed
// before Next returned (the wake-up after the DMA completion, I2SStats.LateMax shows it in words); a caller that writes tx front to back faster
// than one word per word time (any caller) is safe as long as it starts inside the budget. The port does not count words that were not
// rewritten in time: the DMA replays what the half held two blocks ago, and nothing in the port detects it. (Derived from the DMA/PIO FIFO
// arithmetic, not measured on the board.)
//
// Next is RAM-resident (with i2sService, which its polling loop calls, and the block bookkeeping it inlines): the audio core's spin and
// its per-block work fetch nothing from flash, so the other core's use of the flash cache cannot slow it. The calls left in it into
// flash are the runtime's panics and, with the port not polled, runtime.Gosched.
//
//go:section .ramfuncs
//go:noinline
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
	b := st.take(done, &st.tx) // drops what a late core or a refused re-arm left in flight (i2s_book.go), and numbers the block
	rx = st.rx[b][:st.words]
	if p.cfg.RXFormat == I2SLeftJustified {
		I2SRealignLeftJustified(rx, &st.rxCarry)
	}
	st.health(b, rx)
	return rx, st.tx[b][:st.words]
}

// health samples the DMA at the moment a finished block is noticed: how far the other receive channel has already got
// (the lateness: it must stay well under a block, or a re-arm can come after the chain fired), the offset between the words
// the state machine has taken from the transmit FIFO and the words it has pushed into the receive FIFO (I2STXLead while the two stay in
// step: see i2sProgress.offset), and whether the received words look like whole 24-bit samples (the low byte must be zero). The offset is
// read as the DMA progress, the FIFO levels, and the progress again, retried (at most i2sSampleTries times) until no word moved between the
// reads; a sample that never settles is dropped, not counted. A few register reads and a loop, no allocation; Next calls it, so the audio core
// only.
func (st *i2sStateType) health(b uint32, rx []uint32) {
	e := i2sExtremes{volatile.LoadUint32(&st.lateMax), volatile.LoadUint32(&st.offMin), volatile.LoadUint32(&st.offMax)}
	var restart bool
	if st.windowSeen, restart = i2sNewWindow(volatile.LoadUint32(&st.windowReq), st.windowSeen); restart {
		e = i2sExtremesRestart()
	}
	o := 1 - b
	var s i2sProgress
	for try := 0; try < i2sSampleTries; try++ {
		s = i2sReadProgress(o, int32(st.words))
		if s.stable() {
			break
		}
	}
	e = e.late(uint32(s.pr0))
	if s.stable() {
		off := s.offset()
		e = e.offset(off)
		var counted bool
		if st.oddRun, counted = i2sSkewRun(st.oddRun, I2SSkewOdd(off)); counted {
			volatile.StoreUint32(&st.skewOdd, volatile.LoadUint32(&st.skewOdd)+1)
		}
	}
	volatile.StoreUint32(&st.lateMax, e.lateMax)
	volatile.StoreUint32(&st.offMin, e.offMin)
	volatile.StoreUint32(&st.offMax, e.offMax)
	var or uint32
	for _, w := range rx {
		or |= w
	}
	if or&0xFF != 0 {
		volatile.StoreUint32(&st.rxBad, volatile.LoadUint32(&st.rxBad)+1)
	}
}

// i2sReadProgress reads the progress of the DMA channels of half o (transmit, receive), the FIFO levels of the data state machine, and the
// progress again, for i2sProgress. words is the block length.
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

// I2SStats are the port's health figures. The counters only grow from Start: nothing resets them, so a reader that wants a rate keeps the last
// value and takes the difference (uint32 arithmetic, so a wrap is harmless). LateMax, OffMin and OffMax are window extremes instead: they cover
// the blocks since the last NewWindow (or Start), and the audio core restarts them when it sees that NewWindow was called.
type I2SStats struct {
	Blocks   uint32 // counter: receive blocks completed since Start
	Skips    uint32 // counter: blocks the audio core was too late for (it skipped them)
	LateMax  uint32 // window: the most words (of 2 x block frames) the next receive channel had moved when a finished block was noticed
	OffMin   int32  // window: words the state machine has taken from the transmit FIFO minus words it has pushed into the receive FIFO, smallest, sampled once per block (0x7FFFFFFF before the first sample of the window)
	OffMax   int32  // window: and largest: both are I2STXLead (a constant) while the two directions stay in step, whatever the FIFO levels (0x80000000 before the first sample)
	RXBad    uint32 // counter: blocks whose received words had a non-zero low byte
	Words    uint32 // the block length in words
	Seq      uint32 // the sequence number of the last block the audio core took (it counts every block since Start: a jump of more than one is a drop)
	Drops    uint32 // counter: block pairs dropped (late audio core), with their transmit twins cleared
	Resyncs  uint32 // counter: recovery events
	SkewOdd  uint32 // counter: runs of 3 blocks in a row sampled with an odd transmit/receive word skew (the channels swap or mix): a run counts once, one bad sample never; 0 on a healthy port
	BusyHits uint32 // counter: block re-arms refused because the DMA channel was still running (never rewritten mid-block); 0 on a healthy port
}

// Stats returns the cumulative counters and the current window's extremes. Any core; each field is a volatile load, so the set is not one
// instant (a block may complete between two of them).
func (p *RP2040I2S) Stats() I2SStats {
	st := &i2sState
	return I2SStats{
		Blocks: volatile.LoadUint32(&st.done), Skips: volatile.LoadUint32(&st.overruns), LateMax: volatile.LoadUint32(&st.lateMax),
		OffMin: int32(volatile.LoadUint32(&st.offMin)), OffMax: int32(volatile.LoadUint32(&st.offMax)), RXBad: volatile.LoadUint32(&st.rxBad), Words: st.words,
		Seq: volatile.LoadUint32(&st.seq), Drops: volatile.LoadUint32(&st.drops), Resyncs: volatile.LoadUint32(&st.resyncs),
		SkewOdd: volatile.LoadUint32(&st.skewOdd), BusyHits: volatile.LoadUint32(&st.busyHits),
	}
}

// NewWindow starts a new window for the extremes LateMax, OffMin and OffMax: it only increments a request counter, and the audio core, the
// only writer of the extremes, restarts them at its next block (so Stats called right after it still shows the old window for up to one block).
// One core calls it (the increment is not atomic), once per report; the counters are not touched.
func (p *RP2040I2S) NewWindow() {
	st := &i2sState
	volatile.StoreUint32(&st.windowReq, volatile.LoadUint32(&st.windowReq)+1)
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
// the raw status, and the bits are cleared here. In RAM: the audio core calls it from Next's polling loop.
//
//go:section .ramfuncs
//go:noinline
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
		if st.complete(i2sBusy(rx.al1Ctrl.Get()) || i2sBusy(tx.al1Ctrl.Get())) {
			rx.writeAddr.Set(uint32(uintptr(unsafe.Pointer(&st.rx[b][0]))))
			rx.transCount.Set(st.words)
			tx.readAddr.Set(uint32(uintptr(unsafe.Pointer(&st.tx[b][0]))))
			tx.transCount.Set(st.words)
		}
	}
}

// OpenRP2040I2S makes a port on pins, polled (Next is called from the audio core), configured with cfg and started. An error names the
// step that failed.
func OpenRP2040I2S(pins RP2040I2SPins, cfg I2SConfig) (*RP2040I2S, error) {
	p, err := NewRP2040I2S(pins)
	if err != nil {
		return nil, fmt.Errorf("port: %w", err)
	}
	if err = p.SetPolled(true); err != nil {
		return nil, fmt.Errorf("polled: %w", err)
	}
	if err = p.Configure(cfg); err != nil {
		return nil, fmt.Errorf("configure: %w", err)
	}
	if err = p.Start(); err != nil {
		return nil, fmt.Errorf("start: %w", err)
	}
	return p, nil
}
