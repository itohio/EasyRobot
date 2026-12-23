package gdma

import (
	"errors"
	"reflect"
	"testing"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices"
)

// bench is a channel's register block and the controller on a host, every register named and logging its writes into log.
type bench struct {
	blk            rxBlock
	clk, rst, misc reg32
	ctl            controller
	log            []Write
}

func newBench() *bench {
	b := &bench{}
	for name, r := range map[string]*reg32{
		"conf0": &b.blk.conf0, "conf1": &b.blk.conf1, "intRaw": &b.blk.intRaw, "intEna": &b.blk.intEna, "intClr": &b.blk.intClr,
		"link": &b.blk.link, "sucEOFDesc": &b.blk.sucEOFDesc, "periSel": &b.blk.periSel,
		"clkEn1": &b.clk, "rstEn1": &b.rst, "misc": &b.misc,
	} {
		r.name, r.log = name, &b.log
	}
	b.ctl = controller{&b.clk, &b.rst, &b.misc}
	return b
}

func (b *bench) rx() RX { return newRX(&b.blk, &b.ctl) }

// order returns the registers written, in order, ignoring those named in skip.
func (b *bench) order(skip ...string) []string {
	var out []string
	for _, w := range b.log {
		keep := true
		for _, s := range skip {
			if w.Reg == s {
				keep = false
			}
		}
		if keep {
			out = append(out, w.Reg+" "+w.Op)
		}
	}
	return out
}

// Attach turns the controller on and selects the peripheral; the reset is released and never asserted: it would stop a channel another driver is
// running (TinyGo's I2S on channel 0).
func TestAttachReleasesTheResetAndNeverAssertsIt(t *testing.T) {
	b := newBench()
	b.rst.v = dmaRst // held in reset when we arrive
	b.blk.periSel.v = 7
	b.rx().Attach(PeriphLCDCAM)
	if b.rst.v&dmaRst != 0 {
		t.Error("the DMA reset is still asserted after Attach")
	}
	for _, w := range b.log {
		if w.Reg == "rstEn1" && (w.Op == "setbits" || (w.Op == "set" && w.Val&dmaRst != 0)) {
			t.Fatalf("Attach asserted the DMA reset: %+v", w)
		}
	}
	if b.clk.v&dmaClkEn == 0 || b.misc.v&miscClkEn == 0 {
		t.Errorf("clock gate %#x, misc %#x: want the controller's clock on", b.clk.v, b.misc.v)
	}
	if b.blk.periSel.v != uint32(PeriphLCDCAM) {
		t.Errorf("PERI_SEL %d, want %d", b.blk.periSel.v, PeriphLCDCAM)
	}
	if b.blk.intEna.v != 0 {
		t.Errorf("IN_INT_ENA %#x, want 0: nothing is wired to an interrupt", b.blk.intEna.v)
	}
	if b.blk.conf1.v&inCheckOwner != 0 {
		t.Error("the descriptor owner check is still on")
	}
	if b.blk.conf0.v&bursts != bursts {
		t.Errorf("IN_CONF0 %#x, want the bursts on", b.blk.conf0.v)
	}
}

// The channel is reset before it is configured, and PERI_SEL is the last thing set.
func TestAttachOrder(t *testing.T) {
	b := newBench()
	b.blk.conf1.v = inCheckOwner
	b.rx().Attach(PeriphLCDCAM)
	got := b.order("clkEn1", "rstEn1", "misc")
	want := []string{"intClr set", "intEna set", "conf0 set", "conf0 setbits", "conf0 clearbits", "conf0 setbits", "conf1 clearbits", "periSel set"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("channel writes:\n got %v\nwant %v", got, want)
	}
}

func chain(t *testing.T, n int) ([]Desc, []byte) {
	t.Helper()
	d := make([]Desc, 4)
	buf := make([]byte, n)
	if _, err := BuildChain(d, buf, n, 4032); err != nil {
		t.Fatal(err)
	}
	return d, buf
}

// Start resets the channel, sets the bursts, clears the status, and only then points the link at the chain and starts it: a START with a stale
// link or stale status would run the previous frame's descriptors.
func TestStartOrderAndLink(t *testing.T) {
	b := newBench()
	d, _ := chain(t, 8000)
	if err := b.rx().Start(d, MemInternal); err != nil {
		t.Fatal(err)
	}
	got := b.order()
	want := []string{"conf0 setbits", "conf0 clearbits", "conf0 setbits", "intClr set", "link set"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("writes:\n got %v\nwant %v", got, want)
	}
	if b.blk.link.v != addr(unsafe.Pointer(&d[0]))&linkAddrMask|linkStart {
		t.Errorf("IN_LINK %#x, want the first descriptor's address and START", b.blk.link.v)
	}
	if b.blk.intClr.v != intAll {
		t.Errorf("IN_INT_CLR %#x, want all bits", b.blk.intClr.v)
	}
	if b.blk.conf0.v&bursts != bursts {
		t.Errorf("IN_CONF0 %#x: internal memory wants the bursts on", b.blk.conf0.v)
	}
}

// PSRAM behind the cache: no descriptor or data bursts and external block size 16 B (0).
func TestStartExternalMemoryTurnsBurstsOff(t *testing.T) {
	b := newBench()
	b.blk.conf0.v = bursts
	b.blk.conf1.v = inExtMemBkSize | inCheckOwner
	d, _ := chain(t, 8000)
	if err := b.rx().Start(d, MemExternal); err != nil {
		t.Fatal(err)
	}
	if b.blk.conf0.v&bursts != 0 {
		t.Errorf("IN_CONF0 %#x: external memory wants the bursts off", b.blk.conf0.v)
	}
	if b.blk.conf1.v&inExtMemBkSize != 0 {
		t.Errorf("IN_CONF1 %#x: want the external block size 0 (16 B)", b.blk.conf1.v)
	}
	if b.blk.conf1.v&inCheckOwner == 0 {
		t.Error("Start changed the owner check bit")
	}
	// and back: the next frame in internal memory has them on again
	if err := b.rx().Start(d, MemInternal); err != nil || b.blk.conf0.v&bursts != bursts {
		t.Errorf("after an internal Start: %v, IN_CONF0 %#x, want the bursts on", err, b.blk.conf0.v)
	}
}

func TestStartRefusesAnEmptyChain(t *testing.T) {
	b := newBench()
	if err := b.rx().Start(nil, MemInternal); !errors.Is(err, devices.ErrInvalidValue) {
		t.Fatalf("Start(nil): %v, want ErrInvalidValue", err)
	}
	if len(b.log) != 0 {
		t.Errorf("Start(nil) wrote %v", b.log)
	}
}

func TestStatusAndEOFDescReadTheChannel(t *testing.T) {
	b := newBench()
	b.blk.intRaw.v = 1<<1 | 1<<6
	b.blk.sucEOFDesc.v = 0x3FC90018
	r := b.rx()
	if s := r.Status(); !s.EOF() || !s.FIFOFault() {
		t.Errorf("Status %#x", uint32(s))
	}
	if got := r.EOFDesc(); got != 0x3FC90018 {
		t.Errorf("EOFDesc %#x", got)
	}
	if len(b.log) != 0 {
		t.Errorf("reading wrote %v", b.log)
	}
}

func TestStopStopsTheLinkAndTouchesNothingElse(t *testing.T) {
	b := newBench()
	b.rx().Stop()
	if got := b.order(); !reflect.DeepEqual(got, []string{"link setbits"}) || b.blk.link.v != linkStop {
		t.Fatalf("writes %v, IN_LINK %#x, want one write of STOP", got, b.blk.link.v)
	}
}

// Detach leaves the channel as a free one: link stopped, no peripheral selected. "None" is the register's reset value 0x3F, not 0: the value 0
// selects SPI2 (ESP-IDF components/soc/esp32s3/register/soc/gdma_reg.h, GDMA_IN_PERI_SEL_CH0 reset value 6'h3f, "0: SPI2. 1: SPI3. 2: UHCI0.
// 3: I2S0. 4: I2S1. 5: LCD_CAM"; components/hal/include/hal/gdma_channel.h SOC_GDMA_TRIG_PERIPH_SPI2 (0)).
func TestDetachDeselectsThePeripheral(t *testing.T) {
	b := newBench()
	b.blk.periSel.v = uint32(PeriphLCDCAM)
	b.rx().Detach()
	if b.blk.periSel.v != 0x3F {
		t.Errorf("PERI_SEL %#x after Detach, want 0x3F (the reset value: 0 would select SPI2)", b.blk.periSel.v)
	}
	if b.blk.link.v&linkStop == 0 {
		t.Errorf("IN_LINK %#x after Detach, want STOP", b.blk.link.v)
	}
	if got := b.order(); !reflect.DeepEqual(got, []string{"link setbits", "periSel set"}) {
		t.Errorf("writes %v, want the link stopped before PERI_SEL is cleared", got)
	}
}
