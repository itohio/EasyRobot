// The pin set-up, mode-register, cache-phase and cache-maintenance sequences follow components/esp_psram/system_layer/esp_psram_impl_octal.c and the cache patches under components/esp_rom/patches of ESP-IDF v5.3.1 (https://github.com/espressif/esp-idf; upstream header: SPDX-FileCopyrightText 2019-2024 Espressif Systems (Shanghai) CO LTD, SPDX-License-Identifier Apache-2.0), whose licence is:
//
// Copyright 2019-2024 Espressif Systems (Shanghai) CO LTD
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// The full text is in LICENSES/Apache-2.0.txt at the repository root.
//
// Changes: the sequences are rewritten in Go on TinyGo's device registers (EasyRobot, 2026).

//go:build esp32s3

package psram

import (
	"device/esp"
	"runtime/interrupt"
	"runtime/volatile"
	"unsafe"
)

// ROM functions (ESP32-S3 ROM). A body-less function with //export is an
// external symbol in TinyGo; rom_esp32s3.go defines each one at its ROM
// address.

//export esp_rom_opiflash_exec_cmd
func romOpiExecCmd(spi int32, mode int32, cmd uint32, cmdBits int32, addr uint32, addrBits int32, dummyBits int32,
	mosi *byte, mosiBits int32, miso *byte, misoBits int32, csMask uint32, isWriteErase bool)

//export esp_rom_opiflash_pin_config
func romOpiflashPinConfig()

//export esp_rom_spi_set_dtr_swap_mode
func romSetDTRSwap(spi int32, wrSwap, rdSwap bool)

//export rom_Cache_Suspend_DCache
func romSuspendDCache() uint32

//export Cache_Resume_DCache
func romResumeDCache(autoload uint32)

//export Cache_Invalidate_Addr
func romInvalidate(addr, size uint32) int32

//export rom_Cache_WriteBack_Addr
func romWriteBack(addr, size uint32) int32

//export Cache_Suspend_DCache_Autoload
func romSuspendDCacheAutoload() uint32

//export Cache_Resume_DCache_Autoload
func romResumeDCacheAutoload(autoload uint32)

// ESP-IDF does not call rom_Cache_Suspend_DCache and rom_Cache_WriteBack_Addr
// directly but through patches (components/esp_rom/patches, linked as
// libesp_rom.a esp_rom_cache.c.obj). Their behaviour, read from the
// disassembly of that object in the local Arduino-ESP32 SDK (ESP-IDF
// v4.4.7), is reproduced by suspendDCache and writeBack.

// suspendDCache is ESP-IDF's Cache_Suspend_DCache: the ROM call, then wait
// until EXTMEM CACHE_STATE.DCACHE_STATE reads 1 (idle). Returns the autoload
// state for Cache_Resume_DCache.
func suspendDCache() uint32 {
	autoload := romSuspendDCache()
	for esp.EXTMEM.GetCACHE_STATE_DCACHE_STATE() != 1 {
	}
	return autoload
}

// writeBack is ESP-IDF's Cache_WriteBack_Addr for a cache-line aligned range
// (the only kind this package passes; checked() enforces it): D-cache
// autoload suspended around the ROM writeback. The patch's unaligned head
// and tail lines (written back with a cache freeze) never occur here.
func writeBack(addr, size uint32) int32 {
	autoload := romSuspendDCacheAutoload()
	r := romWriteBack(addr, size)
	romResumeDCacheAutoload(autoload)
	return r
}

// romModeOPIDTR is ESP_ROM_SPIFLASH_OPI_DTR_MODE in the ROM's
// esp_rom_spiflash_read_mode_t (QIO=0 … OPI_STR=6, OPI_DTR=7; ESP32-S3
// rom/spi_flash.h). A wrong value makes the vendor-id check fail (ErrNotFound).
const romModeOPIDTR = 7

const (
	// The mode registers' addresses in the PSRAM's register space, and how wide a read of them is. MR0 and MR1 are one 16-bit read, as are MR2 and
	// MR3; MR4 and MR8 are 8-bit (APMemory APS6408L, UniIC mode-register map).
	mrAddr01, mrAddr23, mrAddr4, mrAddr8 = 0x0, 0x2, 0x4, 0x8
	regBits8, regBits16                  = 8, 16
	// mr1Mask keeps MR1, the high byte of the MR0/MR1 word, when MR0 is rewritten.
	mr1Mask = 0xFF00
	// regWriteBits is the width of a mode-register write: always the 16-bit word.
	regWriteBits = regBits16

	// IO MUX pad register fields, as TinyGo's SVD has them (device/esp esp32s3.go, IO_MUX GPIOn_FUN_DRV mask 0xc00 and GPIOn_MCU_SEL mask 0x7000):
	// FUN_DRV, the pad's drive strength, bits 11:10 (3 is the strongest), and MCU_SEL, the pad's function, bits 14:12 (0 is the one wanted on CS1).
	ioMuxDriveMask  = 3 << 10
	ioMuxDrive3     = 3 << 10
	ioMuxFunSelMask = 7 << 12
	sramAce0ECC     = 1 << 8 // SYSCON SRAM_ACE0_ATTR bit 8: the driver clears it (ECC off)

	csMaskCS1 = 1 << 1 // BIT(1): chip-select 1
	spi1      = 1
	clkDiv    = 2 // MSPI core 80 MHz / 2 = 40 MHz PSRAM clock (no tuning needed)
)

// octal is the chip's PSRAM controller: it implements hardware. The two word
// buffers are the ROM's mode-register mailboxes (the ROM writes whole words);
// they are fields, so a Device's scratch lives with the Device.
type octal struct {
	rx, tx [4]uint32
}

// New returns the PSRAM Device of this chip. It touches nothing: Init does.
func New() *Device { return newDevice(new(octal)) }

func (o *octal) regRead(addr uint32, bits int32) uint16 {
	o.rx[0] = 0
	romOpiExecCmd(spi1, romModeOPIDTR, cmdRegRead, cmdBits, addr, addrBits, rdDummyBits,
		nil, 0, (*byte)(unsafe.Pointer(&o.rx[0])), bits, csMaskCS1, false)
	return uint16(o.rx[0])
}

func (o *octal) regWrite(addr uint32, v uint16) {
	o.tx[0] = uint32(v)
	romOpiExecCmd(spi1, romModeOPIDTR, cmdRegWrite, cmdBits, addr, addrBits, 0,
		(*byte)(unsafe.Pointer(&o.tx[0])), regWriteBits, nil, 0, csMaskCS1, false)
}

func reg32(addr uintptr) *volatile.Register32 { return (*volatile.Register32)(unsafe.Pointer(addr)) }

// bringUp brings up the octal PSRAM and maps it (Device.Init). It runs once,
// early, with interrupts off; it must not be called while anything uses the
// D-cache for PSRAM. Returns the mode registers read back and the mapped
// region.
func (o *octal) bringUp() (ModeRegs, Region, error) {
	// Interrupts stay off for all of Init and are restored on each return
	// (no defer: it would add setjmp landing pads, some inside the D-cache
	// suspended window, where a panic message could not be read from DROM).
	state := interrupt.Disable()

	// 1. Pins (ESP-IDF esp_mspi_pin_init + s_init_psram_pins). The ROM routes
	// the octal pads (SPIIO4–7, DQS on GPIO33–37); without it SPI1 talks to
	// the PSRAM on 4 of its 8 data lines (first board run: every mode register
	// read 0x40E8). Then drive 3 on the MSPI clock pads (SPI0 DATE: pad drive
	// control on, flash and PSRAM clock drive 3) and on the data pads; CS1 =
	// GPIO26 IO MUX function 0 (SPICS1), drive 3.
	romOpiflashPinConfig()
	esp.SPI0.DATE.SetBits(esp.SPI0_DATE_SPI_SPICLK_PAD_DRV_CTL_EN | esp.SPI0_DATE_SPI_SMEM_SPICLK_FUN_DRV_Msk | esp.SPI0_DATE_SPI_FMEM_SPICLK_FUN_DRV_Msk)
	for _, p := range mspiDataPins {
		reg32(ioMuxAddr(p)).SetBits(ioMuxDrive3)
	}
	mux := reg32(ioMuxAddr(cs1GPIO))
	mux.Set(mux.Get()&^(ioMuxFunSelMask|ioMuxDriveMask) | ioMuxDrive3) // function 0, drive 3

	// 2. CS timing (SPI0 registers, shared with SPI1).
	esp.SPI0.SetSPI_SMEM_AC_SPI_SMEM_CS_HOLD(1)
	esp.SPI0.SetSPI_SMEM_AC_SPI_SMEM_CS_SETUP(1)
	esp.SPI0.SetSPI_SMEM_AC_SPI_SMEM_CS_HOLD_TIME(3)
	esp.SPI0.SetSPI_SMEM_AC_SPI_SMEM_CS_SETUP_TIME(3)
	esp.SPI0.SetSPI_SMEM_AC_SPI_SMEM_CS_HOLD_DELAY(2)

	// 3. ECC off (SYSCON SRAM_ACE0_ATTR bit 8).
	esp.APB_CTRL.SRAM_ACE0_ATTR.ClearBits(sramAce0ECC)

	// 4. 40 MHz for the register phase on SPI1 and for cache access on SPI0.
	spi1Clock := esp.SPI1.CLOCK.Get()
	esp.SPI1.CLOCK.Set(sclk(clkDiv))
	esp.SPI0.SRAM_CLK.Set(sclk(clkDiv))

	// 5. SPI1 variable dummy, no DTR data swap.
	esp.SPI1.SetDDR_SPI_FMEM_VAR_DUMMY(1)
	romSetDTRSwap(spi1, false, false)

	// 6. Mode registers: MR0 = fixed latency, read latency 2, drive 0.
	mr01 := o.regRead(mrAddr01, regBits16)
	o.regWrite(mrAddr01, mr01&mr1Mask|uint16(mr0Value(uint8(mr01))))
	mr01 = o.regRead(mrAddr01, regBits16)
	mr23 := o.regRead(mrAddr23, regBits16)
	mr4 := o.regRead(mrAddr4, regBits8)
	mr8 := o.regRead(mrAddr8, regBits8)
	regs := ModeRegs{MR0: uint8(mr01), MR1: uint8(mr01 >> 8), MR2: uint8(mr23), MR3: uint8(mr23 >> 8),
		MR4: uint8(mr4), MR8: uint8(mr8)}
	esp.SPI1.CLOCK.Set(spi1Clock)
	if !knownVendor(regs.VendorID()) {
		interrupt.Restore(state)
		return regs, Region{}, ErrNotFound
	}
	size := regs.Size()
	m, ok := layout(size)
	if !ok {
		interrupt.Restore(state)
		return regs, Region{}, ErrUnsupported
	}

	// 7. SPI0 cache-access phases for octal DTR PSRAM. The D-cache is
	// suspended while they change; no rodata may be read in this window.
	autoload := suspendDCache()
	s := esp.SPI0
	s.SetCACHE_SCTRL_CACHE_SRAM_USR_WCMD(1)
	s.SetSRAM_DWR_CMD_CACHE_SRAM_USR_WR_CMD_BITLEN(cmdBits - 1)
	s.SetSRAM_DWR_CMD_CACHE_SRAM_USR_WR_CMD_VALUE(cmdSyncWrite)
	s.SetCACHE_SCTRL_CACHE_SRAM_USR_RCMD(1)
	s.SetSRAM_DRD_CMD_CACHE_SRAM_USR_RD_CMD_BITLEN(cmdBits - 1)
	s.SetSRAM_DRD_CMD_CACHE_SRAM_USR_RD_CMD_VALUE(cmdSyncRead)
	s.SetCACHE_SCTRL_SRAM_ADDR_BITLEN(addrBits - 1)
	s.SetCACHE_SCTRL_CACHE_USR_SCMD_4BYTE(1)
	s.SetCACHE_SCTRL_USR_RD_SRAM_DUMMY(1)
	s.SetCACHE_SCTRL_USR_WR_SRAM_DUMMY(1)
	s.SetCACHE_SCTRL_SRAM_RDUMMY_CYCLELEN(rdDummyBits - 1)
	s.SetSPI_SMEM_DDR_SPI_SMEM_VAR_DUMMY(1)
	s.SetCACHE_SCTRL_SRAM_WDUMMY_CYCLELEN(wrDummyBits - 1)
	s.SetSPI_SMEM_DDR_WDAT_SWP(0)
	s.SetSPI_SMEM_DDR_RDAT_SWP(0)
	s.SetSPI_SMEM_DDR_EN(1)
	s.SetSRAM_CMD_SDUMMY_OUT(1)
	s.SetSRAM_CMD_SCMD_OCT(1)
	s.SetSRAM_CMD_SADDR_OCT(1)
	s.SetSRAM_CMD_SDOUT_OCT(1)
	s.SetSRAM_CMD_SDIN_OCT(1)
	s.SetCACHE_SCTRL_SRAM_OCT(1)

	// 8. MMU: physical pages 0..n-1 in the top entries (served at m.vaddr).
	for i := range m.entries {
		reg32(mmuAddr(m.firstEntry + i)).Set(mmuValue(i))
	}
	romResumeDCache(autoload)
	romInvalidate(uint32(m.vaddr), uint32(m.entries)*PageSize)

	r := Region{base: unsafe.Pointer(m.vaddr), size: size} // fixed bus address, outside the Go heap
	interrupt.Restore(state)
	return regs, r, nil
}

// The cache operations act on len(b) rounded up to whole cache lines
// (Region.syncRange, checked by the Device), in windows of at most syncChunk bytes with interrupts
// masked: the ROM sync uses one shared EXTMEM register set, so an interrupt
// handler doing a cache operation in between would retarget it (ESP-IDF's
// esp_cache_msync is a critical section too); the windows bound how long
// interrupts wait (P2: up to 843 µs for a fully dirty D-cache in one call).

func writeBackChunk(p, n uint32) {
	state := interrupt.Disable()
	writeBack(p, n)
	interrupt.Restore(state)
}

func invalidateChunk(p, n uint32) {
	state := interrupt.Disable()
	romInvalidate(p, n)
	interrupt.Restore(state)
}

func writeBackInvalidateChunk(p, n uint32) {
	state := interrupt.Disable()
	writeBack(p, n)
	romInvalidate(p, n)
	interrupt.Restore(state)
}

// maintain runs one cache operation over [p, p+n), which the Device has
// already checked against its region and rounded to whole cache lines.
func (*octal) maintain(op syncOp, p, n uint32) {
	switch op {
	case opWriteback:
		eachChunk(p, n, writeBackChunk)
	case opInvalidate:
		eachChunk(p, n, invalidateChunk)
	case opWritebackInvalidate:
		eachChunk(p, n, writeBackInvalidateChunk)
	}
}
