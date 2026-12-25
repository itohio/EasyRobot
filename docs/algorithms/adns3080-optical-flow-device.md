---
type: algorithm
status: partial
tags: [easyrobot, devices, sensors, optical-flow, spi]
workstream: [W3, W4]
module: "[[sensors]]"
summary: "partial (discards all received bytes)"
source: [x/devices/adns3080/adns3080.go]
tests: []
test_result: none
complete: no
correct: no
evidence: "no test files; build/vet/linux-arm64 cross ok (2026-11-09); fake-SPI probe (Transfer always returns 0x17): Read8(ProductID)=0x00, Configure(true) → invalid response, ReadMotion → invalid state. Device discards every received byte."
---
# ADNS3080 optical-flow sensor device

**What it does (intended):** SPI device for the ADNS3080 mouse sensor: reset, product-ID check, config write, motion burst (motion, ΔX, ΔY, SQUAL, shutter) and 30×30 frame capture. No flow-to-velocity conversion (height/FOV scaling) is provided.

**Where:** `x/devices/adns3080/adns3080.go:12-52` registers; `:55-62` `MotionData`; `:77-83` `New(bus SPI, cs, reset Pin)`; `:87-122` `Configure(init)`; `:125-139` `Reset`; `:142-178` `ReadMotion`; `:182-243` `FrameCapture`; `:246-261` `Read8`; `:264-277` `Write8`.

**Inputs → outputs:** `devices.SPI` (mode/clock set by caller), CS and optional reset pins. `ReadMotion() (*MotionData, error)` raw counts (ΔX/ΔY int8, counts per frame at configured CPI); `FrameCapture([]byte ≥900) (int, error)` 6-bit pixels scaled ×4.

**Sequence vs datasheet** (Avago ADNS-3080 data sheet AV02-0366EN, 3 Dec 2009, https://s3.amazonaws.com/snapeda/datasheet/ADNS-3080_Avago.pdf, sha256 798e8b7f4aaa…a634166): the register map matches the table on p. 23 (and the per-register pages 24–38) for every constant, with `ShutterMaxBoundLower` now 0x1D (p. 36); product ID 0x17 matches (p. 24); write = addr|0x80 and read = addr with a 0 MSB (p. 16). Motion_Burst returns Motion, Delta_X, Delta_Y, SQUAL, Shutter_Upper, Shutter_Lower, Maximum_Pixel (p. 18, p. 38) and `ReadMotion` now reads those seven bytes in that order. The serial port gaps of p. 11 are now waited by the driver (named constants `TSRAD` 50 µs, `TSRADMotion` 75 µs, `TSWW`/`TSWR` 50 µs, `TSRW` 250 ns, `TBEXIT` 4 µs, through `Device.Delay`); the write address-to-data wait of 20 µs is not in the table and is kept. The frame capture sequence (write 0x83 to Frame_Capture, Pixel_Burst read, first pixel flagged by bit 6, MSB of every byte set, p. 20, p. 33) is implemented as such.

## Completeness review

- Complete: no — every read discards the byte returned by `Transfer`: `Read8` returns a zero `value` never assigned (:250-260), `ReadMotion` stores an unassigned `b` (:159-166), `FrameCapture` tests an unassigned `pix` (:212-217). Comments acknowledge it ("simplified version", :164-165).
- Tested: no test files. Fake-SPI probe (2026-11-09): with a bus that always returns 0x17, `Read8(ProductID)` = 0x00, `Configure(true)` → `ErrInvalidResponse`, `ReadMotion` → `ErrInvalidState`. By reading, `FrameCapture` would always time out after 100 transfers (:224-228).
- Correct: no — the device cannot return sensor data on any bus.

**Defects**
- Received SPI bytes discarded in `Read8`, `ReadMotion`, `FrameCapture` (adns3080.go:252-260, 160-166, 213-217) → `Configure(true)` always fails, device unusable.
- ~~Shutter byte order swapped and Max_Pixel missing in motion burst~~ — fixed per data sheet p. 18 (ER-ADNS-REG-1).
- ~~Read delay 20 µs < tSRAD 50 µs; no 75 µs delay after motion-burst command~~ — fixed per data sheet p. 11 (ER-ADNS-TIMING-1). Open: the RESET pin looks inverted (below).
- ~~`ShutterMaxBoundLower` duplicated 0x1E~~ — it is 0x1D (data sheet p. 23, p. 36); fixed (ER-ADNS-REG-1).
- `ReadMotion` allocates a 6-byte buffer and `*MotionData` per call (:148, :177).
- `Configure` writes config twice (`Reset` :134 and :116) with magic 0x19 undocumented.

- RESET polarity: the data sheet's RESET is active high (serial port unusable while RESET is high, p. 15; "raised and lowered to reset", p. 22), but `Configure` drives the pin High and `Reset` pulses Low then ends High — [INFERENCE: whether the board inverts the pin is not known]. Not changed.

## TODOs

- [ ] Use the byte returned by `Transfer` (or `Tx`) in `Read8`, `ReadMotion`, `FrameCapture` — x/devices/adns3080/adns3080.go:252 #p1 #backlog
- [x] Fix inter-byte delays per datasheet (tSRAD, tSRAD-MOT, tSWW, tSWR, tSRW, tBEXIT; ER-ADNS-TIMING-1) — x/devices/adns3080/adns3080.go #p1
- [x] Correct duplicated `ShutterMaxBoundUpper` address (it was `ShutterMaxBoundLower`, now 0x1D) — x/devices/adns3080/adns3080.go #p2
- [ ] Fake-SPI unit tests (product-ID check, burst decode, frame-capture sync bit) — x/devices/adns3080/adns3080.go:142 #p2
- [ ] Add flow → velocity helper (counts, CPI, height, FOV) for odometry use — x/devices/adns3080/adns3080.go:55 #p3
- [ ] Zero-alloc `ReadMotionInto(*MotionData)` — x/devices/adns3080/adns3080.go:148 #p3

## Links

- Module: [[sensors]] · Interfaces: [[device-io]] · Possible consumers: [[filters]] (odometry fusion), [[motion-and-gait]]
