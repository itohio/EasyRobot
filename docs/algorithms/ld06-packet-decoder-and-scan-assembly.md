---
type: algorithm
status: partial
tags: [easyrobot, devices, lidar, protocol]
workstream: W8
module: "[[lidar]]"
summary: "Decodes the manual's packets (VerLen, deg/s, unsigned angles, CRC-valid, span <= 60 deg) and emits a scan per rotation; scan boundary and double-buffering open"
source: [x/devices/lidar/ld06/device.go, x/devices/lidar/ld06/decoder.go, x/devices/lidar/ld06/DESIGN.md]
tests: [x/devices/lidar/ld06/decoder_test.go, x/devices/lidar/ld06/spec_test.go]
test_result: pass
complete: no
correct: yes
evidence: "go test -count=1 ./x/devices/lidar/ld06 → ok on arm64 and amd64; spec_test.go decodes the LD06 Development manual v1.0 section 3.3 example packet (CRC 0x50) and checks distances and angles by the manual's interpolation (ER-READ-CODE-61, 61B)"
---
# LD06 packet decoder and scan assembly

**What it does:** Streams bytes from a `devices.Serial`, finds LDROBOT LD06 measurement packets (header `0x54`), checks CRC-8, linearly interpolates an angle for each point between the packet's start and end angle, accumulates points into a preallocated 2×N matrix (row 0 distance mm, row 1 angle deg) and emits a scan via `OnRead` callback when the angle wraps.

**Where:** `x/devices/lidar/ld06/device.go` (`readLoop`, `consumeOnePacket`, `emitScan`, `normalizeAngle`); CRC table, `crc8` and the test helper `BuildMeasurementPacket` in `decoder.go`. Implements `lidar.Device`. Consumer: `drivers/lidar` (`device_factory.go`, `main.go`, `main_ld06.go`).

**Inputs → outputs:** `New(ctx, ser devices.Serial, motor devices.PWM|nil, targetPoints, maxPoints int)`; byte stream at 230400 baud (set by the caller) → `OnRead(func(matTypes.Matrix))` with a 2×count view, `Read(dst 2×K) int` copy of the last scan.

## The rules the decoder applies

Source: LD06 Development manual v1.0 (LDROBOT), section 3. Packet, 47 bytes for the 12 points the sensor sends:

`0x54 | VerLen | speed u16 | start u16 | n×(distance u16 mm, confidence u8) | end u16 | timestamp u16 | CRC8`

- **Header** `0x54`; anything else is skipped byte by byte until one.
- **VerLen** (byte 1): the first three bits are reserved, the low five bits are the number of points `n` (the sensor sends `0x2C`: 12). `n = 0` is skipped. The packet is `6 + 3n + 5` bytes; the decoder waits until that many are buffered.
- **CRC-8**: polynomial 0x4D, initial 0, table lookup, over every byte before the CRC. A wrong CRC skips one byte and resynchronises.
- **Angles** are unsigned 0.01° counts (`0..35999`). A start or end angle of 360° or more (a count of 36000 or more) refuses the packet.
- **Span**: `end − start`, plus 360° if negative (the packet crosses 0°). A span over **60°** refuses the packet. The manual gives no limit; 60° is a bound on what the hardware can produce (12 points are 8.8° at 10 turns a second and the manual's own example is 10.43°), not a check of the speed field. The speed field (degrees per second) is not used.
- A refused packet changes no state; the decoder skips one byte.
- **Point angles**: `angle(i) = start + span/(n−1)·i`, taken modulo 360; the last point uses the end angle exactly.
- **Rotation**: complete when a packet's end angle is more than 180° below the previous packet's end angle (the wrap past 360°; the per-packet step is under 15° up to 12 turns a second). The scan is emitted with the wrapping packet's points included, then the buffer restarts. Overflow of `maxPoints` drops the rotation.

## Completeness review

- Complete: **no.** Confidence is discarded, timestamp and speed are not exposed, no out-of-range filtering (distance 0 / low confidence), no per-point timestamps for motion de-skew.
- Tested: `spec_test.go` (manual example decodes to the manual's distances and angles, VerLen mask, unsigned angles, across-zero interpolation, span and angle-range limits, bad CRC, a full rotation emitted at 5 to 12 Hz); `decoder_test.go` (CRC; one full rotation streamed through the read loop: 38 packets, 456 points with their distances and angles). Pass on arm64 and amd64.
- Correct: **yes** against the manual for what it covers. No capture from a real sensor is in the repo.
- Open (read, not fixed):
  - The packet whose end angle wraps is added to the scan being finished, so a scan holds up to `n−1` points of the next rotation; the manual does not say where a scan ends.
  - The scan buffer is not double-buffered: the reader goroutine writes `mat2xN` without the mutex while `Read` and the callback view still reference it, so a slow `OnRead` consumer can see a torn scan [INFERENCE: not run with `-race`].
  - `View()` allocates a new outer slice every scan and every `Read` (`x/math/mat/mat.go`), contrary to the "zero-alloc" comment in `emitScan`.
  - `readLoop` busy-loops when `Read` returns `0, nil` (no sleep).
  - Overflow silently drops the rotation.

## TODOs

- [ ] Split the wrapping packet between the finished scan and the next one — x/devices/lidar/ld06/device.go #p2
- [ ] Add a golden test from a real LD06 capture (record with `cmd/monitor -capture`) — no capture in repo #p2
- [ ] Double-buffer the scan (swap on emit) and guard writes; run tests with `-race` — x/devices/lidar/ld06/device.go #p2
- [ ] Expose confidence (3rd row or separate slice) and per-scan timestamp/speed — x/devices/lidar/ld06/device.go #p2
- [ ] Sleep/yield on zero-byte reads — x/devices/lidar/ld06/device.go #p3

## Links

- Module: [[lidar]] · Workstream: [[W8-lidar]] · Motor loop: [[lidar-motor-point-count-pid]] · Sibling decoder: [[xwpftb-frame-decoder-and-scan-assembly]]
