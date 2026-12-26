---
type: algorithm
status: partial
tags: [easyrobot, dsp, coding, error-detection]
workstream: W7
module: "[[line-coding-and-fec]]"
summary: "appends a CRC (little-endian) to the whole message at EOF; the decoder recomputes and compares…"
source: [x/math/dsp/coding/crc/crc_encoder.go, x/math/dsp/coding/crc/crc_decoder.go]
tests: [x/math/dsp/coding/crc/crc_test.go, x/math/dsp/coding/crc/crc_roundtrip_test.go, x/math/dsp/coding/crc/crc_lossy_test.go]
test_result: fail
complete: no
correct: yes (the presets match the RevEng catalogue; framing still missing)
evidence: "go test -count=1 ./x/math/dsp/coding/crc → FAIL, 16 PASS / 5 FAIL top-level (2026-11-09); probe: check values for \"123456789\" match no catalog CRC; CRC-8 misses 23.6 % of 2-bit errors"
---
# CRC frame check (CRC-8 / CRC-16 / CRC-32)

**What it does:** appends a CRC (little-endian) to the whole message at EOF; the decoder recomputes and compares, returning 0 on mismatch. Detection only.

**Where:** constants in `crc/crc_encoder.go` (normal-form polynomials); the table, `update` and `finish` live once in `crc/algorithm.go` and are shared by `Encoder` and `Decoder` (MSB-first for refin = refout = false, LSB-first with the polynomial and the initial register reversed for true); `Encoder.Process` appends the CRC once; `Decoder.Process` holds back the last `width/8` bytes, writes data as it goes and validates at EOF.

**Inputs → outputs:** `chain.Processor[byte,byte]`; message → message‖CRC (1/2/4 bytes LE). `NewEncoder()` = CRC-32; `NewEncoderCRC8/16/32` = CRC-8/SMBUS (check 0xF4), CRC-16/IBM-3740 (CCITT-FALSE, 0x29B1), CRC-32/ISO-HDLC (0xCBF43926) for "123456789"; `NewEncoderWith(poly, init, xorOut, width ∈ {8,16,32})` is the catalogue's refin = refout = false and `NewEncoderReflectedWith` is true, both with the polynomial in normal form (the x^width term left out, e.g. 0x1021, 0x04C11DB7); the decoders have the same constructors.

## Completeness review

- Complete: no — no `refin/refout` parameters, no frame boundaries other than EOF (a continuous stream never gets a CRC), corrupted data is already written to `dst` before the decoder reports failure (`crc_decoder.go:215`, return 0 at :239-257), empty input: encoder reports `crcBytes` written but writes nothing (`crc_encoder.go:212-224`).
- Tested: 21 top-level tests, 5 fail. **All 5 failures are stale tests, not implementation faults:** `TestCRCEncoder_NewEncoderCRC8/16`, `TestCRCDecoder_NewCRCDecoder` call `NewEncoder()`/`NewDecoder()` (now CRC-32) and expect width 8/16 (`crc_test.go:11-21,94-105`); `TestCRCEncoder_Process_SizeCalculation`, `TestCRCDecoder_Process_SizeCalculation` expect CRC-8 sizes from the CRC-32 default (`crc_test.go:71-91,127-147`). Passing roundtrip tests check data preservation. `TestCRC_LossyRoundtrip_InvalidCRC_DataCorrupted` accepts an undetected error and logs "placeholder implementation" (`crc_lossy_test.go:64-70`) — it hides the defect below.
- Correct: **yes, since ER-READ-CODE-30.** The presets were wrong before (the table was built for LSB-first bits from MSB-first polynomials: "123456789" gave CRC-8 0x02, CRC-16 0x1DBA, CRC-32 0xFC4F2BE9, and CRC-8 was a 3-bit check). They now give the RevEng catalogue values (Revision 1.21, https://reveng.sourceforge.io/crc-catalogue/all.htm) and the tests check them, plus CRC-8/MAXIM-DOW, CRC-16/XMODEM, KERMIT, MODBUS, TMS37157 and CRC-32/BZIP2, ISCSI through the custom constructors, and random inputs of 1 to 1000 bytes against a bit-by-bit reference.
- Still open: no frame delimiting (CRC at EOF only), and the decoder writes data before it has validated the CRC.

## TODOs

- [x] Catalogue-conformant presets and check-value tests — crc/algorithm.go, crc/catalogue_test.go (ER-READ-CODE-30)
- [ ] Fix stale tests to call `NewEncoderCRC8/16` and expect matching sizes; remove "placeholder" acceptance in lossy test — crc/crc_test.go:11-21,71-91,93-105,127-147; crc_lossy_test.go:64-70 #p2
- [ ] Do not emit data before CRC validation (or provide a frame-level API returning `([]byte, ok)`) — crc/crc_decoder.go:205-262 #p2
- [ ] Add frame delimiting (length or delimiter) so CRC works on continuous streams — crc/crc_encoder.go:156-224 #p2
- [x] Deduplicate table code between encoder and decoder — crc/algorithm.go (ER-READ-CODE-30)

## Links

- Module: [[line-coding-and-fec]]
- Workstream: [[W7-filters-codecs-voice]]
