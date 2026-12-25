---
type: algorithm
status: implemented
tags: [easyrobot, dsp, coding, fec]
workstream: W7
module: "[[line-coding-and-fec]]"
source: [x/math/dsp/coding/rs/rs_library.go, x/math/dsp/coding/rs/rs_encoder.go, x/math/dsp/coding/rs/rs_decoder.go, x/math/dsp/coding/rs/rs_utils.go]
tests: [x/math/dsp/coding/rs/rs_test.go, x/math/dsp/coding/rs/rs_roundtrip_test.go, x/math/dsp/coding/rs/rs_lossy_test.go, x/math/dsp/coding/rs/rs_streaming_test.go, x/math/dsp/coding/rs/rs_utils_test.go]
test_result: pass
complete: no
correct: yes
evidence: "ER-READ-CODE-36 (2026-12-25): real RS over GF(2^8), 0x11D, first root alpha^0; encoder parity equals Python reedsolo for 8 vectors (incl. its README hello world) and RS(255,223); 0..t random byte errors corrected in RS(32,16), (20,10), (255,223), (15,9), (255,251) (400 blocks per error count); t+1..2t errors dropped in 1000 of 1000 trials per count (RS(32,16), (20,10)). The 2026-11-09 stub findings below are history."
---
# Reed–Solomon codec

**What it claims:** systematic RS(n,k) over GF(2^8), n ≤ 255, correcting t = (n−k)/2 symbol errors per block.

**What it does (since ER-READ-CODE-36):** systematic RS(n,k) over GF(2^8), field polynomial 0x11D, generator α = 2, first consecutive root α^0 (the reedsolo / QR / Wikiversity convention; not the CCSDS/DVB RS(255,223), which uses 0x187 and a dual basis). The encoder appends n−k parity bytes (shift-register division by g(x)); the decoder computes syndromes, Berlekamp–Massey, Chien search and Forney, corrects up to t = (n−k)/2 byte errors per block and drops a block it cannot correct (locator degree > t, roots not all in the block, or a non-zero syndrome after correction). A block within t errors of a *different* codeword is decoded to that codeword (undetectable); for RS(32,16) that is about 1e-12 of random blocks. The 2026-11-09 stub it replaced computed XOR parity and never corrected; the wire output changed (the n−k parity bytes of every block; the data bytes are the same), which also affects `cmd/audio --encoding rs`, both ends of which are in this repo.

**Stream sync:** the decoder still searches for block boundaries inside a read. A window that is not at the start of the read, nor a whole number of blocks on, is accepted only if it is already a codeword (RS(255,k) is cyclic: a window shifted by up to t bytes is within t errors of a codeword and would otherwise decode to the wrong data). A failed block is dropped without a signal; the options for reporting it are listed in ER-READ-CODE-36.

**Where:** `Encoder.Process` `rs_encoder.go:77-180` (k-byte blocks, encodes each through `rsEncoderImpl`), `Decoder.Process` `rs_decoder.go:76-219` (block alignment search at :153: tries offsets 0..n−1 until a block "decodes"), helpers `rs_utils.go` (`CalculateRSParams`, `CalculateCodeRate`, `CalculateOverhead`, `MaxCorrectableErrors`, `CalculateOptimalBlockSize`, `EstimateErrorCorrectionCapability` :130, `CalculateBlockCount/EncodedLength/DecodedLength`).

**Inputs → outputs:** `chain.Processor[byte,byte]`; k data bytes → n bytes; decoder n → k (or nothing for a failed block). Constructor panics on n ≤ k, k ≤ 0, n > 255, t < 1.

## Completeness review

- Complete: no — stub. Also: the trailing partial block (< k bytes) is never flushed or padded (probe: 7 bytes into RS(15,11) → 0 bytes out; `rs_encoder.go:164-166` keeps it buffered forever); failed blocks are silently skipped (`rs_decoder.go:163-169`), so output length shrinks with no erasure signal; the offset search can lock onto a wrong alignment because the stub accepts blocks with ≤ t parity mismatches.
- Tested: 36 tests pass, but the lossy tests assert only `bytesDecoded >= 0` (`rs_lossy_test.go:82,113,144,173,254`) and comment that correction is not expected (:80, :252). Clean-channel roundtrips and helper arithmetic are checked.
- Correct: no. Probe (200 trials each): 0 data-symbol errors → 200 ok; 1 error → 0 corrected / 200 dropped; 2 errors → 199 dropped, 1 wrong data passed. Two errors with equal XOR delta → corrupted data accepted as valid. Theory for real RS(255,223): all patterns of ≤ 16 symbol errors corrected.
- `EstimateErrorCorrectionCapability` is a heuristic, not the block success probability Σ_{i≤t} C(n,i)p^i(1−p)^{n−i}: probe gives 0.92 for RS(255,223) at p = 0.01 (binomial ≈ 1.000) and 0.96 at p = 0.1 (binomial ≈ 0.000) — increasing error rate *raises* the estimate in that range.
- Impact: `cmd/audio --encoding rs` (`cmd/audio/common.go:492`, gen/recv_mask.go) uses this stub, so "RS" runs in the audio modem provide error detection-by-dropping only.

## TODOs

- [x] Implement real RS over GF(256): generator polynomial, syndromes, Berlekamp–Massey, Chien search, Forney (done in ER-READ-CODE-36; erasures not supported) — rs/rs_library.go #p1 #ER-023
- [ ] Flush/pad the final partial block (with length header) — rs/rs_encoder.go:164-176 #p1 #ER-023
- [ ] Replace `EstimateErrorCorrectionCapability` with the binomial tail — rs/rs_utils.go:130-160 #p1 #ER-023
- [x] Tests assert corrected output for ≤ t errors and failure for > t — rs/rs_correct_test.go, rs_known_test.go (the old lossy tests still assert only bytesDecoded >= 0) #p2
- [ ] Emit erasure/failed-block info instead of silently skipping; frame sync via marker, not offset search — rs/rs_decoder.go:150-200 #p2
- [ ] Add block interleaving (depth D) for burst errors on audio — rs/ #p2

## Links

- Module: [[line-coding-and-fec]]
- Workstream: [[W7-filters-codecs-voice]]
- Related: [[audio-modem-cli]]
