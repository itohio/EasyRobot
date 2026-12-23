---
type: research
status: draft
owner: ideation
tags: [easyrobot, research, ideation, vision-nav, primitives, k210, imu, bow, place-recognition, topological-map]
workstream: [W2, W5]
created: 2026-11-10
updated: 2026-11-12
---

# Navigation as primitives: bricks for data collection (UnitV images + features + IMU), offline analysis, BoW and place codes, VO, depth slices, topological map

**Brief:** (private notes). Supersedes parts of [[2026-11-10-vision-nav]] (§5 here). Related: [[2026-11-10-simulation]] (the wheeled sim), `tasks/ER-K210-REC.md` (the UnitV recorder), `tasks/ER-QU8.md` (uint8 MobileNetV1 in qnet and kmodelc).

**Status:** draft 3, one complete file for verify's whole-file recheck. Nothing built.
- **Draft 2** folded ux UX-29 (N1, N2, N5–N10 accepted; N3 deferred; N4: no OpenCV, pose truth out of phase A).
- **Draft 3** folds verify's 14 fixes (`verification/O-007-nav-primitives.md`) with Leader's calls:
  - the frontend oracle is `kpu.Emulate`;
  - MPU6050 configuration limits and the `kd_tree.go:244` prune bug become proposed EasyRobot tickets (§6);
  - budgets are for 8×8×256 features;
  - the single port turns the IMU choice into owner options, now that k210's probe is done;
  - the missing MCU VO and place-recognition prior art is added.

**Labels:** observed, reported, inferred, `#verify`.

**Network:**
- **Drafts 1–2:**
  - 2 web searches (UnitV specs; M5StickC/StickV IMU);
  - 1 empty fetch of `docs.m5stack.com/en/unit/unitv` (script-rendered then);
  - 1 read of the UnitV datasheet PDF (`media.digikey.com`, `U078_Web.pdf`).
- **Draft 3:**
  - 9 `api.github.com` licence and activity requests (PX4/Flow → PX4/PX4-Flow, pulp-platform/pulp-dronet, ethz-asl/kalibr, ethz-asl/hfnet, dorian3d/DBoW2, rmsalinas/DBow3, rmsalinas/fbow, UZ-SLAMLab/ORB_SLAM3);
  - 3 `raw.githubusercontent.com` LICENSE reads (kalibr, DBoW2, fbow: 404).
  
  The M5Stack docs pages and RM-MPU-6000A values are **reported** from verify's reading and k210's probe evidence.

**Owner (verbatim, roster `decisions.md`):**
- **Frontend** (2026-11-10): "wait, model frontend runs on k210 - feature extraction is the most heavy thing and it already has a camera. the rest can run on rp2040, or esp32, or rpi0 and process the features into odometry or depth map. ofc aicamera can calculate depth map and return only relevant slices of it (1cm before the robot and at horison(horison could change according to imu though) to conserve spi bandwidth. the brains of the robot would process the rest (odometry, bow, etc)"
- **Radio** (2026-11-10): "what difference does it make? right now no robot pipeline needed. this is all about building primitives first. first i collect images and features and imu with aicamera(does aicamera have imu? if yes, we can use it to track position and orientation as a groundtruth-ish truth for odometry), then analyse it, work on bow algorithm offline, only then we decide and only then we try to put everything together in a robot platform! radio is irrelevant at this point like at all. (i have an omniwheel platform with possibly dead battery, but it is wifi and bluetooth - it also has proper controller with the same esp32. check m5stack rover - i already drove it and collected some images like 10 years ago)."
- **Robot** (2026-11-10): "Bench/handheld first". Sensors: "fully vision based. it should learn from mistakes(has imu, detects fall, incline and so on, so it could learn what features to avoid)".
- **Bricks** (2026-11-10): "i want primitives like other primitives(gait, matrix ops, filters, etc.) - interface based where possible for performance reasons, using graphs, sets and other primitives. kiss and solid. single responsibility principle is very important to me. building bricks and then the hous is important to me unless we know good bricks and good doors and good windows."
- **Training code** (2026-11-10): "research notes only" (private notes).
- **IMU and ground truth** (2026-11-12): IMU — "check if aicamera has an imu" / "not relevant, check if m5stack aicamera has imu"; ground truth — "not concerned yet, need the building blocks first".

## Verdict

1. **The UnitV has no IMU.**
   - **Evidence:**
     - M5Stack's UnitV-OV2640 page (U078, `https://docs.m5stack.com/en/unit/unitv`) and PDF list flash, the OV2640, 2 buttons, a WS2812 LED, a TF slot and **one HY2.0-4P port** on G34/G35, and no motion sensor (reported, verify).
     - **k210's read-only probe** confirmed it on the board: the camera is an OV2640, so the board is a UnitV, not a StickV. 23 SDA/SCL pin pairs, IO26/27, IO28/29 and the port's IO34/35 among them, gave 0 ACKs at any IMU address (observed in k210's evidence, evidence kept locally, §IMU probe).
   - **Phase A has no port conflict** (Leader's note): recording to the SD card needs no link to the brains, so an **I2C IMU on the HY2.0 port, read by the K210**, is the phase-A IMU (decision 1).
   - **The single port matters later:** its two signal pins carry **either** an I2C IMU **or** the UART link to the brains, not both, and SPI not at all. That only bites once the UnitV must also stream to a brains board, which gets its own options (decision 1b).
   - **What the IMU is good for:** orientation (roll and pitch drift-free against gravity, yaw drifting), falls, impacts and inclines.
   - **What it isn't:** position. Double-integrated accelerometer error grows with t², so it is "ground-truth-ish" for attitude and events only. Position and scale come later, from the owner's notebooks.
2. **Fifteen bricks (B1–B15), each with one job and a small Go interface** (§1).
   - **Interfaces:** plain data types through caller-owned buffers, with interfaces at brick boundaries (per frame or per sample), never inside per-pixel or per-cell loops, so the hot path stays allocation-free and devirtualised.
   - **Conventions:** follow named EasyRobot packages (§1.0).
   - **Wrappers:** two bricks (B4 attitude, B14 map) are thin wrappers over existing packages.
3. **Order:**
   - **Data collection first:** recording format and session header, IMU sampler with a hardware FIFO, `navrec verify`/`export`, a calibration session.
   - **Then offline analysis:** attitude, hazard labelling, matcher, vocabulary, place code, index, recogniser evaluation, interchange formats.
   - **Then on-device heads:** VO, depth slices.
   - **Last:** the topological map and the platform, when the owner picks the robot.
   - **Deferred (owner):** pose truth and a truth-check session. The wheeled simulator later supplies exact poses and repeatable rooms.
4. **Reuse, not rebuild** (§2): the graph, search and k-d tree primitives, AHRS filters, the `filter.Filter` contract, an MPU6050 driver, an optical-flow sensor (ADNS3080), encoders, a ToF ranger (VL53L0X), qnet, the KPU runner, emulator and converter, a graph file format in `x/marshaller/graph`, and a BM25 inverted index in `x/knowledge`.
   - **Not used:** the gocv vision stack (no OpenCV on the host, none to be installed; Leader, N4).
   - **Fixes first:** two existing pieces need fixes before use, proposed as EasyRobot tickets (§6): the MPU6050 driver's fixed 125 Hz / 5 Hz / ±2 g configuration, and the k-d tree's prune bug.
5. **Superseded:** vision-nav decisions 1 (S3-only frontend), 9 (radio) and 15 (robot prerequisites), per the owner's words (§5).

## 1. The bricks

### 1.0 Conventions, each from a named package (fix 9)

| Convention | Source in EasyRobot | Used here |
|---|---|---|
| `dst` buffers passed in and returned; no allocation per call | `x/math/mat` (e.g. `mat3x3.go:12` `type Matrix3x3 [3][3]float32` and its methods writing into receivers) | every brick that produces data |
| streaming filters: `Update(timestep float32, input T)`, `Reset()`, `Input() T`, `Output() K` | `x/math/filter/filter.go:7-16` (`Updater`, `Resetter`, `Filter[T, K]`) | **B4 attitude implements `filter.Filter[IMUSample, Attitude]`**; B3's clock fit implements `Updater`. **B5 and B11 don't**: each sample may emit zero or more events into a caller's slice, which `Output() K` (one value) can't express, so they keep `Observe(…, dst) []T` |
| time | gait uses `time.Time` / `time.Duration` (`x/math/control/motion/gait/types/contracts.go:63,77-78,133`) | **`time.Duration` since boot, per clock domain.** It is the same `int64` as gait's `Duration`, so no conversion. `time.Time` is avoided because its wall and monotonic fields don't survive a fixed-size on-disk record, and devices have no wall clock |
| an interface per brick so implementations swap (KPU vs host qnet extractor, BoW vs learned code) | `x/devices` drivers behind `devices.I2C`/`devices.SPI`/`devices.Pin` (`mpu6050.go:72`, `adns3080.go:77`) | all bricks |
| no interface inside inner loops | — | matchers, coders, index scans |

### 1.1 Shared data types (one small package, e.g. `x/vision/navtypes`)

```go
// Grid shape of the current frontend (REC, K9): 8×8 cells × 256 channels.
const (
    GridH, GridW, GridC = 8, 8, 256
    SliceW              = GridW // depth-slice width = grid columns (fix 6)
)

// FeatureGrid is one frame's frontend output: H×W cells of C int8/uint8 values.
type FeatureGrid struct {
    H, W, C int
    Data    []byte  // len H*W*C, cell-major (HWC), raw quantised values: 16 KiB at 8×8×256
    Signed  bool    // int8 (qi8) or uint8 (QU8)
    Scale   float32 // dequant: real = Scale*(q - Zero)
    Zero    int32
    Version [8]byte // feature version id: hash(model, input size, cut layer) (vision-nav G8)
}

// IMUSample is 24 bytes in memory (8 + 12 + 4 padding) and on disk (fix 4).
type IMUSample struct {
    T    time.Duration // since boot, K210 clock (§1.5)
    Acc  [3]int16      // raw counts; scale in the session header
    Gyro [3]int16
}

// FrameMeta carries both timestamps: REC alternates JPEG and feature modes,
// measured skew ≈ 177 ms (fix 8).
type FrameMeta struct {
    Seq            uint32
    TJPEG, TFeat   time.Duration // exposure-midpoint estimates, K210 clock
    Exposure, Gain uint16
    JPEGLen        uint32
}

type Pose2 struct{ X, Y, Yaw float32 }          // planar, metres/radians
type Attitude struct{ Roll, Pitch, Yaw float32 } // radians; Yaw drifts without a magnetometer

type DepthSlices struct { // constant length (fix 6): 2 × 8 B per frame at GridW = 8
    Near, Horizon [SliceW]uint8
    HorizonRow    int16
}
```

### 1.2 Brick list

| # | Brick (one job) | Interface sketch | Data in → out | Runs on | Budget (inferred unless stated) |
|---|---|---|---|---|---|
| B1 | **Recording codec**: read and write a recording (frames, features, IMU, sync events) in the ER-K210-REC layout | `type RecWriter interface{ Frame(m *FrameMeta, jpeg []byte, f *FeatureGrid) error; IMU(s []IMUSample) error; Sync(e SyncEvent) error; Close() error }`; `type RecReader interface{ Next(m *FrameMeta, jpeg *[]byte, f *FeatureGrid) error; IMU(t0, t1 time.Duration, dst []IMUSample) []IMUSample }` | → `/REC/<session>/NNNNNN.jpg`, `.feat`, `session.jsonl`, **+ `imu.bin`** (24 B records, the `IMUSample` layout) **+ `sync.jsonl`** (only with a separate logger) | writer: UnitV; reader: host (Go) | SD write time dominates (ER-K210-REC R0); `imu.bin` at 200 Hz = 4.8 KB/s |
| B2 | **IMU sampler**: configure an IMU and drain its hardware FIFO into timestamped samples | `type IMUSource interface{ Read(dst []IMUSample) ([]IMUSample, error); Rate() int; Scale() (accLSB, gyroLSB float32) }` | FIFO bytes → `IMUSample` | phase A: UnitV (K210 hardware I2C on the port's IO34/35, the pins k210's probe scanned; decision 1); later possibly the brains board (decision 1b) | 200 Hz; a 256-sample ring = 6 KiB. **Not** `x/devices/mpu6050` as is: its `Configure` hard-codes `SMPLRT_DIV=7`, `CONFIG=0x06`, `ACCEL_CONFIG=0x00` (`mpu6050.go:89-107`) = **125 Hz, 5 Hz DLPF (19 ms), ±2 g** (RM-MPU-6000A, reported), with no FIFO and 3 allocations per read (`:114-133`). Needed settings below (§1.5); a ticket proposes them (§6) |
| B3 | **Time sync** (only with a separate logger): map a second clock onto the K210 clock | implements `filter.Updater[SyncPair]` + `ToLocal(remote time.Duration) time.Duration; Residual() time.Duration` | sync pairs → offset + drift (linear fit) | host offline (or the logger) | ≤ 1 ms residual target; cross-check the method against Kalibr's temporal calibration (§4) |
| B4 | **Attitude estimator**: IMU → roll/pitch/yaw | **implements `filter.Filter[IMUSample, Attitude]`** over `x/math/filter/ahrs` (`NewMadgwick`/`NewMahony`; `Update(timestep, matTypes.Matrix)`, `madgwick.go:69`). The adapter passes a reused **`*mat.Matrix3x3`**: 0 allocations, while a value costs 1 per call (verify) | samples → attitude | UnitV (for the horizon) and host | Madgwick: **109** operations per update for the IMU-only filter, 277 with a magnetometer (Madgwick's report, reported) |
| B5 | **Hazard labeller**: IMU events → labels on the frames before them | `type HazardDetector interface{ Observe(s *IMUSample, a Attitude, dst []Hazard) []Hazard }`; `Label(frames []FrameMeta, h Hazard, window time.Duration, dst []FrameLabel) []FrameLabel` (not `filter.Filter`: variable output, §1.0) | samples → `Hazard{Kind: FreeFall\|Impact\|Incline\|TipOver, T, Severity}` → frame labels (by `TFeat`) | host offline (later on the brains) | thresholds in §1.5 need ±8 g range |
| B6 | **Pose truth** (*not a phase-A brick*; Leader, N4) | `type PoseTruth interface{ At(t time.Duration) (Pose2, Attitude, Quality) }`: the Go side only **loads** a `pose_truth.csv` | attitude (B4) + a pose computed **in the owner's notebooks** (OpenCV-Python in his venv) → `pose_truth.csv` (§1.3) | host | IMU-only position is never used (§1.5) |
| B7 | **Feature matcher**: corresponding cells between two grids | `type Matcher interface{ Match(a, b *FeatureGrid, dst []CellMatch) []CellMatch }` | 2 grids → cell pairs + distance | host now; brains later | 8×8 grid: 64 × 64 dot products of 256 values ≈ **1 M MACs** per pair (verify checked) |
| B8 | **Vocabulary**: cell descriptor → word id | `type Vocabulary interface{ Word(desc []byte) uint32; Size() int }`; trainer on host: `Train(descs [][]byte, k, levels int) Vocabulary` | descriptor → word | train: host; use: brains | 2-level tree, k = 32 → 1,024 words; centroids 1,024 × 256 B = **256 KiB**: in **flash** on an RP2040 (264 KB RAM), RAM or PSRAM on an ESP32-S3 |
| B9 | **Place coder**: grid → compact place code | `type PlaceCoder interface{ Encode(g *FeatureGrid, dst []byte) []byte; Len() int }`; impl 1: BoW tf-idf histogram (sparse, via B8); impl 2: learned projection (32–128 int8 B, vision-nav §2.3) | grid → code | brains (or UnitV if cheap) | BoW: one `Word` per cell, 64 lookups per frame. With 8×8 cells of large receptive field, BoW behaves more like a global descriptor, so phase B also compares **cut layers** (Sünderhauf 2015, §4) (verify's note) |
| B10 | **Place index**: store codes, find nearest | `type PlaceIndex interface{ Add(id NodeID, code []byte); Query(code []byte, k int, dst []Hit) []Hit; Len() int }`; impls: **inverted index** (BoW; `x/knowledge`'s BM25 index is the in-repo pattern, §2) and **brute-force** int8 L2/Hamming for 32–128-D codes. **Not** the k-d tree until its prune bug is fixed (§6): `kd_tree.go:244` compares `diff*diff` with an unsquared `bestDist`; verify's probe found 194/2,000 wrong nearest neighbours at scale 100, and `ER-028-graph-fixes.md:33` leaves it out. It also offers only single-NN (`kd_tree.go:197`). Test: brute force vs tree agree on 2,000 queries at scales 0.1–100 | code → top-k node ids + distances | brains | brute force: 2,000 codes × 128 B = 256 KB scanned per query |
| B11 | **Place recogniser**: decide "I'm at node n" from a stream of query results | `type Recognizer interface{ Observe(t time.Duration, hits []Hit) (NodeID, Confidence, bool) }`; temporal consistency (k frames agree, best/second ratio < 0.8, vision-nav §3) or SeqSLAM-style sequence matching (not `filter.Filter`, §1.0) | hits stream → accepted place | brains | O(k) per frame |
| B12 | **VO head** (interface now, model later) | `type VOHead interface{ Delta(prev, cur *FeatureGrid) (Pose2, float32) }` (planar delta + confidence) | 2 grids → delta | brains (int8 head) / host | head size decided by training (vision-nav §2.1); **baseline:** the ADNS3080 optical-flow sensor already in EasyRobot (§2, PX4FLOW in §4) |
| B13 | **Depth-slice producer** (UnitV) and **consumer** (brains) | `type Slicer interface{ Slices(g *FeatureGrid, horizonRow int, dst *DepthSlices) }` | grid (+ a depth or free-space head) + pitch → 2 rows of distance bins | producer: UnitV; consumer: brains | **2 × `SliceW` = 16 B per frame** at the 8×8 grid, against **16 KiB** for a whole grid (fix 6). Horizon row `y = cy − f·tan(pitch)` (pinhole, roll derotated). "1 cm before the robot" needs a tilted camera (§1.5, decision 7) |
| B14 | **Topological map**: places and traversals | wraps `x/math/graph`'s `GenericGraph[N, E]` (`generic.go:235`) with `N = Place{Code []byte, GridRef, Visits}`, `E = Traversal{Delta Pose2, Cov [3]float32, OK, Fail uint16}`; `AddPlace`, `Traverse`, `Path(from, to)` (**reuse** `NewDijkstra`/`NewAStar` `.Search`, `ConnectedComponents`); saved with `x/marshaller/graph`'s node/edge file format (§2). **ER-028's graph fixes first** (stored-node handles, cycle checks) | places + deltas → graph, paths | brains + host viewer | per node ≈ 128 B code + a **16 KiB grid** if kept for geometric checks: **about 500 nodes with grids in 8 MB PSRAM** (fix 6); codes only: tens of thousands |
| B15 | **Offline analysis tools** | Go `navrec`: `verify`, `export`, `labels --sheet`, `eval` with a registry of coders/recognisers (below); Python notebooks in the private research notes (owner rule) | recordings → reports and datasets | host | `.npy` export is a small writer (no new dependency, inferred) |

**No set primitive exists in EasyRobot** (searched, verify confirmed), though the owner asked for "graphs, sets". The bricks need only id sets (visited nodes, word sets for BoW scoring), which a sorted `[]uint32` or a bitset covers. A tiny `x/math/set` (bitset + sorted-slice set, allocation-free) is a candidate ticket (§6), not a prerequisite.

**`navrec` commands (UX-29 N1, N6, N9, N10):**
- **`navrec verify <session>`:** one PASS/FAIL line per phase-A done-when item, with the numbers, e.g. `imu 200.1 Hz, gaps 0.2 % (3 runs of ≤ 15 ms), fifo max 11/85 samples → PASS`, `jpeg 2400/2400 decode → PASS`, `feat 2400/2400 parse, version 3f1c… → PASS`, `timeline: K210 clock, frame skew 177 ms → PASS`.
- **`navrec export <session> <dir>`:** one documented folder (§1.3) plus a README and a ~20-line notebook loader snippet.
- **`navrec labels <session> --sheet`:** a contact sheet (PNG grid) of hazard-labelled frames with their event, severity and time offset.
- **`navrec eval --coder bow|learned|<name> --recognizer temporal|seq|<name> [--cut <layer>]`:** recall@k and PR curves. Coders and recognisers register themselves by package (`navrec.RegisterCoder(name, ctor)`).

**Recorder LED states while running** (N6): recording · IMU missing · SD nearly full, beside ER-K210-REC's no-card and write-error patterns.

**Session header** (first `session.jsonl` line, N7):
- firmware commit;
- feature version id + model hash + input size + cut layer;
- calibration id;
- IMU part + register settings + accel/gyro scale + rate + FIFO mode;
- sync method (same clock / UART pairs);
- rig orientation (camera pitch on the mount, height);
- room, lighting, operator, bench reference if any, start time.

### 1.3 Export and interchange formats (UX-29 N1, N2)

**Export folder** (`navrec export`), one per session. Everything is time-aligned on the session's clock in seconds (float64):

| File | Content |
|---|---|
| `meta.json` | the session header, clock domain, calibration id, export tool version |
| `frames.csv` | `seq, t_jpeg, t_feat, jpeg, exposure, gain, jpeg_bytes` (fix 8: both timestamps) |
| `features.npy` + `features.json` | `[N, 8, 8, 256]` int8 or uint8; json: dtype, scale, zero point, feature version id, cut layer |
| `imu.npy` | `[M, 7]` float32: t, acc x/y/z (m/s²), gyro x/y/z (rad/s) |
| `attitude.npy` | `[M, 4]` float32: t, roll, pitch, yaw (rad) from B4 |
| `labels.csv` | `seq, hazard, severity, event_t` (B5) |
| `pose_truth.csv` (when present) | `t, x, y, yaw, quality` (written by the notebooks, read back by Go) |
| `README.md` | what each file is, units, and the loader snippet |

**Trained artifacts, both directions:**
- **Vocabulary (B8):** `centroids.npy` (`[K, 256]` int8/uint8, flat array, node order defined in `vocab.json`) + `vocab.json` (branching `k`, levels, node order, idf weights, descriptor dtype, the feature version id it was trained on).
- **Learned place code (B9 impl 2):** int8 TFLite, loaded by the existing qnet `tfl` loader; or `.npy` weights + a `json` header for a single projection layer.
- **Round-trip test:** Go writes → `.npy`/json → Go reads gives identical bytes; a Python fixture produced by numpy loads in Go with the same values.
- **Feature version check:** a vocabulary or code trained on one feature version id refuses to load against another.

### 1.4 Builds for (UX-29 N5) and the frontend oracle (fix 1)

Each brick declares where it must build, checked in CI by `tinygo build` of a tiny harness per target (host builds by `go test`). No brick imports gocv or uses cgo; per-call paths don't allocate.

| Brick | host | TinyGo k210 (UnitV)* | TinyGo esp32 / rp2040 (brains) |
|---|---|---|---|
| shared types, B1 writer | ✓ | ✓ | ✓ |
| B1 reader, B3, B5 (offline), B15 | ✓ | — | — |
| B2 IMU sampler, B4 attitude | ✓ | ✓ | ✓ |
| B7 matcher, B8 vocabulary (use), B9 coder, B10 index, B11 recogniser, B12 VO head, B14 map | ✓ | optional | ✓ (B8 centroids in flash on rp2040) |
| B13 slicer (producer / consumer) | ✓ | ✓ (producer) | ✓ (consumer) |
| B6 loader | ✓ | — | — |

\* The k210 column builds against `drivers/unitv/target/unitv.json`, which inherits `maixbit`. Keeping that file is an **open owner point** under "no custom TinyGo targets" (`decisions.md:348`, fix 14). If it goes, the column becomes `-target=maixbit` plus board constants.

**The frontend oracle is `kpu.Emulate`, not host qnet** (fix 1, Leader's call):
- **Bit-exact:** the KPU on the board and `kpu.Emulate` agree on **16,384/16,384** outputs (K9; reproduced by verify in `ER-K210-K9same.md`). The equivalence test compares a recorded `.feat` with `kpu.Emulate` on the same input image: **equal**, or it fails.
- **Host qnet is a statistic, not an oracle:** end to end, K9 measured 11,739 equal, 3,707 off by 1, **801 off by 2 and 137 off by ≥ 3** (`ER-K210-K9.md:425`); ±1 LSB holds per layer only. Offline analysis that runs qnet on host frames reports this distribution beside its results, with a bar: **≥ 70 % equal, ≤ 6 % at 2 LSB, ≤ 1.5 % at ≥ 3 LSB**, which K9's numbers (71.6 %, 4.9 %, 0.84 %) pass.
- **Recorded `.feat` files are the default input** for analysis; qnet features are used only for frames recorded without features.

### 1.5 IMU: configuration, sampling across stalls, and what it gives

**Register settings for B2** (MPU6050/MPU6886 family; RM-MPU-6000A values, reported via verify; fix 2):

| Register | Value | Gives |
|---|---|---|
| `CONFIG` (0x1A) `DLPF_CFG` | 3 | accel 44 Hz / gyro 42 Hz bandwidth (≥ 44 Hz asked), gyro output rate 1 kHz |
| `SMPLRT_DIV` (0x19) | 4 | 1 kHz / (1 + 4) = **200 Hz** |
| `ACCEL_CONFIG` (0x1C) `AFS_SEL` | 2 | **±8 g** (4,096 LSB/g), headroom for the 2.5 g impact threshold |
| `GYRO_CONFIG` (0x1B) `FS_SEL` | 2 or 3 | ±1,000 or ±2,000 °/s (handheld swings) |
| `FIFO_EN` (0x23) | accel + gyro xyz | 12 B per sample into the FIFO |
| `USER_CTRL` (0x6A) | FIFO enable (+ reset on start) | — |
| read path | `FIFO_COUNT_H/L` (0x72/0x73), burst `FIFO_R_W` (0x74) | one I2C transaction per drain |

**Sampling across frame stalls** (fix 3):
- The K210 stalls for **20.6 ms per inference** and **46–47 ms per camera mode switch** (k210, `ER-K210-REC.md` R4 prep). TinyGo's K210 `time.Sleep` returns early (`decisions.md:268`), so software-timed polling at 200 Hz isn't reliable.
- **Mechanism: the IMU's hardware FIFO.** It holds 1,024 B = **85 samples = 425 ms** at 200 Hz (12 B per sample; FIFO size reported from the MPU-6050 product spec, `#verify` for the MPU6886). The recorder drains it once per frame loop. The worst stall (47 ms) is **10 samples**, an 8.5× margin.
- `navrec verify` prints the FIFO high-water mark and flags an overflow (the FIFO_OFLOW interrupt bit).
- **"One clock"** means FIFO samples **timestamped on the K210 clock**. At each drain, the newest sample gets the drain time; earlier ones are spaced back at 1/200 s. The residual against the drain time is logged, and a gap shows as a sequence break.
- A timer interrupt or the second hart are fallbacks if the FIFO ever proves insufficient.

**What it gives:**
- **Attitude:** roll and pitch are observable from gravity, so a Madgwick/Mahony filter keeps them drift-free while the rig isn't accelerating hard. **Yaw drifts** with gyro bias: MPU6050/MPU6886 have no magnetometer. Over a 2-minute bench session expect degrees of yaw drift (inferred).
- **Position:** double-integrating acceleration turns a bias `b` into an error of ½·b·t². With b = 0.02 m/s² that is 0.25 m after 5 s and 1 m after 10 s (arithmetic, verify checked). **So the IMU isn't a position ground truth.** When position truth is needed (not phase A), it comes from the owner's notebooks; a truth-check session is deferred (the owner said: "not concerned yet, need the building blocks first").
- **Events** (B5 thresholds, starting values to tune on recordings):
  - **free fall:** |a| < 0.3 g for > 80 ms;
  - **impact:** |a| > 2.5 g or jerk spike (needs ±8 g; ±2 g clips at 2 g);
  - **incline:** pitch or roll > 12° held 0.5 s;
  - **tip-over:** gravity direction rotates > 60°.
  
  The frames 0.5–2 s **before** an event get the label (approaching hazard), so the cells in the lower image rows become negative examples for traversability: the owner's "learn what features to avoid".

**The near slice, "1 cm before the robot"** (fix 14, arithmetic):
- **Where the floor first appears:** a level camera at height h first sees the floor at h / tan(½ vertical FOV). The OV2640 module's stated field of view is 65° (UnitV datasheet).
  - If that is the vertical FOV, h = 10 cm sees the floor from **≈ 16 cm** out.
  - If it is the diagonal (vertical ≈ 41° at 4:3), from **≈ 26 cm**.
  - verify's estimate is 21–26 cm.
- **What it would take:** seeing 1 cm in front needs the lower edge of the view at atan(10/1) ≈ 84° below horizontal, so the camera **tilted down ≈ 52–64°**. That costs the horizon row.
- **Options:** a second, downward camera; or accept a near row ≈ 20 cm out. This is owner decision 7.

## 2. What EasyRobot already has (reuse)

Observed (exported names, `file:line`; additions in draft 3 marked +). Packages that import gocv (OpenCV through cgo) are **host-only**.

| Package | Key exported API | Use for bricks | Notes |
|---|---|---|---|
| `x/math/graph` | `GenericGraph[N,E]` + `NewGenericGraph`, `AddNode/AddEdge/…` (`generic.go:235-609`); `NewDijkstra(g).Search` (`dijkstra.go:19,31`), `NewAStar(g, h).Search` (`astar.go:24,38`); `LoopDetection`, `ConnectedComponents` (`cycles.go:5,43`); `GenericKDTree` (`kd_tree.go:23`, `NearestNeighbor` only, `:197`); also BFS/DFS, RRT*, `GridGraph`, `MatrixGraph` | B14 map, paths | **ER-028** (backlog: cycle checks, detached handles, RRT*, decision-tree balance; `generic-graph.md:35`) lands before B14. **The k-d tree prune bug (`kd_tree.go:244`) is outside ER-028 (`ER-028-graph-fixes.md:33`)**: proposed ticket (§6) |
| + `x/marshaller/graph` | node/edge/data file headers and records (`format.go:28` `NodeFileHeader`, `:39` `EdgeFileHeader`, `:58` `NodeRecord`; `data.go:13` `DataType`) | saving and loading B14's map | an existing graph file format, so no new one |
| `x/math/filter` | `Filter[T, K]` = `Updater` + `Resetter` + `Input()` + `Output()` (`filter.go:7-16`) | the contract B3/B4 implement | — |
| `x/math/filter/ahrs` | `NewMadgwick`, `NewMahony`; `Update(timestep, matTypes.Matrix)`; `Output() vec.Quaternion` (`madgwick.go:23,69,91`) | B4 | pass `*mat.Matrix3x3` (0 allocations) |
| `x/math/filter/{kalman,ekalman,median,iir,…}` | Kalman, extended Kalman, FIR/IIR, median, Savitzky–Golay | B4 smoothing, B3 drift fit | — |
| `x/math/filter/slam` | **EKF localisation by ray casting on a given occupancy grid** (its README) | not used | draft 2 called it "TinySLAM-style": wrong, TinySLAM isn't EKF (fix 10) |
| `x/devices/mpu6050` | `New(bus devices.I2C, addr)`, `Configure`, `ReadAccelerometer`, `ReadGyroscope` (`mpu6050.go:72-127`) | B2 after the proposed fix (§6) | fixed 125 Hz / 5 Hz DLPF / ±2 g (`:89-107`); no FIFO; allocates per read (`:114-133`) |
| + `x/devices/adns3080` | `New(bus devices.SPI, cs, reset)`, `Configure`, `ReadMotion() (*MotionData, error)` (`adns3080.go:77-142`) | **B12 baseline**: optical-flow VO as on PX4FLOW (§4) | an SPI device: needs a link the UnitV's port can't give, so it would sit on the brains |
| + `x/devices/encoder` | `New(pinA, pinB, Config)`, `Device` (`encoder.go:23-60`) | wheel odometry for B12/B14 on the robot (phase D) | — |
| + `x/devices/vl53l0x` | `New(bus devices.I2C, addr)`, `Configure`, `Connected` (`vl53l0x.go:100-127`) | near-range ground truth for B13's near slice (phase C) | I2C, so it would share the bus with the IMU |
| + `x/knowledge` | BM25 lexical index over chunks with field weights (`knowledge.go:240` `SearchLex`; `internal/storeutil/storeutil.go:18-27`) | the in-repo inverted-index and BM25 pattern for B10's BoW index (tf-idf ≈ BM25's idf) | text-oriented; B10 reuses the structure, not the package |
| `x/math/nn/qnet` (+ `tfl`) | int8 graph runner, MobileNet, TFLite loader (`runner.go`, `mobilenet.go`, `tfl/`) | host features for frames without `.feat`; statistic vs the KPU (§1.4) | no gocv |
| `drivers/kpu` (+ `compile`, `kmodel`) | K210 KPU runner (`kpu_k210.go`), **emulator** (`emulated.go`, `kpu.Emulate`), converter (`compile`, `cmd/kmodelc`) | the UnitV frontend; **the bit-exact oracle** (§1.4) | — |
| `drivers/unitv` | board definition, examples (`examples/colorbar`), target `target/unitv.json` | B1 writer, B2 on IO34/35 | the target file is an open owner point (§1.4) |
| `x/vision/{detect,extract,match}/features`, `x/vision/odometry/{pose,phase}`, `x/vision/stereo/depth`, `transform/undistort` | ORB/SIFT/FAST/KAZE, matching, pose, phase correlation, stereo depth, undistort (gocv) | **not used**: no OpenCV on the host, none to be installed (Leader, N4) | host-only |

**Absent (searched, not found):**
- bag of words, vocabulary, VLAD or place codes;
- a place index;
- topological-map types;
- IMU time sync and an IMU logger format;
- MPU6886/ICM/BMI drivers;
- hazard labelling;
- a k-NN query on the k-d tree;
- a TinyGo-capable feature matcher over KPU cells;
- **a set primitive**.

## 3. Order of work

| Phase | Needs these bricks | Done when |
|---|---|---|
| **A. Data collection (now; bench/handheld)** | B1 codec (+ `imu.bin` 24 B records, the session header, both frame timestamps), B2 IMU sampler (FIFO, §1.5 settings; the proposed MPU6050 ticket or an MPU6886 driver), the shared types, `navrec verify` and `export` | a **calibration session** first (UX-29 N8: checkerboard JPEGs from the UnitV; intrinsics computed in the notebook; stored with a calibration id every later session names). Then a 2-minute handheld run where `navrec verify` prints PASS for: every JPEG decodes; every `.feat` parses; IMU at a steady 200 Hz with < 0.5 % gaps; **FIFO high-water ≤ 20 samples of 85, no overflow** (worst stall 47 ms = 10 samples); frames and IMU on the K210 clock. `navrec export` loads in the notebook snippet, and a recorded `.feat` equals `kpu.Emulate` on its frame |
| **B. Offline analysis** | B4 attitude, B5 hazard labeller (+ `labels --sheet`), B7 matcher, B8 vocabulary, B9 place coder (BoW first; **cut layers compared**), B10 index (brute force / inverted), B11 recogniser evaluation (`navrec eval` + registry), the interchange formats and their round-trip test | recall@1 / recall@5 on revisits within the owner's rooms; hazard labels on deliberate tilt runs, checked on the contact sheet |
| **C. On-device heads** | B12 VO head (vs an ADNS3080 flow baseline), B13 slicer (needs a depth or free-space head; near row per decision 7), B9 learned code | heads run on the chosen brains within the frame budget; builds-for checks green |
| **D. Map and platform** | B14 topological map (after ER-028), B11 online, the platform (RoverC candidate, owner), the UnitV ↔ brains link (decision 1b) | the robot builds a graph in one room and returns to a node |
| **Later (deferred by the owner)** | B6 pose truth via the notebooks (N4); the truth-check session (N3) | VO baselines against `pose_truth.csv`; `scale error ≤ 3 %, yaw drift ≤ 5°` on a measured line + 360° turn |
| **Sim (later, SIM-tickets, wheeled first)** | — | exact poses, repeatable rooms and lighting changes for B6/B11/B14 tests; frames for the frontend pipeline test (SIM note) |

## 4. Prior art, famous first

Primary sources are the URLs given. Licences are from GitHub's API or the LICENSE file this session where shown (*API*), or reported by verify. "Ideas only" marks copyleft code we don't vendor.

| System | Primary source | Licence | Idea | What we borrow |
|---|---|---|---|---|
| **DBoW2** (Gálvez-López & Tardós, *IEEE T-RO* 2012) | github.com/dorian3d/DBoW2 | BSD-style (LICENSE text; API: NOASSERTION) | binary-descriptor vocabulary tree (hierarchical k-means, kᴸ words), tf-idf, **inverted index** for queries, **direct index** for geometric checks, temporal consistency | B8's tree, B9's tf-idf, B10's inverted index, B11's temporal check |
| **DBoW3** | github.com/rmsalinas/DBow3 | BSD-style (API: NOASSERTION) | DBoW2 generalised to any descriptor type, binary vocabulary files | descriptor-agnostic vocabulary over KPU cells |
| **FBoW** | github.com/rmsalinas/fbow | MIT (reported, verify; API: none detected) | a faster DBoW: flat, cache-friendly vocabulary layout | a flat array for B8's centroids (allocation-free, flash-friendly) |
| **FAB-MAP** (Cummins & Newman, *IJRR* 2008) | the IJRR paper (FAB-MAP 2.0 not read, verify) | — (paper) | probabilistic appearance-based place recognition: a Chow–Liu tree over word co-occurrence, so common-together words don't double count | a later B11 mode when BoW false positives on repeated textures show up |
| **ORB-SLAM (2/3)** | github.com/UZ-SLAMLab/ORB_SLAM3 (*API*) | **GPL-3.0**: ideas only | BoW candidates → covisibility consistency → geometric (Sim3) verification. **ORB-SLAM3 adds its own place-recognition method** (higher recall, multi-map "Atlas") on top of DBoW2 | the candidate → consistency → verification pipeline (vision-nav §3) |
| **NetVLAD** (Arandjelović et al., *CVPR* 2016) | the CVPR paper | — | aggregate local CNN descriptors as residuals to learned clusters → compact global descriptor | B9 impl 2 as BoW's comparison |
| **ConvNet features for place recognition** (Sünderhauf et al., *IROS* 2015) | the IROS paper | — | which CNN layer's features recognise places best, under viewpoint and appearance change | **compare cut layers** in phase B, not only BoW vs learned |
| **HF-Net** (Sarlin et al., *CVPR* 2019) | github.com/ethz-asl/hfnet (*API*) | MIT | one network for global (place) and local (matching) features, distilled for speed | a shared frontend feeding B9 (global) and B7 (local) |
| **SeqSLAM** (Milford & Wyeth, *ICRA* 2012) | the ICRA paper | — | match **sequences** of low-resolution images, robust to lighting change | B11's sequence mode: cheap, fits an MCU |
| **RatSLAM** (Milford et al.) | the papers | — | local view templates + pose cells → an **experience map**: a topological graph with odometry-corrected edges | B14's shape: edges carry odometry, corrected at revisits |
| **PX4FLOW** (Honegger et al., *ICRA* 2013) | github.com/PX4/PX4-Flow (*API*: redirected from PX4/Flow; licence not detected) | ideas only until checked | **VO on a microcontroller**: optical flow on an STM32F4 with a gyro for rotation compensation and a sonar for scale | B12's baseline shape (flow + gyro de-rotation + range for scale); EasyRobot's **ADNS3080** is the same idea in one chip |
| **Optical-flow sensors** (ADNS3080 and successors, e.g. Bitcraze's Flow deck) | vendor docs (not read this session) | — | a mouse-sensor flow chip + a ToF ranger give metric planar VO | an ADNS3080 + VL53L0X baseline for B12 (both drivers exist, §2) |
| **PULP-DroNet / AI-deck** (Palossi et al., *IEEE IoT-J* 2019; Tiny-PULP-Dronets 2024) | github.com/pulp-platform/pulp-dronet (*API*) | Apache-2.0 | a CNN for steering and collision probability running **on a GAP8 MCU** on a 27 g drone | a precedent for B13-style free-space heads on MCU-class silicon |
| **Monocular depth on GAP8** (arXiv 2303.10386) | the arXiv paper | — | small-CNN monocular depth on an MCU | B13's depth head sizing |
| **Kalibr** (Furgale et al., *IROS* 2013, temporal and spatial calibration) | github.com/ethz-asl/kalibr (LICENSE text, *API*: NOASSERTION) | BSD-style | camera–IMU **time offset** and extrinsics from a calibration session | B3's method check, and a phase-A calibration option if the notebook's checkerboard isn't enough |
| **TinySLAM / CoreSLAM** (*ICARCV* 2010) | the paper | — | ~200 lines of C, integer occupancy-grid laser SLAM | the KISS bar only (laser-based) |
| **ViNG / ViKiNG / GNM-ViNT-NoMaD** | papers (vision-nav §4) | — | graph of images + learned controllers | the image-graph and goal-image ideas; models far beyond MCUs |

**On microcontrollers specifically** (draft 2's "nobody runs … on a microcontroller" corrected, fix 11):
- **VO runs on MCUs:** PX4FLOW (STM32F4) and flow-sensor decks.
- **CNN perception runs on MCU-class silicon:** PULP-DroNet and monocular depth on GAP8.
- **What we didn't find shipped on an MCU** is BoW place recognition plus a topological map. The parts that fit are the vocabulary lookup (centroids in flash), a small inverted index, sequence matching and graph search.
- The CNN frontend stays on the KPU (the owner's split).

## 5. Superseded decisions in the vision-nav plan

| Vision-nav decision | Was | Now (owner, 2026-11-10 night) |
|---|---|---|
| **1** frontend | MobileNet shortlist; "run the owner's experiments **S3-only** at QQVGA first while the KPU compiler is decided" | **The K210 is the frontend** ("model frontend runs on k210 - feature extraction is the most heavy thing and it already has a camera"); the rest runs on the brains (RP2040, ESP32 or Pi Zero). The model shortlist stands; the S3-only path is dropped. K9's `kmodelc` + ER-QU8 (uint8 MobileNetV1) is the runtime |
| **9** radio | USB on the bench + ELRS | **Dropped for now** ("radio is irrelevant at this point like at all"); revisit at platform choice |
| **15** robot prerequisites | bumper/ToF, cliff sensor, encoders, e-stop, battery | **"Bench/handheld first"**; "fully vision based", the IMU labels hazards. The platform (candidate: the RoverC; the exact M5Stack model is unconfirmed) is chosen after phase B. The stop-path rules (UX-17) apply again when a robot moves |

The vision-nav note gets a one-line pointer at each of these rows to this section.

## 6. Proposed EasyRobot tickets (easyrobot writes them after this note is accepted; Leader's call)

| Ticket (proposed) | What | Check |
|---|---|---|
| **MPU6050 configurable, FIFO, allocation-free** | `Config{SampleRateHz, DLPF, AccelRange, GyroRange, FIFO}` with the §1.5 register values; `ReadFIFO(dst []IMUSample) ([]IMUSample, error)` burst drain; reads without per-call allocation (replace `:114-133`); MPU6886 WHO_AM_I accepted (register-compatible subset, `#verify`) | a register-trace test shows 0x19=4, 0x1A=3, 0x1C=0x10; `go test -gcflags=-m` shows no escapes on the read path; a fake I2C FIFO of 85 samples drains in order |
| **k-d tree prune fix + k-NN** | square the prune at `kd_tree.go:244` (compare `diff*diff` with the squared best distance); add `KNearest(query, k, dst)`; restore the commented kNN tests (`kd_tree_test.go:121-172`) | brute force vs tree agree on 2,000 queries at scales 0.1/1/10/100 (verify's probe: 194/2,000 wrong at 100 today; 0 with the squared prune) |
| *(candidate)* **`x/math/set`** | allocation-free bitset + sorted-slice set for ids | unit tests; TinyGo build |

## Decisions for the owner

| # | Decision | Options | Recommendation |
|---|---|---|---|
| 1 | **Phase-A IMU** (bench/handheld, recording to SD). The UnitV has none (datasheet + k210's on-board probe: 0 ACKs on 23 pin pairs, positive control at the camera). With no brains link in phase A, the **HY2.0-4P port (G34/G35) is free** | (a) an **I2C IMU module on the port** (MPU6050 or MPU6886), sampled by the K210 from its FIFO (§1.5); (b) **M5StickV**, if you have one (K210 + MPU6886 on board; not the board connected now) | (a). Tell me which IMU module you have, or approve buying one |
| 1b | **Later: the UnitV ↔ brains link** (phase C/D, when the UnitV must also stream features or slices to a brains board). The one port can't carry both the IMU and the link | (a) **UART link on the port, IMU moved to the brains board** (the brains timestamp it; B3 syncs the clocks over UART); (b) **USB to a Pi-class brain**, port kept for the IMU; (c) **one I2C bus on the port** shared by the IMU and the link (the K210 as I2C master to both; low bandwidth, `#verify` the brains as an I2C target) | decide at the platform step; (b) if the brains are Pi-class, else (a) |
| 2 | Ground truth: IMU for attitude and hazard events only; position truth and a truth-check session deferred (your "building blocks first") | — | Deferred (no decision needed now) |
| 3 | The brick list and conventions of §1 (named source packages; `filter.Filter` for streaming bricks where the output is one value; `time.Duration` since boot; caller-owned buffers; no interfaces in inner loops) | — | Yes |
| 4 | Recording format: ER-K210-REC's files **+ `imu.bin` (24 B records) + `sync.jsonl` (separate logger only)**, both frame timestamps, one feature version id per session | — | Yes; a small change to the recorder brief |
| 5 | BoW first over KPU cell descriptors (2-level tree, k = 32), tf-idf, inverted index (brute force for codes), temporal or sequence matching; a learned compact code and **other cut layers** as the comparisons | BoW only / learned only / both | both, BoW first, cut layers compared |
| 6 | Analysis: Go `navrec` (`verify`, `export`, `labels --sheet`, `eval` with a registry) + your Python notebooks in the private research notes; trained artifacts move both ways in the §1.3 formats; the frontend oracle is `kpu.Emulate` | — | Yes |
| 7 | **The near slice, "1 cm before the robot":** a level camera at 10 cm sees the floor only from ≈ 16–26 cm out (§1.5) | (a) tilt the UnitV down ≈ 52–64° (loses the horizon row); (b) accept a near row ≈ 20 cm out, with the horizon row kept; (c) a second, downward-looking sensor for the near field (a ToF like the VL53L0X, or a second camera) | (b) for now; (c) if the near field matters on the robot |
| 8 | Supersede vision-nav decisions 1, 9 and 15 as in §5 | — | Yes |
| 9 | The `unitv` TinyGo target file: keep it (it inherits `maixbit`) or build with `-target=maixbit` + board constants, under "no custom TinyGo targets" | keep / maixbit | your call (already an open point, `decisions.md:348`) |
