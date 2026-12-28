# EasyRobot

EasyRobot is a Go library and toolset for robots and embedded sensing: devices, signal processing, filters and navigation, vision, small neural networks, and the plumbing between them. The same packages build for a desktop or a Linux board with Go and, where they avoid the heap and cgo, for microcontrollers with [TinyGo](https://tinygo.org): develop and test an algorithm on the desktop, then run the same code on the robot.

Module: `github.com/itohio/EasyRobot` (Go 1.25).

## Module map

| Path | What is there |
|---|---|
| `x/math` | numerics and algorithms: `vec`, `mat`, `tensor`; `filter` (Madgwick AHRS, Kalman and extended Kalman, FIR, IIR, moving average, median, Gaussian, Savitzky–Golay, PLL, AGC, SLAM); `nav` (the Mahony attitude filter, an error-state Kalman motion estimator, pedestrian and strapdown dead reckoning, calibration); `control` (PID); `dsp`; `interpolation`; `graph` (search and planning); `grid` (occupancy maps); `fluid` (a 2D FLIP liquid); `swarm` (boids); `physics`; `gps` (geodesy); `colorscience`; `learn`; `nn`; `protocol`; `shape`; `primitive` (kernels) |
| `x/math/nav` | motion from an IMU: `strapdown` (dead reckoning with rest detection), `eskf` (error-state Kalman filter: attitude, velocity, position and both biases estimated jointly), `calib` (calibration at rest and from several poses), `pdr` (step detection) |
| `x/devices` | sensor and actuator devices over a small bus abstraction (I2C, SPI, serial, pins): IMU (`mpu6050`), optical flow (`adns3080`), time of flight (`vl53l0x`), spectral (`as734x`, `cr30`), lidar, GPS (`nmea`), RC link (`crsf`), servos and PWM (`servo`, `pca9685`), I/O expanders and muxes (`pcf8574`, `tca9548a`), motors, encoders |
| `x/vision` | detection (including int8 YOLOX decoding), feature extraction and matching, stereo, visual odometry, transforms; mostly on OpenCV through GoCV |
| `x/knowledge` | a local knowledge engine: chunking, indexing and retrieval over Markdown and Go sources |
| `x/chain`, `x/iter`, `x/workers` | composition of processing stages over typed buffers, iteration and worker helpers |
| `x/marshaller` | encoding and I/O for frames, audio, tensors and storage (protobuf, GoCV, TFLite, V4L2, flash) |
| `x/buffer`, `x/types` | bit buffers; numeric types and conversions |
| `drivers` | larger firmware: the Kendryte K210 KPU (`kpu`, with a model compiler and an emulator), M5Stack UnitV (`unitv`), camera, lidar, a manipulator arm |
| `cmd` | tools and demos: `kernelbench` (times the embedded kernels on a board or the host), `kmodelc` (K210 model compiler), `nnbench`, `qi8bench`, `calibrate`, `camframe`, `display`, `monitor`, `spectrometer`, `cr30`, `elrs-rx` (CRSF receiver firmware), `manipulator`, `audio` |
| `proto`, `types` | protobuf messages for data that crosses a process or device boundary, carried by [dndm](https://github.com/itohio/dndm) |
| `docs` | the documentation: architecture, one note per module and algorithm with status and evidence, tickets |

## Status

From the module notes in `docs/modules/` (`make docs-check` checks them against the code). *Tested*: covered by tests that pin its behaviour; *partial*: some parts tested, some gaps; *unverified*: present, not checked.

| Area | Status | Notes |
|---|---|---|
| Navigation (`x/math/nav`) | tested | strapdown, error-state Kalman filter, calibration and step detection, each with its own tests; zero allocation per sample, TinyGo-checked |
| PID control, simulation algorithms (FLIP liquid, boids, rigid 2D bodies) | tested | |
| Knowledge engine | implemented, tests pass | |
| Vectors and matrices, tensors, primitive kernels, interpolation, DSP core, learning, kinematics, motion and gait, grid maps, bit buffer, marshallers, iterators and workers, CRSF/ELRS, audio I/O | partial, tests pass | |
| Filters, colour science, GPS and geodesy, NMEA, lidar, modulation, line coding and FEC, neural networks, protocol parser | partial, some tests fail | see each module note |
| Graph search and planning | partial, a flaky test | |
| Vision, actuators, type conversion | partial, fail to build in some configurations | vision needs OpenCV; see the module notes |
| Device I/O | partial, some tests | |
| Apps, audio modem CLI, pipeline and chain, store and plugin | partial, no tests | |
| Camera I/O, TFLite, sensors | unverified | |

## Using it

```sh
go get github.com/itohio/EasyRobot@latest
```

```go
import (
	"github.com/itohio/EasyRobot/x/math/nav/mahony"
	"github.com/itohio/EasyRobot/x/math/nav/strapdown"
)
```

Everything EasyRobot needs, `dndm` and `tinygui` included, is required by version in `go.mod`, so `go get` is the whole install: no other checkout is needed. `scripts/check-goget.sh` proves it: it builds a fresh module that does nothing but `go get` a pushed revision, for the host and for TinyGo.

To develop against your own checkouts of EasyRobot, dndm and tinygui, put them in one folder and use a workspace that you do not commit (`go.work` is local to your machine):

```sh
go work init . ../dndm ../tinygui    # from the EasyRobot checkout; each path is the main checkout of that module
```

## Build and test

```sh
go build ./...
go test ./...            # or: make test (adds -race, which needs cgo)
make docs-check          # the docs' module and algorithm notes against the code
make help                # the other targets: protobuf generation, mocks, coverage, the docs, flashing
```

Most packages are pure Go. With `CGO_ENABLED=0`, `go build ./...` builds everything on linux/amd64 except the packages that need native libraries (below); on linux/arm, arm64 and riscv64 only the native-library packages fail (`x/iter/loop_experiments` builds everywhere: its amd64 assembly kernels have Go fallbacks), and windows/amd64 and js/wasm have further gaps (see `docs/architecture/build-targets.md`). The native dependencies, through their modules:

| Needs | Packages |
|---|---|
| OpenCV 4 (`gocv.io/x/gocv`) | most of `x/vision`, `x/marshaller/gocv`, `x/math/tensor/gocv`, `cmd/calibrate`, `cmd/display`, `cmd/spectrometer`, `cmd/cr30`, `drivers/lidar` on the desktop |
| TensorFlow Lite C (`github.com/mattn/go-tflite`, Linux) | `x/marshaller/tflite` |
| V4L2 headers (`github.com/vladimirvivien/go4vl`, Linux) | `x/marshaller/v4l` |
| miniaudio through cgo (`github.com/gen2brain/malgo`) | `x/marshaller/audio`, `cmd/audio` |
| `github.com/tarm/serial` (through `dndm/network/serial`; cgo on darwin) | `cmd/manipulator` |

Without them, those packages are skipped or fail; the rest builds.

## TinyGo

The embedded paths allocate nothing after setup, checked with `tinygo build -print-allocs`. Build tags pick the per-target files (`tinygo`, `rp2040`, `esp32`, `sam && xiao`, `unitv`).

| Target | Board | In the tree | Status |
|---|---|---|---|
| RP2040: `tufty2040` and other boards | Pimoroni Tufty 2040 and other RP2040 boards (Cortex-M0+, no FPU) | `cmd/kernelbench` (IMU, filter, navigation, liquid and flocking kernels), `drivers/lidar`, `cmd/elrs-rx` | `kernelbench` builds for the Tufty 2040 (`tinygo flash`, see its README); the lidar and receiver firmware are not built routinely |
| K210: `unitv` (`drivers/unitv/target/unitv.json`) | M5Stack UnitV (Kendryte K210, RISC-V) | `drivers/unitv`, the KPU device and model compiler | builds and runs on the board (`make unitv`) |
| ESP32 | ESP32 | `cmd/elrs-rx` | only the receiver's platform file; its PWM output is a stub |
| SAMD21: `xiao` | Seeed XIAO | `drivers/manipulator`, `x/devices/xiao`, `cmd/elrs-rx` | not built routinely |

```sh
tinygo build -target=tufty2040 -print-allocs=strapdown ./cmd/kernelbench   # what allocates
tinygo flash -target=tufty2040 ./cmd/kernelbench                      # timings over USB serial
make unitv                                                            # the K210 build
```

## Articles

- [I2S in on an RP2040 with a PCM1802](https://itohi.com/blog/i2s-in-tinygo-rp2040-pcm1802/): taking audio in over PIO I2S in TinyGo (`drivers/i2spass`, `x/devices/i2s`, `x/devices/pcm1802`).
- [I2S out on an RP2040 with a PCM5102A](https://itohi.com/blog/i2s-out-tinygo-rp2040-pcm5102a/): sending audio out over PIO I2S in TinyGo (`drivers/i2sloop`, `x/devices/i2sloop`, `x/devices/pcm5102a`, `x/devices/esp32i2s`).
- [How e-paper works, and how I drive it from TinyGo](https://itohi.com/blog/crowpanel-epaper-tinygo/): driving a 4.2 inch e-paper panel with four greys from TinyGo (`x/devices/epd`).
- [DNDM: named data messaging for robots, in Go](https://itohi.com/blog/dndm-what-and-why/): why a robot's programs should ask for data by name, not by address, and how [dndm](https://github.com/itohio/dndm) adapts named data networking for Go.
- [DNDM wire: one .proto, typed packets, small devices](https://itohi.com/blog/dndm-wire-small-devices/): how one `.proto` gives a host and a TinyGo board the same typed packets, one frame byte by byte, and what it costs on an RP2040 (`drivers/manipulator`, `dndm/edge`).
- [DMA in TinyGo: theory, RP2040, ESP32 and the lofi pedal](https://itohi.com/blog/dma-tinygo-rp2040/): how DMA works, then DMA in TinyGo on the RP2040 and the ESP32 family, and how it moves audio through the pedal.
- [Lofi noise pedal in TinyGo: vinyl noise on an RP2040](https://itohi.com/blog/lofi-noise-pedal/): vinyl hiss, dust, pops and scratches added to a line-level signal, with PIO I2S and DMA on two cores (`drivers/i2sloop`, `x/devices/pcm1802`, `x/devices/pcm5102a`).
- [An ESP32-S3 camera in TinyGo: OV3660, PSRAM, USB frames](https://itohi.com/blog/esp32-s3-camera-tinygo/): Camera, PSRAM and USB webcam drivers for XIAO ESP32-S3 Sense, in TinyGo without ESP-IDF.
- [A K210 camera in TinyGo: capture, serial frames, a web page](https://itohi.com/blog/unitv-k210-camera-tinygo/): A K210 (M5Stack UnitV) camera in TinyGo: capture, CRC-checked serial frames, one HTML viewer page.

## Documentation

`docs/index.md` is the entry point: architecture notes, a note per module and algorithm with its status, tests and evidence, and the tickets. It is plain Markdown with wiki links; `make docs` regenerates its tables from the notes' front matter.

## License

See [LICENSE](LICENSE).
