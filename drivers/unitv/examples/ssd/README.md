# ssd — SSD-MobileNetV1 on the UnitV's KPU

Runs TensorFlow's quantised SSD-MobileNetV1 COCO detector (uint8, trained at
300×300) at 256×256 on the K210: the convolutions on the KPU, the small
layers, the logistic and the box decoding (`x/vision/detect/ssd`) on the
CPU. The program runs on a test image linked into it and reports, on UARTHS
(USB serial, 115200 baud), the hash of every segment's output, the time per
stage, the detections and the heap figures. Its camera mode (below) runs the
same detector on the camera's frames and sends one record per frame.

## How the model gets on the board

The board cannot load the TFLite file and compile it: file plus kmodels
exceed the K210's 6 MiB. The host compiles, and the board runs one file in
place (`x/devices/k210/kpu/kgraph`):

1. `-gen` loads the detection model (`tfl.LoadDetection`), re-derives it for
   256×256 on its trained sampling grid (`compile.ResizeAligned`), compiles
   the KPU segments (`compile.Schedule`, then `compile.CompileWith` with `Chain` and `Widen`), takes the trained anchors of the
   cells that remain (`ssd.CropAnchors`) and writes `model.kgraph`.
2. `data_unitv.c`, written by the same step, links `model.kgraph` and the
   test input into the program's read-only data with `.incbin`, the model
   after `.balign 128`: the KPU fetches weights from 128-byte-aligned
   addresses, and the K210 loads the whole image into RAM, so the file is in
   memory once and is never copied.
3. On the board `kgraph.Parse` checks the address and a CRC-32 over the
   file, `kgraph.NewBackend(file, kpu.New)` builds one KPU runner per
   segment over one shared upload buffer and one shared output buffer, and
   `qnet.NewRunner` runs the graph.

## Build and run, from a fresh clone

You need Go (the version in `go.mod`), TinyGo 0.43.0 (the images below were
built with it) and, for the board, a UnitV and the K210 flasher `ktool.py`
(`KTOOL` in the Makefile). The model, the test image and the generated
files are not in the repository (`.gitignore`; the model file alone is
4.4 MB), so the first three steps make them. Run everything from the
repository root.

**1. The model.** TensorFlow's SSD-MobileNetV1 COCO starter model (Apache-2.0),
uint8, trained at 300×300:

```sh
curl -LO https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
unzip coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip detect.tflite labelmap.txt
```

Check what you got (`md5sum` on Linux, `md5 -r` on macOS):

| File | Size | MD5 | SHA-256 |
|---|---|---|---|
| the zip | | `3764f289165250252d2323d718c04d83` | `a809cd290b4d6a2e8a9d5dad076e0bd695b8091974e0eed1052b480b2f21b6dc` |
| `detect.tflite` | 4,183,312 B | `efbf596715eec74b5d5cea0e9dff573b` | `e4b118e5e4531945de2e659742c7c590f7536f8d0ed26d135abcfe83b4779d13` |

Keep both files anywhere (a directory outside the clone is tidy); `labelmap.txt`
names the classes (see "Class names" below).

**2. The picture linked into the image.** `-image` takes a raw 256×256×3
uint8 RGB file: 196,608 bytes, no header, row by row, R G B per pixel. Any
picture will do; this stretches it to the square, as the camera's sensor does
(Pillow):

```sh
python3 -c 'import sys; from PIL import Image; open("image256.u8","wb").write(Image.open(sys.argv[1]).convert("RGB").resize((256,256), Image.BILINEAR).tobytes())' picture.jpg
```

The still-image detection is the detector's answer to this picture, so a
different picture gives different boxes (and a different image file: the
picture is linked into it). The figures below are for the author's picture,
a 1600×1200 photograph stretched with the command above; it has one
detection, class 71 (`tv`). The camera mode ignores the picture.

**3. Generate, check on the host, build.**

```sh
# model.kgraph, input.i8, data_unitv.c, written next to this README
go run ./drivers/unitv/examples/ssd -gen -model detect.tflite -image image256.u8
# the reference: the same program on the emulated KPU (about 1.5 s a frame)
go run ./drivers/unitv/examples/ssd -runs 3
# the still-image board image (build/unitv-ssd.bin)
make unitv UNITV_PROG=ssd
# the camera board image (build/unitv-ssd-camera.bin): the same program with the camera mode set
make unitv UNITV_PROG=ssd SSD_MODE=camera
```

`-gen` writes the model the fast image runs: `gen.go` re-derives it for
256×256, compiles the KPU segments **chained** (a convolution's output stays
on the KPU for the next one) and **widened** (maps smaller than 4×4 are
padded up so the KPU computes them correctly; `compile.CompileWith` with
`Chain` and `Widen`). On the author's machine (macOS arm64, Go 1.27.2)
`model.kgraph` is 4,398,692 B with MD5 `112bd2b70188d39581c025b2516b8d7e`; it
does not depend on the picture. `data_unitv.c` names `model.kgraph` and
`input.i8` by absolute path, so run `-gen` again if you move the clone.

What you should see:

- `-runs 3` ends with `ssd: det anchor 1266 class 71 score 0.7656 0.1625 0.0505 0.9612 0.9287` (the author's picture; the same line comes from the board).
- With the author's picture and TinyGo 0.43.0 the images are: still-image 4,843,312 B flash, MD5 `f678ec0ed1ef8a39a57877168c35af37`; camera 4,877,168 B flash, MD5 `e145f7d52de37d03c56f7712b096b231`. The same inputs give the same file; a different picture changes it.
- A plain `make unitv UNITV_PROG=ssd` builds the still-image mode; `SSD_MODE=camera` builds the camera mode (it passes `-ldflags "-X main.mode=camera"` to `tinygo build`) into its own file, so the two images do not replace each other.

**4. Flash and read the board.** Flash the camera image (it asks first;
macOS port names look like `/dev/cu.usbserial-…`):

```sh
make flash-unitv UNITV_PROG=ssd SSD_MODE=camera UNITV_PORT=/dev/cu.usbserial-XXXX
```

It builds the image if needed and runs `ktool.py -p … -B kd233 -b 115200 -a 0
build/unitv-ssd-camera.bin`; without `SSD_MODE` it flashes the still-image
build. The board talks on the USB serial port at 115200 baud.
Still-image mode runs the linked picture for ever: the `ssd: seg …` lines
(one per segment) come with the first frame and again every eighth frame, so
a monitor can attach at any time; every frame prints `ssd: frame N total_us
85771 …` (about 86 ms a frame on the UnitV) and the `ssd: det …` line. Camera mode prints `ssd: cam start mode
camera …`, a frame line every 50 frames (`loop_us` about 89,300) and sends a
detection record between the text, about 10.9 frames a second with the log
and the record; its lines and the record are described in "Camera mode".

**If `make unitv UNITV_PROG=ssd` stops with `unitv: drivers/unitv/examples/ssd/model.kgraph is missing: generate it first (…)`**
(or `input.i8`, or `data_unitv.c`), the generated files of step 3 are
missing; `make` checks the three before it builds (the linker alone only says
`linker could not find symbol ssd_model`).

Run the `-gen` command of step 3 (it needs `detect.tflite` and `image256.u8`
from steps 1 and 2) and build again.

TinyGo does not see the files `data_unitv.c` links, so a rebuild after a new
model or picture used to give the old image byte for byte. `-gen` therefore
writes the SHA-256 of `model.kgraph` and `input.i8` into `data_unitv.c` as
assembler comments: new contents change the program's assembly, and `make`
gives the new image. If you replace `model.kgraph` or `input.i8` by hand
instead, `make` stops (`go run ./drivers/unitv/examples/ssd -check` is the
test it runs, about a second): run `-gen` again. The same goes for a clone
moved to another directory.

`tinygo build … -ldflags "-X main.mode=dump"` also prints the first frame's
tensors as hex (about 1 MB, 100 s at 115200 baud), each as it is produced,
for comparing the board's values with the host's.

## The camera's frame as the input (`input.go`)

The camera device's `sensor.RGB888Planar` capture is the DVP's AI output: the sensor scales the picture to the size
asked for and the DVP writes three planes, R then G then B, which `prepPlanar` interleaves into the detector's
256×256×3 int8 input (the uint8 pixel − 128; the model's input quantisation is scale 1/128, zero point 0, so
a pixel of 128 is the model's 0). The camera is asked for 256 pixels across and 256 rows (the sensor stretches the
4:3 picture to the square) or fewer rows (a letterbox: the picture at the top, the rest filled with `padPixel` = 128, mid-grey, so no edge appears where the bars meet the picture). It reads the
planes four bytes at a time from a 4-byte aligned buffer and allocates nothing. The detector itself still takes
the input as it did; the program that wires the camera to it is not part of this file.

## Camera mode: the loop that never restarts, one detection record per frame

`-ldflags "-X main.mode=camera"` runs the detector on the camera's frames for ever instead of on the linked test
image (`camera_unitv.go`, `camloop.go`). The camera is opened first, with its buffers, on an empty heap, before the
model is parsed. Each frame is captured (the DVP's planar output at 256×256), turned into the detector's input
(`prepPlanar`), run through the committed detector (`detector.frame`, score threshold 0.5), logged and sent:

```
ssd: cam start mode camera capture overlap rows 256 warmup 12 threshold_x1000 500 heap_inuse … heap_sys …
ssd: cam 17 capture_us … prepare_us … detect_us … loop_us … dets 1 heap_inuse …   (frames 1, 51, 101, …)
ssd: cam det 17 class 71 score 0.7656 0.1625 0.0505 0.9612 0.9287      (one per detection of a logged frame, fractions of the input)
ssd: cam error <text>                                                    (a capture failed: logged, the loop goes on)
ssd: cam summary frames 100 errors 0 wall_ms … fps_x100 …               (every 100 frames, logging included)
```

and, for every frame, between the text, the **detection record** of `x/devices/camera/frame` (`"ERID"`, 36 bytes and 12
per detection, no image): the frame's number, the boxes in pixels of the 256×256 input (rounded; a box may leave the
image), the score in Q0.16, the class id, the stage times (capture, prepare, detect and what the previous frame's log and
record took to write) and the label set `1`. `stream.Writer.SendRecord` writes it. The record carries the figures of the
frame line, so the frame line is written only every `camRecordLogEvery` = 50 frames: a text line costs about 8 ms of the
polled 115200 baud UART, and the camera hands over a frame every 32.8 ms, so extra bytes on the link would cost a whole
camera period.

**Class names.** The model's class ids are the COCO category ids 1..90 less one (`labelmap.txt` of the model's archive,
line `c`+1 names class `c`; ten ids have no name): `71` is `tv`, `81` is `refrigerator`. YOLOX's ids are the 80
COCO names in order, so the two tables differ from `person` on. The record's `labels` header word says which table its
ids index (0: the 80, as in every record before; 1: this one); the viewer page holds both.

**Capture modes.** By default the camera captures the next frame while the detector runs on the last one
(`overlap.go`, `x/devices/camera` `Overlapped`): two frame buffers, one the camera fills and one the loop holds,
swapped at every frame. The K210 DVP's frame start interrupt starts the conversion, so the frame is written without the
CPU; the loop's capture stage is the collect and re-arm, a few µs. `-ldflags "-X main.capture=blocking"` is the loop of
the first camera slice: `Capture` waits for each frame (about 43 ms), with one frame buffer. Measured on the UnitV
(records on, no detections), before the heads read the backbone in place (below): loop (capture + prepare + detect)
151.7 ms overlapped against 194.7 ms blocking, and about 154 ms against 197 ms a frame with the log and record, i.e. 6.5
fps against 5.1. With the heads reading in place the overlapped loop is 114.6 ms (8.54 frames/s with the log and record,
658 records, none lost). The overlapped mode needs one more frame buffer, 196,616 bytes: 1,329,504 bytes of the heap are in
use at the loop. The frame
the detector sees was started after the previous frame was collected, so it is 100–200 ms old.

`loop_us` is capture + prepare + detect; the text and the record are written after it, at 115200 baud, and are in
`wall_ms`. A capture error is logged and the next capture follows; an error of the preparation, of the detector or of
writing the record ends the loop (the program prints it and starts again). The loop takes the camera, the detector and
the record sink as interfaces (`frameSource`, `boxDetector`, `recordSink`), so `camloop_test.go` and
`camrecord_test.go` run it on the host with fakes.

**Viewer:** open `../yolo/web/index.html` in Chrome or Edge, "Connect board" (115200). A stream without images shows
each record on its own: the boxes and class names on a plain 256×256 background, the stage times, "boxes only".

`-X main.mode=camlow` is the same loop, records included, at score threshold 0.25: for a scene in which the model is
unsure, so that frames carry detections.

`-X main.mode=camdump` is the camera loop at score threshold 0.25, without records, that also sends the captured
planes of frames 3, 20 and 40 (frame v1, `RGB888Planar`, the frame's number as its timestamp) after their log lines, for
checking the board's detections against a host run of the same detector on the same pictures.

## Output

```
ssd: boot model_addr … model_addr_mod128 0 model_bytes 4401508 input_bytes 196608 heap_sys … heap_inuse …
ssd: parse ok ms 87
ssd: setup layers 68 segments 37 kpu 19 anchors 1284 arena 275983 upload 196608 output 69888 input_fnv … setup_ms 100 heap_inuse … total_alloc … mallocs …
ssd: seg 1 layers 24+1 kpu conv2d bytes 3072 us 1810 fnv …        (one per segment; fnv on frame 1)
ssd: seg 0 layers 0+24 kpu conv2d bytes 98304 us 1201217 kept      (output stays in KPU memory: no fnv)
ssd: frame 2 total_us 147825 convert_us 32579 upload_us 13681 kpu_us 43183 readback_us 7602 cpu_conv_us 37003 tail_us 10176 decode_us 3555 dets 1 heap_inuse … total_alloc … mallocs …
ssd: det anchor 1266 class 71 score 0.7656 0.1625 0.0505 0.9612 0.9287
```

- `seg`: a KPU segment (`kpu`, several layers as one kmodel) or one CPU
  layer, with its output size and time.
- `frame`: `convert` is the int8 NHWC ↔ uint8 CHW conversion around every
  KPU segment that uploads or reads back, `upload` and `readback` the copies
  into and out of KPU memory, `kpu` the KPU's own time, `cpu_conv` the convolutions left to the
  CPU (maps smaller than 4×4), `tail` the concatenations and the logistic,
  `decode` boxes and NMS. `total_alloc` and `mallocs` stay constant: a frame
  allocates nothing.
- `det`: anchor index, class (0-based, without the background), score, box
  corners x0 y0 x1 y1 as fractions of the input.

## The heads read the backbone in place

The backbone's three feature maps (layers 23, 28 and 30: 16×16×384, 8×8×768
and 4×4×384) are each read by the next backbone layer and by two SSD head
convolutions. Compiled one segment per layer chain, every reader uploaded its
input again from main memory and the tensor was read back first (the
conversions both ways too). `compile.Schedule` runs the heads right after the
feature map they read, `compile.CompileChained` leaves the map in KPU memory
(`kept`: the segment's kmodel has no output) and the three readers start from
it (`kmodel.FlagResidentIn`: nothing uploaded). Of the 10 KPU segments, 3
keep their output and 9 read a resident input: the only upload left is the
196,608-byte picture. Per frame that is 460,800 bytes less uploaded (of
657,408), 153,600 bytes less read back and 614,400 bytes less converted. The model file is 128 bytes larger; the output buffer shrinks from
98,304 to 69,888 bytes. The tensors are the same: on the board, the other 37
segments' hashes on the test image and on two camera pictures are equal with
and without the change.

## The extra layers on 2×2 and 1×1 maps run widened

The detector's last extra layers and their heads (11 convolutions, 1.56 M
MACs) work on maps of 4×4 and smaller: the conv from 4×4 to 2×2, the heads
and the reduce convs on 2×2 and 1×1, and two padded stride-2 convs. They ran
on the CPU, 37 ms a frame, because a KPU layer whose input is smaller than
4×4 gives wrong values on the UnitV (measured: with the rule off, 1×1 convs
on 2×2 and 1×1 inputs and the padded conv from 2×2 differ from the Go model in
most values and the detector reports boxes that are not there; the conv from
4×4 to 2×2 is bit-equal). `compile.Options.Widen` runs such a layer on its
input grown to 4×4: the pixels at the top left, the rest the layer's
pad_value, the output cropped. On the board every one of those segments, run
on the board's own inputs, is bit-equal to the Go model (the still image and
two camera pictures). Ten of the 11 convolutions move to the KPU. The last
extra layer (a stride-2 conv on a 1×1 map with a `Pad(0,2,0,2)`, 1.0 ms) does
not lower and stays on the CPU.

| | after the heads read in place | widened tail |
|---|---|---|
| frame | 112.12 ms, 8.9 frames/s | **85.77 ms, 11.7 frames/s** (382 frames, 85.74–85.79) |
| convert / upload / KPU / read-back | 12.34 / 2.21 / 43.18 / 3.65 ms | 13.84 / 4.69 / 45.35 / 7.12 ms |
| CPU convolutions | 36.98 ms | 1.00 ms |
| camera loop (overlapped, with log and record) | 114.57 ms, 8.54 frames/s | **89.93 ms, 10.83 frames/s** (834 records, none lost) |
| heap in use in the camera loop | 1,329,504 B | 1,336,896 B |

The model file is 4,398,692 B, 19 KPU segments of 37. The detection on the
test image is the same, `class 71 score 0.7656 box 0.1625 0.0505 0.9612
0.9287`; on the host emulator the boxes are 5,136 of 5,136 equal to the CPU
tail's and the scores 116,843 of 116,844.

## Measured on the UnitV (TinyGo 0.43, `-opt=2`, CPU 390 MHz)

Heads reading in place (the image is 4,844,629 B; 309 frames, none varying
by more than 0.05 ms):

| | before | after |
|---|---|---|
| frame | 147.44 ms, 6.8 frames/s | **112.12 ms, 8.9 frames/s** |
| convert | 32.21 ms | 12.34 ms |
| upload | 13.68 ms | 2.21 ms |
| KPU | 43.18 ms | 43.18 ms |
| read-back | 7.60 ms | 3.65 ms |
| CPU convolutions / concatenations and logistic / decode | 36.98 / 10.17 / 3.55 ms | same |
| heap after setup | 759,104 B | 732,704 B |

Before the change (the numbers of the first measurement, kept for the
per-stage detail):

| | |
|---|---|
| image | 4,838,320 B (model 4,401,508, test input 196,608, program 240,204) |
| model address | `0x8003a780`, a multiple of 128 |
| `Parse` (CRC-32 over the file) | 87 ms |
| heap after setup | 759,008 B in use of 1,425,249 B |
| frame | **147.9 ms, 6.8 frames/s** (217 frames: 147.8–147.9 ms) |
| convert / upload / KPU / read-back | 32.6 / 13.7 / 43.2 / 7.6 ms |
| CPU convolutions / concatenations and logistic / decode | 37.0 / 10.2 / 3.6 ms |

Against the Go model of the KPU on the same input: the first seven KPU
layers are bit-equal; the eighth (a 1×1 convolution, 96 channels at 64×64)
is one step lower on 11 of 393,216 values, and the layers after it inherit
that: the first segment's output (24 KPU layers) is equal on 89.5 % of its
values and at most 4 steps off. Every other segment, run on the board's own
inputs, is bit-equal to the model. The detections on the test image are the
host's to four decimals.
