---
type: architecture
status: active
tags: [easyrobot, architecture, solid]
evidence: "SOLID audit rows S-/R- from the ER-SOLID-RANK-2 report and the ER-SOLID-RESPLIT-1 report (both kept outside the repo); rulings of 2026-12-28"
---
# SOLID baseline: rows closed on purpose

The SOLID audit numbers its findings `S-nnn` (and `R-nnn` for the repeated-pattern ones). A finding that the code is better left as it is stays a finding until a reason is on record, so the next audit re-opens it. This note is that record: each row below is **closed**, with the one-line reason it was closed for. Overview of the layers: [[overview]].

**Count (as of origin/main f7971664, 106 open: ours 81, owner's 8, C 17):** closed by this note 40 (27 accepted by design, 9 kept by V7, 4 closed by documentation) → open **66** = ours **41** (81 − 40), owner's **8** (S-009, S-019, S-041, S-059, S-065, S-121, R-031 and S-048), C **17**. Rows fixed in code by tickets are not in this note; each ticket's report has them. The arithmetic is the audit's count minus the rows below; later landings only lower "ours".

Two kinds of closure:

- **Accepted by design:** the owner's rules already decide it, or the cost of changing is above the value; the reason is the design choice. Re-open only with a measurement or a second user.
- **Kept by V7:** the only fix changes a method set of one of the interfaces the owner said must not be deleted (V7: `devices.I2C`, `vec/types.Vector`, `mat/types.Matrix`, `tensor/types.Tensor`, `chain.Streamer`, kinematics `Model`, `devices.Spectrometer`). Narrow interfaces are added beside them instead (additive).

## Kept by V7 (9)

| row | where | reason |
|---|---|---|
| S-036 | `x/math/vec/vec2d.go` | 2D/3D/4D panic on unsupported vector operations, which `vec/types` documents; fixing it means slimming `vecTypes.Vector` (V7). |
| S-038 | `x/math/vec/vec.go` | The slice `Vector` carries Axis/Theta/Slerp/... because every `Vector` implementer must; removing them changes the kept interface. |
| S-040 | `x/math/vec/vec.go` | The signatures belong to the kept interface and the type assertions are on a hot path with no measured win. |
| S-043 | `x/math/vec/types/types.go` | The four sub-interfaces stay, as the narrow interfaces `Vector`'s users may take; 2D/3D keep carrying `Orientation` (follows S-036 and S-041). |
| S-051 | `x/math/mat/mat2x2.go` | `CopyFrom` stays a documented no-op on value-type matrices (a value receiver cannot mutate its receiver, `x/math/mat/SPEC.md`); no signature could honour it. |
| S-052 | `x/math/mat/mat4x4.go` | Factorization stays in `matTypes.Matrix`, documented in `x/math/mat/types/types.go`; splitting it out is S-059's V7 interface. |
| S-056 | `x/math/mat/mat_access.go` | Narrowing the parameter types rewrites the kept `Matrix` interface; the `View()` concretisation stays as documented. |
| S-060 | `x/math/mat/types/types.go` | Rotations and Factorization stay in `Matrix`; the sub-interfaces already exist and nothing outside the types package names them (follows S-059). |
| S-067 | `x/math/tensor/types/math.go` | The seven alias methods stay in `tensor/types.Tensor` (V7); they are to be marked `Deprecated:` in their comments, not deleted. |

## Accepted by design (27)

| row | where | reason |
|---|---|---|
| R-001 | `x/types/st/cast_matvec.go` | Keep the per-dtype ladder (with S-085): deliberate for TinyGo size and speed; a table lookup is worth it only if a quiet-slot benchmark says so. |
| R-002 | `x/types/st/cast_generic.go` | Same ladder, same reason as S-085. |
| R-004 | `x/types/st/cast_strided_generic.go` | Same ladder, same reason as S-085. |
| R-010 | `x/types/value.go` | Closed with S-085; the real change is S-086's collapse of the real-to-real arms, a quiet-slot benchmark ticket. |
| R-019 | `x/types/elem_copy.go` | Per-element dtype dispatch is the hot-path design; not changing it (S-085). |
| R-020 | `x/types/elem_copy.go` | Same as R-019 (S-085). |
| S-021 | `x/devices/pwm.go` | Leave `PWM`/`PWMDevice`: low value to change. |
| S-023 | `x/devices/raspberrypi.go` | Build tags already keep the Linux/RPi/Windows files out of other builds; moving the package rewrites 12 importers and 28 test importers for no behaviour change. |
| S-028 | `x/devices/ssd1306/ssd1306.go` | Wontfix until tinygui grows a Layout accessor: the fix is in another repo, and the pixel probe works today. |
| S-029 | `x/devices/ssd1306/ssd1306.go` | No 128x32, flip or contrast until a 128x32 panel exists: nothing is built ahead of an ask (board-gated feature, not an API decision). |
| S-062 | `types/math/vectors.pb.go` | The generated `init()` is protobuf's; the proto types ship in `drivers/manipulator` on purpose, and their image-size cost is a TinyGo measurement nobody has asked for. |
| S-066 | `x/math/tensor/types/tensor.go` | Consumers adopt the category interfaces when their package is next touched; no dedicated sweep (follows S-065's answer: keep and add). |
| S-070 | `x/math/tensor/types/dtype.go` | The dtype enum and its allocator pools are one concern, and 31 packages import the path; the package doc says so. |
| S-072 | `x/math/tensor/types/dtype.go` | Dtype switches are by design (with S-085): a table would slow `MakeTensorData` on the pooled path and gains nothing measured. |
| S-074 | `x/math/tensor/tensor.go` | The tensor facade is the default-backend entry point; injecting a backend adds API without a second backend. |
| S-075 | `x/math/tensor/tensor.go` | Same as S-074: `NewShared` stays bound to eager. |
| S-077 | `x/math/tensor/tensor.go` | Xavier* stay in `tensor` (users: `nn/layers/dense.go`, `nn/types/parameter.go`); moving them gains no layering. |
| S-078 | `x/math/tensor/gocv/stubs_elementwise.go` | gocv tensors are image carriers and the panicking stubs are documented; implementing 93 element-wise methods through cv.* is a feature nobody asked for, and narrowing `Tensor` is V7. |
| S-081 | `x/math/tensor/gocv/tensor.go` | Two dtypes and hot accessors: leave. |
| S-085 | `x/types/value.go` | One dtype table for about 89 switches is a hot-path and TinyGo choice, and the benchmarks are the proof; closes R-001, R-002, R-004, R-010, R-019, R-020 and S-072 with it. |
| S-095 | `x/marshaller/types/types.go` | The single package is already four files by concern; a subpackage split rewrites the import path of 22 importers for readability only. |
| S-099 | `x/marshaller/types/types.go` | `Releaser` is the optional-capability idiom asserted at dozens of sites; deleting it only multiplies local interface copies. |
| S-107 | `x/math/nav/eskf/eskf.go` | No second user for an eskf Correct/Inject extension; add it when one exists. |
| S-108 | `x/math/nav/eskf/eskf.go` | `eskf.Prior(*calib.Fit, ...)`: calib produces that type and the dependency is one way. |
| S-112 | `x/math/nav/zupt/rest.go` | Rest criteria stay inline: a pluggable detector is an indirect call on a per-sample path with no second user. |
| S-135 | `x/math/dsp/generators_trig.go` | Keep the per-generator loops: a shared helper puts an indirect call on every sample. |
| S-138 | `x/math/primitive/qi8/int8.go` | `qi8.Pool` stays: fp32, c64, qi16 and qi expose the same Pool pattern, and deleting only qi8's would break it (it has six in-repo users). |

## Closed by documentation (4)

The code stays as it is; the behaviour is written down where the code is.

| row | where | what the doc now says |
|---|---|---|
| S-044 | `x/math/vec/types/types.go` | `Quaternion` is the XYZW-ordered `Vector` with no method of its own; making it distinct needs a quaternion-only method that does not exist. |
| S-137 | `x/math/primitive/qi8/pie_cgo_esp32s3.go` | The ESP32-S3 PIE coprocessor is enabled in the package's `init`; moving it changes import-time hardware behaviour and needs a board slot. |
| S-006 | `x/buffer/ring_buffer.go` | `Ring` is locked on purpose, safe across goroutines and cores; an unlocked variant waits for a measurement on RP2040. |
| S-008 | `x/buffer/pool.go` | `Pool` panics at the first Get or Put when `Tiers` is invalid, a programmer error found at first use; `Reconfigure` returns the error. |

## Not in this note

The seven rows only the owner decides (S-009, S-019, S-041, S-059, S-065, S-121, R-031), S-048 (also an owner question), the 17 C rows, and every row fixed in code stay as the audit has them.
