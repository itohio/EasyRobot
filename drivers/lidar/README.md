# drivers/lidar

**This command does not compile today, and it is left that way on purpose.** It has not compiled since commit `20e28caf` ("chore: refactor to use cobra", 2025-11-21). Owner's decision (2026-12-17): leave it until the lidar work on the RP2040.

Why, as far as it was checked:

- **Host build** (`main.go`, tags `!rp2040 && cgo`): it imports `x/marshaller/destination`, whose display window needs GoCV and OpenCV. On a machine without OpenCV, `go build ./drivers/lidar` stops with `Package opencv4 was not found in the pkg-config search path` (checked 2026-12-17). Splitting the window out of `destination` is a separate, unscheduled job; moving the package to `x/marshaller/destination` did not change this.
- **RP2040 build** (`main_rp2040.go` with `main_ld06.go` or `main_xwpftb.go`): `docs/modules/lidar.md:58-59` records that `targetPoints` and `maxPoints` are declared twice in those tag sets, and that TinyGo would also pull in the `linux || windows` files. That record is from a go/types probe of 2026-11-09; it was not re-run for this note.

The layer check (`internal/layercheck`) skips this directory for the same reason, with the same comment.
