---
type: algorithm
status: tested
tags: [easyrobot, grid, raycast, game, tinygo]
workstream:
module: "[[grid-maps]]"
summary: "exact grid traversal (Amanatides–Woo DDA), first-hit Cast with side and face coordinate, fish-eye-free 2.5D columns; no alloc"
source: [x/math/grid/dda.go, x/math/grid/columns.go]
tests: [x/math/grid/dda_test.go, x/math/grid/columns_test.go]
test_result: pass
complete: yes
correct: yes
evidence: "go test -race ./x/math/grid pass (9 DDA/Cast/column tests, 2026-11-13): the cells visited equal a float64 slab test over every cell for 20,000 random rays (≥ 15,000 tested, near-corner rays skipped) and 21 hard cases; red first against the missing API (ER-SIMALGO-logs/dda-fail-before.txt, columns-fail-before.txt); columns in a hand-built room are exactly the perpendicular distances 1.5 and 3.5, and equal Cast's distance × cos everywhere; 17 mutants all fail (dda-mutants.txt, columns-mutants.txt); 0 mallocs in 10,000 casts and in 100 frames of 320 columns; host 73–104 ns per cast incl. cos/sin, 21.6–45.7 µs per 320-column frame (busy host); tinygo 0.43 tufty2040 builds, no allocation in x/math/grid (dda-, columns-tinygo-tufty2040.txt)"
---
# Grid DDA traversal and ray cast

**What it does:** walks the cells a ray crosses in an occupancy grid, in order and each exactly once (Amanatides–Woo DDA), and finds the first occupied cell with the ray parameter, the side crossed and where on the face it hit. On top of that, a camera casts one ray per screen column and returns fish-eye-free distances and wall heights for a 2.5D view, with the face coordinate as a texture coordinate. For games and demos on the badge (ER-066), beside the lidar-style `RayCast` in [[grid-raycast]], which marches in half-cell steps.

**Where:** `x/math/grid/dda.go` — `Side` (:9-15), `DDA`, `NewDDA` (:27-45), `axis` (:50-62), `floor` (:64-70), `cornerTol`, `Next` (:72-102), `Hit` (:104-111), `Cast` (:113-142). `x/math/grid/columns.go` — `Camera`, `NewCamera` (:12-24), `Columns` (:26-43), `MaxColumnHeight`, `ColumnHeight` (:45-63).

**Inputs → outputs:** coordinates in cells, x along columns and y along rows, so cell (col, row) is [col, col+1) × [row, row+1) and the grid is `m[row][col]` (`mat.Matrix`).
- `NewDDA(x, y, dx, dy)`; then `Next()` repeatedly. `Col`, `Row` is the current cell, `T` the ray parameter where the ray entered it, and `Side` what it crossed: `SideStart`, `SideX` (a line x = const, a west or east face) or `SideY`.
- `Cast(m, x, y, dx, dy, occupied, maxT) (Hit, bool)`: the first cell with value > `occupied` and entry T ≤ `maxT`. `Hit.U` is the hit point's position along the face, 0…1.
  - It returns false when the ray leaves the grid or reaches `maxT` first, starts outside the grid, or has no direction.
  - A ray starting inside an occupied cell hits it at T = 0 with `SideStart`.
  - With a unit direction T is the distance in cells. The direction need not be unit: T is then in units of its length, which `Columns` uses.
- `NewCamera(x, y, angle, fov) Camera`: a unit view direction at the angle and the camera plane perpendicular to it, length tan(fov/2), pointing to the left of the view in a grid drawn with rows going down.
- `Columns(m, cam, occupied, maxT, hits)`: one ray per element of `hits`, column i through the plane at (2i+1)/n − 1 (column 0 at the left). A column with no hit gets T = +Inf and Col, Row = −1.
- `ColumnHeight(screenH, t)`: screenH/t truncated; 0 for a miss; at most `MaxColumnHeight` (2¹⁶) at or next to the camera.

**Method:** per axis the step (±1), the t of the first grid line and the t between lines (1/|d|); `Next` crosses whichever line comes first.
- The start cell is the one the ray goes into, so a start on a grid line heading back across it begins in the far cell and no cell is visited over zero length.
- When the next vertical and horizontal crossings are within 1e-5·t of each other the ray is going through a corner. It steps diagonally and does not visit the two cells it only touches at that point.
  - The tolerance absorbs the rounding the summed t values gather: a slope-3 ray from a grid point reaches its corner at t = 3 with the y sum a few ulps off.
  - So at most a 1e-5-cell sliver of a cell can be skipped.
  - The corner step reports `SideX`.
- No allocation: everything is in the `DDA` value; no square root, one divide per axis at the start.
- **Fish-eye:** a column's ray direction is Dir + camX·Plane, not normalised. The hit point's component along Dir is then T·(Dir·Dir + camX·Plane·Dir) = T, so T is already the perpendicular distance to the camera plane. A flat wall gets a constant height, with no cosine and no square root per column.

**Limits:** cell units only (no world origin or resolution; scale before calling). Float32, so a ray more than about 10⁵ cells long loses the 1e-5 resolution. Walls are one cell high; no textures, floors or sprites (the renderer stays in the demo).

## Completeness review

- Complete: yes for ER-066: traversal, cast, fish-eye-corrected columns against a hand-built room, 0 allocations, benchmarks, tufty2040 build.
- Tested (`dda_test.go`):
  - `TestDDAVisitsExactlyTheCrossedCells`: the brute-force answer is a float64 slab test against every cell of a 32×32 grid (positive-length crossing, half-open cells, ordered by entry). It must equal the DDA's sequence:
    - for 21 hard cases: axis-parallel both ways, on a grid line, through corners exactly, from grid points (including slope 3), and starting on a line heading back across it;
    - for 20,000 random rays, of which at least 15,000 are tested. Rays passing within 1e-3 of a corner without hitting it are skipped, since float32 may order those two crossings either way.
  - `TestDDASides`: entry T and side for a slope-1/2 ray, the diagonal corner step, and negative coordinates (floor, not truncation).
  - `TestCast`, in a 10×10 room with a pillar:
    - the pillar and a wall with exact T, side, value and U;
    - five angled rays at T = 3.5/cos θ with their U;
    - `maxT` short of the wall, and exactly at it;
    - an open grid, a start inside the pillar, a start outside, a zero direction;
    - the threshold: strictly above.
  - `TestCastDoesNotAllocate`: raw `MemStats.Mallocs` delta 0 over 10,000 casts.
- Tested (`columns_test.go`):
  - `TestNewCamera`: direction and plane for east with 90° and for +y with 60°.
  - `TestColumnsAreFishEyeCorrected` (acceptance): a viewer at (5.5, 5.5) looking east with a 90° view, 8 columns.
    - The two middle columns see the pillar's face x = 7 at exactly 1.5, the others the east wall at exactly 3.5, so the flat wall is flat.
    - Heights on a 240-pixel screen are 160 and 68; column 0 is north (the left).
  - `TestColumnsMatchCastTimesCosine`: for four viewers and view angles, 64 columns each: every column's cell is Cast's along the same ray, and its T is Cast's distance × the cosine to the view direction, within 1e-4.
  - `TestColumnsMissAndHeightLimits`: misses within `maxT` are marked and have height 0; heights at T 0 and 1e-9 clamp to `MaxColumnHeight`.
  - `TestColumnsDoNotAllocate`: raw mallocs 0 over 100 frames of 320 columns.
  - Run: `go test -race -count=1 ./x/math/grid/` pass, 2026-11-13.
- Correct: yes on these properties.
  - 10 mutants of the DDA and Cast each fail a test (`ER-SIMALGO-logs/dda-mutants.txt`): start cell not moved back, corner stepping one axis, no corner tolerance, corner side, truncating floor, start cell unchecked, U from the wrong axis, `maxT` exclusive, `≥` threshold, first line one cell late.
  - 7 mutants of the columns each fail a test (`columns-mutants.txt`): unit rays (fish-eye back), plane to the right, columns at pixel edges, misses unmarked, no height cap, miss height at the cap, tan(fov) for tan(fov/2).
- Speed: Apple M5, busy shared machine.
  - Host `BenchmarkCast` 73–104 ns per cast across the room, including a float64 cos/sin per ray.
  - Host `BenchmarkColumns320` 21.6–45.7 µs per frame of 320 columns.
  - TinyGo 0.43 `-target=tufty2040`: builds, and `-print-allocs=math/grid` reports nothing, for 320 casts per frame (private build notes) and for `Columns` (`raytufty2`, 82,540 B flash).
  - RP2040 time not measured.

## TODOs

- [ ] Frame time on the Tufty 2040 for 320 columns (`raytufty2` prints it) — x/math/grid/columns.go:33 #p3

## Links

- Module: [[grid-maps]] · Related: [[grid-raycast]] (lidar beam model), [[simulation-algorithms]] (same badge) · Ticket: [[ER-066-ray-casting-dda]]
