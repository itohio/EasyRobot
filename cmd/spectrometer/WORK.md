# Spectrometer Application - Work Tracking

## Overview

This document tracks the current work session progress, next session plans, and overall progress (0-100%) for each SPEC.md/PLAN.md in the spectrometer application.

**IMMUTABLE SECTIONS** (Do not modify):
- Rules and Guidelines
- Overall Progress Tracking
- Potential Issues

**MUTABLE SECTIONS** (Update as work progresses):
- Current Work Session Tasks
- Next Work Session Tasks

---

## Rules and Guidelines (IMMUTABLE)

### Development Principles

1. **LEAN Principles**: Write maintainable and expandable Go code
2. **Usability Priority**: User experience is paramount
3. **No Code Repetition**: DRY (Don't Repeat Yourself) - repeating code is punishable
4. **Use Existing Packages**: Implementing loops when `mat/vec/tensor/dsp/filter` can be used is punishable even more
5. **Type Safety**: No need to convert matrices/vectors from interfaces - know exact types (e.g., `vec.Vector` vs `vec.Vector3D`) and cast directly
6. **Test Coverage**: Misuse of types must be caught with unit tests using `testify` package
7. **UP TO DATE**: Keep this document and relevant SPEC.md and PLAN.md(if any) up to date
8. **NO STUTTERING**: Avoid stuttering and repeating, e.g. such names as obj.NewObj(), obj.ObjectQualifier structs... e.g. median.MedianFilter => median.Filter.
9. **Options**: Prefer options patterns over long argument lists
10. **Vararg**: Variable arguments can be used more often for convenience where applicable
11. **SIMPLE NAMES**: Use simple, concise names. Avoid verbose names like `StartMeasurementListener` → use `Start`. `StopMeasurementListener` → use `Stop`.
12. **TODO MANAGEMENT**: ALWAYS update WORK.md when completing tasks. Move tasks from pending → in_progress → completed. Verify implementation matches TODO.
13. **TASK PRIORITIZATION**: Prioritize tasks in the queue, keep queue full, work on ONE task at a time. Update WORK.md before and after each task.

### Go Best Practices

- **Go Version**: Go 1.25 (assumed latest features)
- **Logging**: Use `log/slog` package with `-v=N` (0=ERROR, 1=WARN, 2=INFO, 3=DEBUG, 4=TRACE) and `-vv` (shortcut for `-v=4`)
- **Testing**: Use `testify` package for all tests
- **Error Handling**: Never ignore errors, wrap with context
- **Function Length**: Maximum 30 lines (extract when makes sense, but don't split just for splitting sake)
- **SOLID Principles**: Single Responsibility, Open/Closed, Liskov Substitution, Interface Segregation, Dependency Inversion
- **Destination pattern**: Avoid allocating new matrices/tensors/vecors - attempt to preallocate needed objects and use them as destination in calculations (destination parameter goes first). Only allocate when returning values or creating objects for callbacks. Preallocate reusable buffers in structs. BE VERY MINDFUL of sharing vectors/matrices/arrays/slices/tensors between goroutines. **CRITICAL**: Methods called repeatedly (e.g., `Measure()`) MUST use destination pattern. Methods called once (e.g., `Wavelengths()`) can allocate.

### Package Usage

**MUST READ before implementing**:
- `x/math/vec` - Vector operations (`vec.Vector`, `vec.Vector3D`, etc.)
- `x/math/mat` - Matrix operations (`mat.Matrix`, row-major layout)
- `x/math/filter` - Digital filters (MA exists, Savitzky-Golay, Gaussian, Median to be implemented)
- `x/math/dsp` - DSP algorithms (FFT, convolution, window functions)
- `x/math/colorscience` - Colorimetry, peak detection, SPD calibration, CRI
- `x/devices/cr30` - CR30 colorimeter device driver

**Know exact types**: Cast directly (e.g., `vec.Vector3D(xyz).XYZ()`, `mat.Row(0).(vec.Vector)`)

### Code Quality Standards

- **Testability**: Write testable code, avoid hard-to-mock dependencies
- **Composition over Inheritance**: Prefer composition
- **Return Early**: Reduce nesting
- **Keep Arguments Low**: Fewer arguments is better
- **Package by Feature**: Not by layer
- **Accept Interfaces, Return Structs**: Keep interfaces small (1-3 methods)
- **Context for Cancellation**: Use `context.Context` for cancellation and timeouts
- **REUSABILITY**: Always implement reusable functionality in shared packages (`x/*`), not in application-specific code (`cmd/*`). For example, serial port enumeration belongs in `x/devices`, not in `cmd/spectrometer/ports`. Application commands should reuse shared functionality.
- **Build Tags**: properly utilize build tags - if there is platform specific implementations and you need to add features - just add to those platform specific implementations, not some weird ass wrapper. users should know what tags they need to use and on what platforms and would create platform independent wrappers if they need it.

---

## Learnings (IMMUTABLE)

This section captures learnings about code structure, API design, code conventions, and patterns discovered during implementation. These should be referenced when implementing similar code.

### Camera-Based Spectrometer Calibration Context

**DIY Spectrometer Design**:
- The diffraction grating produces a **horizontal strip of light** on the camera image
- Typical dimensions: ~100 pixels tall, ~1000+ pixels wide (can span full image width)
- The strip represents spectral data: light on dark background
- During calibration, we detect this horizontal strip and define its bounding box

**Bounding Box Detection**:
- Should prioritize **wide horizontal strips** that extend across image width
- Aspect ratio: width >> height (typically 10:1 or more)
- Angle: Should be roughly horizontal (±45 degrees max, but typically much less)
- During calibration: Detect bounding box from live camera feed
- During normal operation: Use fixed bounding box from saved calibration config

**Workflow**:
1. **Calibration Phase**:
   - Point spectrometer to light source (produces horizontal strip)
   - Detect bounding box covering the light strip
   - Bounding box should extend as far as image size allows (width-wise)
   - Save bounding box to calibration config
2. **Normal Operation**:
   - Load fixed bounding box from calibration config
   - Extract pixels from bounding box region
   - Calculate spectrum from extracted region (row averaging)
   - Apply linearization based on x coordinate
   - Apply wavelength calibration

### Reusability Principle ⚠️ **CRITICAL**

**CRITICAL**: Always implement reusable functionality in shared packages (`x/*`), not in application-specific code (`cmd/*`).

**Example - Serial Port Enumeration**:
- ❌ **Wrong**: Implement `ListSerialPorts()` in `cmd/spectrometer/ports`
- ✅ **Correct**: Implement `devices.ListSerialPorts()` in `x/devices/serial_list*.go`
- ✅ **Correct**: `cmd/spectrometer/ports` reuses `devices.ListSerialPorts()`

**Example - Color Science Calculations**:
- ❌ **Wrong**: Implement `DeltaE76()` in `cmd/spectrometer/internal/render`
- ✅ **Correct**: Implement `colorscience.DeltaE76()` in `x/math/colorscience/color_types.go`
- ✅ **Correct**: Render package uses `colorscience.DeltaE76()` directly

**Example - Math Utilities**:
- ❌ **Wrong**: Implement `clamp255()` when `math.Clamp()` exists
- ✅ **Correct**: Use `math.Clamp(v, 0, 255)` from `x/math/math.go`

**Rationale**: 
- Shared functionality can be reused across multiple applications
- Follows the pattern of `source.ListCameras()` in `cmd/display/source`
- Application commands should be thin wrappers that reuse shared packages
- Platform-specific code belongs in shared packages with build tags, not in application code
- **General algorithms and calculations belong in `x/*`, not `internal/*`**
- **Always check existing packages before implementing new utilities**

**When to implement in shared packages (`x/*`)**:
- Device enumeration (cameras, serial ports, I2C devices, etc.)
- Common algorithms and utilities (color science, math functions, etc.)
- Platform-specific implementations
- Interfaces and abstractions used by multiple applications
- **Domain-specific calculations (color science, DSP, filtering, etc.)**

**When it's OK to implement in application code (`cmd/*` or `internal/*`)**:
- Application-specific command-line interfaces
- Application-specific workflows and orchestration
- Application-specific configuration handling
- Application-specific rendering/UI code (unless it's a reusable widget)

**Red flags to watch for**:
- Creating a function in `internal/*` that performs a general calculation → Should be in `x/*`
- Duplicating functionality that exists in `x/*` packages → Use existing function
- Implementing math algorithms in application code → Should be in `x/math/*`
- **Creating thin wrapper functions just for convenience** → Use functions directly where needed, don't wrap for the sake of wrapping
- **Avoid unnecessary indirection** → If `math.Clamp(v, 0, 255)` works, use it directly, don't create `clamp255(v)`
- **Manually implementing operations that Vector/Matrix types already support** → Use existing methods (e.g., `vec.Vector3D.Distance()`, `vec.Vector3D.Sub()`, `vec.Vector3D.Magnitude()`) instead of manually extracting components and doing arithmetic
- **Always check Vector/Matrix methods before implementing manual operations** → Vector3D has `Distance()`, `Sub()`, `Dot()`, `Magnitude()`, etc.

**NO THIN WRAPPERS RULE**:
- ❌ **Wrong**: Create `clamp255(v)` that just calls `math.Clamp(v, 0, 255)`
- ✅ **Correct**: Use `math.Clamp(v, 0, 255)` directly where needed
- ❌ **Wrong**: Create wrapper functions "just in case" or for "convenience"
- ✅ **Correct**: Use library functions directly unless the wrapper adds significant value (error handling, type conversion, domain-specific logic)

### Code Naming Conventions

1. **Avoid Stuttering**: Don't repeat package name in type names
   - ❌ `savgol.SavitzkyGolayFilter` → ✅ `savgol.Filter`
   - ❌ `gaussian.GaussianFilter` → ✅ `gaussian.Filter`
   - ❌ `median.MedianFilter` → ✅ `median.Filter`
   - Reason: Package name already provides context, stuttering is redundant

2. **Package Name Consistency**: Filter types are just `Filter`, convenience functions use descriptive names
   - ✅ `savgol.New(windowSize, order)` returns `*Filter`
   - ✅ `savgol.SavitzkyGolay(signal, windowSize, order)` - convenience function
   - Reason: Type is in package context, functions can be more descriptive

### Marshaller API Patterns

1. **Separate Marshal/Unmarshal Types**: Marshallers and unmarshallers are separate types, not methods on same type
   - ✅ `json.NewMarshaller()` - for marshalling (encoding)
   - ✅ `json.NewUnmarshaller()` - for unmarshalling (decoding)
   - ✅ `yaml.NewMarshaller()` / `yaml.NewUnmarshaller()`
   - ✅ `proto.NewMarshaller()` / `proto.NewUnmarshaller()`
   - Reason: Different concerns, different implementations, cleaner API

2. **Method Signatures**: Marshal/Unmarshal follow consistent patterns
   - ✅ `Marshal(w io.Writer, value any, opts ...types.Option) error`
   - ✅ `Unmarshal(r io.Reader, dst any, opts ...types.Option) error`
   - Reason: io.Reader/io.Writer for streaming, `any` for flexibility, options for configuration

### Matrix/Vector API Patterns

1. **Destination-First Pattern**: Matrix operations take destination as parameter
   - ✅ `mat.PseudoInverse(dst matTypes.Matrix) error` - destination first
   - ✅ `ata.PseudoInverse(invAta)` - method form, destination still first
   - Reason: Avoids unnecessary allocations, allows pre-allocated buffers

2. **Type Casting Pattern**: Direct type assertions, no conversions from interfaces
   - ✅ `vec.Vector3D(xyz).XYZ()` - cast directly to specific type
   - ✅ `mat.Row(0).(vec.Vector)` - cast result directly
   - ❌ Don't convert from `vecTypes.Vector` interface if you know the exact type
   - Reason: Type safety, performance, clarity

3. **View() Method**: Returns interface view of concrete type
   - ✅ `vec.Vector.View() vecTypes.Vector` - returns interface
   - ✅ `inputVec := input.View().(vec.Vector)` - cast back to concrete
   - Reason: Allows working with interfaces when needed, but cast back for operations

### Filter API Patterns

1. **Consistent Interface**: All filters follow same pattern
   - ✅ `New(...) *Filter` - constructor
   - ✅ `Process(sample float32) float32` - single sample processing
   - ✅ `ProcessBuffer(input vecTypes.Vector) vec.Vector` - buffer processing
   - ✅ `Reset()` - reset state
   - Reason: Consistency across all filters, easy to swap implementations

2. **Stateful Filters**: Filters maintain internal state (buffer, index)
   - ✅ Use circular buffer pattern for window-based filters
   - ✅ Track `initialized` flag for edge cases (first few samples)
   - ✅ Reset state when processing new buffer
   - Reason: Streaming support, efficient memory usage

3. **Convenience Functions**: Provide both struct and function forms
   - ✅ `savgol.New(windowSize, order)` - stateful filter struct
   - ✅ `savgol.SavitzkyGolay(signal, windowSize, order)` - one-shot convenience
   - Reason: Flexibility - use struct for streaming, function for batch

### Error Handling Patterns

1. **Error Wrapping**: Always wrap errors with context
   - ✅ `return fmt.Errorf("failed to unmarshal config: %w", err)`
   - ✅ `return fmt.Errorf("Savitzky-Golay: failed to compute pseudo-inverse: %v", err)`
   - Reason: Preserves error chain, adds context for debugging

2. **Panic for Programmer Errors**: Panic for invalid inputs, not runtime errors
   - ✅ `panic("Savitzky-Golay window size must be positive and odd")` - invalid parameter
   - ❌ Don't panic for I/O errors, missing files, etc.
   - Reason: Fail fast for bugs, return errors for recoverable issues

### Package Organization

1. **Package by Feature**: Group related code by feature, not by layer
   - ✅ `x/math/filter/savgol` - Savitzky-Golay filter
   - ✅ `x/math/filter/gaussian` - Gaussian filter
   - ✅ `x/math/filter/median` - Median filter
   - Reason: Related code together, easier to find and maintain

2. **Internal Packages**: Use `internal/` for application-specific code
   - ✅ `cmd/spectrometer/internal/config` - spectrometer-specific config handling
   - ✅ `cmd/spectrometer/internal/acquirer` - spectrometer device abstraction
   - Reason: Clear separation between reusable and application-specific code

### Proto and Type Generation

1. **Proto Types**: Generated types are in `types/` package, not proto package
   - ✅ `github.com/itohio/EasyRobot/types/spectrometer` - generated Go types
   - ❌ Don't import from `proto/types/spectrometer` directly
   - Reason: Proto files generate Go code, import the generated package

2. **Proto Generation**: Types must be generated before use
   - ✅ Run `make install-tools` to install buf and protoc-gen-* tools
   - ✅ Run `make proto` to generate types (uses `buf generate` in proto directory)
   - ✅ Makefile includes all necessary tools in `install-tools` target
   - Reason: Proto compilation step generates Go code from `.proto` files using buf

### Logging Patterns

1. **Structured Logging**: Use `log/slog` with structured fields
   - ✅ `slog.Debug("Loading config", "path", path, "format", format)`
   - ✅ `slog.Error("Command failed", "command", command, "error", err)`
   - Reason: Machine-readable, queryable, better for debugging

2. **Verbosity Levels**: Support multiple verbosity levels
   - ✅ `-v=N` where N = 0 (ERROR) to 4 (TRACE)
   - ✅ `-vv` shortcut for maximum verbosity
   - ✅ Count `-v` flags before `flag.Parse()`
   - Reason: Flexible debugging, user control over output verbosity

### CLI Design Patterns

1. **Command Routing**: Use subcommands for different operations
   - ✅ `spectrometer cameras` - list cameras
   - ✅ `spectrometer calibrate camera` - calibrate camera
   - ✅ `spectrometer measure -device=cr30` - measure with device
   - Reason: Clear separation of concerns, Unix philosophy

2. **Flag Registration**: Register flags from reused packages on the command that takes them, when the command is built
   - ✅ `source.AddSourceFlags(cameraCmd)` and `destination.AddDestinationFlags(cameraCmd)` (`cmd/spectrometer/main.go`, `newCalibrateCmd`), read back with `source.NewFromCobra(cmd)` and `destination.NewFromCobra(cmd)`
   - Reason: Flags are available before cobra parses, and each command owns its flag set (history: this was `source.RegisterAllFlags()` and `destination.RegisterAllFlags()` before `flag.Parse()`; that API was removed in `20e28caf`)

3. **Context Usage**: Always pass `context.Context` for cancellation
   - ✅ `func Run(ctx context.Context) error`
   - ✅ `ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)`
   - Reason: Graceful shutdown, cancellation propagation, timeouts

### Testing Conventions

1. **Testify Package**: Use testify for assertions and test utilities
   - ✅ `assert.Equal(t, expected, actual)`
   - ✅ `require.NoError(t, err)` - stops test on error
   - Reason: Better error messages, more readable tests

2. **Type Testing**: Test type assertions and casts explicitly
   - ✅ Test that `vec.Vector3D(xyz).XYZ()` works correctly
   - ✅ Test that incorrect casts panic appropriately
   - Reason: Catch type misuse early, ensure type safety

### Algorithm Implementation Patterns

1. **Use Existing Packages**: Leverage `mat` and `vec` instead of manual loops
   - ✅ Use `mat.PseudoInverse()` instead of manual matrix inversion
   - ✅ Use `vec.Vector` operations instead of manual array operations
   - ❌ Don't implement loops for operations that `mat`/`vec` provide
   - Reason: Correctness, performance, maintainability

2. **Document Mathematical Operations**: Comment mathematical formulas
   - ✅ `// Solve least squares: (A^T * A)^(-1) * A^T`
   - ✅ `// Gaussian kernel: G(x) = exp(-x^2 / (2 * sigma^2))`
   - Reason: Clarity, helps reviewers understand implementation

3. **Edge Case Handling**: Handle edge cases explicitly
   - ✅ Check window size validity in constructors
   - ✅ Handle partial windows (first few samples) in Process()
   - ✅ Return early for insufficient data
   - Reason: Robustness, predictable behavior

---

## Overall Progress Tracking (0-100%)

### Phase 0: CR30 Device Support & Framework ⭐ **FIRST PHASE**

**Progress: 100%** ✅ (Foundation complete, CR30 acquirer complete with callback pattern, ports command added, rendering complete, measure command complete with export and button support, patch measurement works with any acquirer)

#### Modules:

- **`internal/acquirer/`** (SPEC.md, PLAN.md): **100%** ✅
  - [x] Acquirer interface definition ✅
    - [x] `Measure()` for PC-initiated measurements (destination pattern) ✅
    - [x] `Start()` / `Stop()` with callbacks for button-initiated measurements ✅
    - [x] `Connect()` / `Disconnect()` for device connection management ✅
    - [x] `Wavelengths()`, `DeviceInfo()`, `NumWavelengths()` ✅
  - [x] Device registry (thread-safe) ✅
  - [x] Acquirer factory with configuration support ✅
  - [x] CR30 acquirer implementation ✅
    - [x] `Measure()` using `cr30.Device.Measure()` with destination pattern ✅
    - [x] `Start()` running `WaitMeasurement()` in goroutine loop ✅
    - [x] `Stop()` with graceful shutdown and timeout ✅
    - [x] Callback pattern for async measurements ✅
    - [x] Preallocated buffers for efficient memory usage ✅
    - [x] Thread-safe listener management ✅
    - [x] Device info from CR30 handshake ✅
  - [x] Integration with measure command ✅
  - [x] Patch measurement support (works with any acquirer) ✅
  - [x] Device-agnostic validation ✅

- **`internal/render/`** (SPEC.md, PLAN.md): **100%** ✅
  - [x] Delta E calculation (CIE76) ✅
  - [x] Colorimetry formatting (XYZ, LAB, RGB HEX) ✅
  - [x] Patch struct definition ✅
  - [x] Core spectrum plot rendering ✅
  - [x] Colorimetry overlay rendering (XYZ, LAB, RGB HEX) ✅
  - [x] Color swatch rendering ✅
  - [x] Patch comparison rendering ✅

- **`internal/config/`** (SPEC.md, PLAN.md): **90%**
  - [x] Config loader (proto/YAML/JSON via marshallers) ✅
  - [x] Config saver (proto/YAML/JSON via marshallers) ✅
  - [x] Format auto-detection from file extension ✅
  - [x] `--output` flag support ✅
  - [x] Config validator ✅
  - [x] Reference spectrum loading (resolve paths, load matrices) ✅

- **`measure/measure.go`** (Command): **90%** ✅
  - [x] Device selection via `-device` flag ✅
  - [x] CR30 device initialization (`--port`, `--baud` flags) ✅
  - [x] Measurement workflow (single and averaged) ✅
  - [x] Multiple readings support (`--readings=N`) ✅
  - [x] Export functionality (CSV, JSON, Proto) ✅
  - [x] Integration with `Start()` callback pattern for button-initiated measurements (`--button` flag) ✅
  - [ ] Patch-based measurement (`--patches=path`) (optional, can be added later)

- **`internal/calibrate/`** (SPEC.md, PLAN.md): **80%** (IN PROGRESS) ⭐ **CURRENT PRIORITY**
  - [x] Camera calibration command structure ✅
  - [x] Image capture from camera (using source package) ✅
  - [x] Image display (using destination package) ✅
  - [x] Strip bounding box detection (basic threshold + contour detection) ✅
  - [x] Enhanced strip detection algorithm (±45 degrees max, improved accuracy) ✅
    - [x] Prioritizes wide horizontal strips that extend across image width ✅
    - [x] Typical dimensions: ~100 pixels tall, ~1000+ pixels wide ✅
    - [x] Continuous frame capture loop ✅
  - [x] Bounding box state management and color coding ✅
    - [x] Fixed/unfixed state tracking (thread-safe) ✅
    - [x] Color coding: red=unfixed, green=fixed ✅
    - [x] Flip state tracking ✅
    - [x] Mouse interaction (click to fix, right-click to flip) ✅
      - [x] Left-click on bounding box: Fix bounding box ✅
      - [x] Right-click on bounding box: Toggle flip ✅
      - [x] Handlers via gocv marshaller OnMouse callback ✅
    - [x] Keyboard interaction ✅
      - [x] 'f' or 'F': Fix bounding box ✅
      - [x] 'r' or 'R': Reset (unfix) bounding box ✅
      - [x] 'x' or 'X': Toggle flip ✅
      - [x] ESC: Exit calibration ✅
  - [x] Config integration (load/save bounding box) ✅
    - [x] Load bounding box from config if provided (`--config=path`) ✅
    - [x] Save bounding box to config when fixed (`--config-output=path`) ✅
    - [x] Helper functions: convert image.Rectangle ↔ SpectrumWindow ✅
    - [x] Command-line flags for config path ✅
  - [x] Dual window display (camera + spectrum) ✅
  - [ ] Exposure controls (trackbar, label, auto checkbox)
  - [x] Spectrum extraction from bounding box ✅
  - [x] Reusable spectrum rendering with calibration targets ✅
  - [ ] Keyboard commands for spectrum (in internal/measure)
  - [x] Calibration target database (Hg, Ar, Ne emission lines) ✅
  - [ ] Wavelength calibration workflow (peak detection, matching, calibration)
  - [ ] Quality assessment (R² calculation)

- **`main.go`** (CLI Entry Point): **100%** ✅
  - [x] CLI framework setup (flag parsing) ✅
  - [x] Command routing structure ✅
  - [x] Logging setup (slog with -v=N and -vv flags) ✅
  - [x] Integration with display/source and display/destination flags ✅
  - [x] Command handlers: cameras ✅, ports ✅, measure ✅, calibrate camera ✅
  - [x] Phase 0 command handlers complete ✅
  - [ ] Command handler implementations (calibrate enhancements, freerun - Phase 1+)

### Phase 1: Foundation & Configuration

**Progress: 5%** (Proto definitions created)

#### Modules:

- **Proto Definitions**: **90%**
  - [x] `proto/types/spectrometer/config.proto` created
  - [x] `proto/types/spectrometer/measurement.proto` created
  - [x] Build proto files (`make proto`)
  - [ ] Verify generated Go code

- **`cameras/cameras.go`**: **100%** ✅
  - [x] Reuse `source.ListCameras()` ✅
  - [x] Format and display camera information ✅
  - [x] Exit after listing ✅

- **`ports/ports.go`**: **100%** ✅
  - [x] Reuse `devices.ListSerialPorts()` ✅
  - [x] Format and display serial port information ✅
  - [x] Exit after listing ✅
  - [x] Moved serial enumeration to `x/devices/serial_*.go` (reusability principle) ✅

### Phase 2: Core Extraction and Calibration

**Progress: 0%**

#### Dependencies:

- **`x/math/filter/savgol`**: **100%** ✅ (REQUIRED BEFORE Phase 2)
  - [x] Savitzky-Golay filter implementation ✅
  - [x] Streaming support via `SavitzkyGolayFilter` struct ✅
  - [x] Unit tests pending (to be added)

- **`x/math/filter/gaussian`**: **100%** ✅ (REQUIRED BEFORE Phase 2)
  - [x] Gaussian filter implementation ✅
  - [x] Streaming support via `GaussianFilter` struct ✅
  - [x] Unit tests pending (to be added)

- **`x/math/filter/median`**: **100%** ✅ (REQUIRED BEFORE Phase 2)
  - [x] Median filter implementation ✅
  - [x] Streaming support via `MedianFilter` struct ✅
  - [x] Unit tests pending (to be added)

### Phase 9: CSV Marshaller

**Progress: 100%** ✅

- **`x/marshaller/csv`**: **100%** ✅
  - [x] Vector marshalling/unmarshalling ✅
  - [x] Matrix marshalling/unmarshalling ✅
  - [x] Tensor marshalling/unmarshalling (1D/2D only) ✅
  - [x] Primitive slice marshalling/unmarshalling ✅
  - [x] `WithHeader(true/false)` option ✅
  - [x] `WithOrientation("row"/"column")` option ✅
  - [x] `WithDataType(dtype)` option ✅
  - [x] Automatic data type detection from comments ✅
  - [x] SPD save/load support ✅
  - [x] Known spectrum database support ✅

**Notes**:
- CSV marshaller is fully functional and can be used for SPD save/load
- Supports both row and column orientations for vectors/slices
- Automatic data type inference from `# dtype:` comments
- Can be used to build a database of known/reference spectrums
- Future enhancement: SPD matching engine (matching algorithms in `x/math/colorscience`/`x/math/dsp`, orchestration/database in `internal/match`)

---

## Current Work Session Tasks (MUTABLE)

**CRITICAL**: Always update this section when starting/finishing tasks. Move tasks from pending → in_progress → completed. Verify implementation matches TODO.

### Session Goal

Implement missing filters, program structure, config loading/outputting, CR30 support, and ports command. ✅ **COMPLETED**

### Tasks (In Order)

1. **Read Required SPECs/PLANs**: ✅ **COMPLETED**
   - [x] Read `cmd/spectrometer/SPEC.md` - Overall application specification ✅
   - [x] Read `cmd/spectrometer/PLAN.md` - Implementation plan ✅
   - [x] Read `cmd/spectrometer/internal/obtainer/SPEC.md` - Obtainer framework specification ✅
   - [x] Read `cmd/spectrometer/internal/render/SPEC.md` - Render module specification ✅
   - [x] Read `cmd/spectrometer/internal/config/SPEC.md` - Config module specification ✅
   - [x] Read `x/math/filter/SPEC.md` - Filter package specification ✅
   - [x] Read `x/math/vec/vec.go` - Vector types and operations ✅
   - [x] Read `x/math/mat/mat.go` - Matrix types and operations ✅
   - [x] Read `x/devices/cr30/device.go` - CR30 device API ✅
   - [x] Read `cmd/cr30/main.go` - CR30 usage patterns ✅

2. **Implement Missing Filters** (Priority: HIGH - Required for Phase 2): **COMPLETED** ✅
   - [x] **`x/math/filter/savgol/savgol.go`**: Savitzky-Golay filter ✅
     - [x] `SavitzkyGolay(signal vec.Vector, windowSize, polynomialOrder int) vec.Vector` ✅
     - [x] `SavitzkyGolayFilter` struct with `Process()` and `ProcessBuffer()` methods ✅
     - [ ] Unit tests with `testify` (pending)
   - [x] **`x/math/filter/gaussian/gaussian.go`**: Gaussian filter ✅
     - [x] `Gaussian(signal vec.Vector, sigma float32, windowSize int) vec.Vector` ✅
     - [x] `GaussianFilter` struct with `Process()` and `ProcessBuffer()` methods ✅
     - [ ] Unit tests with `testify` (pending)
   - [x] **`x/math/filter/median/median.go`**: Median filter ✅
     - [x] `Median(signal vec.Vector, windowSize int) vec.Vector` ✅
     - [x] `MedianFilter` struct with efficient partial sorting ✅
     - [ ] Unit tests with `testify` (pending)
   - [ ] Update `x/math/filter/SPEC.md` - Mark filters as implemented (pending)

3. **Implement Program Structure**: **COMPLETED** ✅
   - [x] **`cmd/spectrometer/main.go`**: CLI entry point ✅
     - [x] Flag parsing setup (`-v=N`, `-vv`) ✅
     - [x] Command routing (cameras, ports, calibrate, measure, freerun) ✅
     - [x] Logging setup (slog with verbosity levels) ✅
     - [x] Integration with display/source and display/destination flags ✅
   - [x] **`cmd/spectrometer/cameras/cameras.go`**: Cameras command ✅
     - [x] Reuse `source.ListCameras()` ✅
     - [x] Format and display camera information ✅
     - [x] Exit after listing ✅
   - [x] **`cmd/spectrometer/ports/ports.go`**: Ports command ✅
     - [x] Reuse `devices.ListSerialPorts()` ✅
     - [x] Format and display serial port information ✅
     - [x] Exit after listing ✅

4. **Implement Config Loading/Outputting**: **COMPLETED** (90%)
   - [x] **`cmd/spectrometer/internal/config/loader.go`**: Config loader ✅
     - [x] Format auto-detection from file extension (`.pb`, `.json`, `.yaml`, `.csv`) ✅
     - [x] `--output` flag override support ✅
     - [x] Load via proto/YAML/JSON marshallers ✅
     - [x] Uses generated protobuf types from `types/spectrometer` ✅
   - [x] **`cmd/spectrometer/internal/config/saver.go`**: Config saver ✅
     - [x] Format auto-detection from file extension ✅
     - [x] `--output` flag override support ✅
     - [x] Save via proto/YAML/JSON marshallers ✅
   - [x] **`cmd/spectrometer/internal/config/validator.go`**: Config validator ✅
   - [x] **`cmd/spectrometer/internal/config/resolver.go`**: Reference spectrum resolver ✅
     - [x] Handle inline matrices ✅
     - [x] Load from file paths (CSV, JSON, proto, YAML) ✅
     - [x] Implement caching for loaded spectra ✅
   - [ ] Update `cmd/spectrometer/internal/config/SPEC.md` and `PLAN.md` - Mark as implemented (pending)

5. **Implement CR30 Support with Rendering**: **PARTIALLY COMPLETED** (50%)
   - [x] **`cmd/spectrometer/internal/acquirer/acquirer.go`**: Acquirer interface ✅
     - [x] Define `Acquirer` interface ✅
     - [x] `Measure()` for PC-initiated measurements ✅
     - [x] `Start()` / `Stop()` with callbacks for button-initiated measurements ✅
     - [x] Device registry ✅
     - [x] Acquirer factory ✅
   - [x] **`cmd/spectrometer/internal/acquirer/cr30.go`**: CR30 acquirer ✅
     - [x] Wrap `x/devices/cr30` ✅
     - [x] Implement `Acquirer` interface ✅
     - [x] `Measure()` using `cr30.Device.Measure()` ✅
     - [x] `Start()` running `WaitMeasurement()` in goroutine loop ✅
     - [x] `Stop()` with graceful shutdown ✅
     - [x] Callback pattern implemented ✅
   - [x] **`cmd/spectrometer/internal/render/renderer.go`**: Core renderer ✅
     - [x] Spectrum plot rendering (wavelength vs. intensity) ✅
     - [x] Colorimetry overlay rendering (XYZ, LAB, RGB HEX) ✅
     - [x] Color swatch rendering ✅
   - [x] **`cmd/spectrometer/internal/render/patches.go`**: Patch rendering ✅
     - [x] Patch comparison rendering (half reference, half measured) ✅
     - [x] Delta E calculation and display (CIE76) ✅
     - [ ] Spectrum overlay toggle (press "s" key) (pending - requires keyboard event handling integration)
   - [x] **`cmd/spectrometer/measure/measure.go`**: Measure command ✅
     - [x] Device selection via `-device` flag ✅
     - [x] CR30 device initialization (`--port`, `--baud` flags) ✅
     - [x] Measurement workflow ✅
     - [x] Multiple readings support (`--readings=N`) ✅
     - [x] Patch-based measurement (`--patches=path`) ✅
     - [x] Export functionality (CSV, JSON, Proto) ✅
   - [ ] Update `cmd/spectrometer/internal/acquirer/SPEC.md` and `PLAN.md` - Mark as implemented
   - [ ] Update `cmd/spectrometer/internal/render/SPEC.md` and `PLAN.md` - Mark as implemented

### Notes for Current Session

- **Before implementing filters**: Read `x/math/filter/ma/ma.go` to understand the pattern (Process, ProcessBuffer, Reset methods) ✅
- **Before implementing config**: Read existing marshaller packages (`x/marshaller/yaml`, `x/marshaller/json`, `x/marshaller/proto`) to understand the interface ✅
- **Before implementing CR30**: Read `cmd/cr30/main.go` to understand CR30 device usage
- **Before implementing render**: Read `cmd/cr30/display.go` to understand rendering patterns
- **Type casting**: Use direct type assertions (e.g., `vec.Vector3D(xyz).XYZ()`, `mat.Row(0).(vec.Vector)`)
- **Use mat/vec functions**: Don't implement loops for operations that `mat` or `vec` can do

### Issues Fixed

1. **Filter Stuttering**: Fixed naming - `SavitzkyGolayFilter` → `Filter`, `GaussianFilter` → `Filter`, `MedianFilter` → `Filter` ✅
2. **Config Loader**: Fixed to use `NewUnmarshaller()` instead of `NewMarshaller()` for unmarshalling ✅
3. **Proto Types**: Fixed duplicate `CameraSettings` definition, generated proto files successfully ✅
4. **Savitzky-Golay Algorithm**: Fixed coefficient calculation algorithm (needs testing) ✅
5. **Unused Variables**: Removed unused `centerRow` variable ✅
6. **Serial Port Enumeration**: Moved from `cmd/spectrometer/ports` to `x/devices/serial_*.go` for reusability ✅
7. **Build Tags**: Fixed build tag usage - implemented `ListSerialPorts()` directly in `serial_windows.go` and `serial_linux.go` ✅
8. **Acquirer Interface**: Refactored to use `Start()` / `Stop()` with callbacks instead of exposing `WaitMeasurement()` ✅
9. **Method Names**: Fixed verbose names - `StartMeasurementListener` → `Start`, `StopMeasurementListener` → `Stop` ✅
10. **Destination Pattern**: Fixed Acquirer interface - `Measure(ctx, dst)` now uses destination pattern (no allocation). `Start()` uses preallocated internal matrix. `Wavelengths()` can allocate (called once). ✅
11. **Reusability Violations**: Fixed `DeltaE76()` - moved from `internal/render` to `x/math/colorscience` (reusable color science calculation). Fixed `clamp255()` - removed unnecessary wrapper, use `math.Clamp()` directly where needed. Fixed `DeltaE76()` implementation - now uses `vec.Vector3D.Distance()` instead of manually extracting components and doing arithmetic. ✅

### Known Issues / TODOs

1. ~~**Proto Generation Required**: Config loader/saver now uses protobuf types~~ ✅ **FIXED**
2. **Savitzky-Golay Algorithm**: Needs unit tests to verify correctness
3. **Filter Tests**: Unit tests needed for all filters (savgol, gaussian, median)
4. **Acquirer Tests**: Unit tests needed for acquirer framework and CR30 acquirer
5. **Ports Command Tests**: Unit tests needed for ports command

### Calibration Issues Found (IMMUTABLE)

**Issues discovered during code review of implemented calibration features:**

1. **Flip State Not Saved/Loaded to/from Config**: ⚠️ **HIGH PRIORITY**
   - **Issue**: Flip state is tracked in `BoundingBoxState.flipped` but never saved to/loaded from config
   - **Problem**: Flip state is lost when config is saved/reloaded
   - **Location**: `cmd/spectrometer/internal/calibrate/camera.go` 
     - Config save: lines ~398-412 (doesn't save `flipped` state)
     - Config load: lines ~250-262 (doesn't load `flipped` state)
   - **Impact**: Flip state not persisted across sessions - user must re-toggle flip on each calibration session
   - **Root Cause**: `SpectrumWindow` proto message doesn't have `flipped` field
   - **Fix Required**: 
     - Add `bool flipped = 4;` field to `SpectrumWindow` proto message
     - Regenerate proto files (`make proto`)
     - Update `rectangleToSpectrumWindow()` to save flip state
     - Update config load to restore flip state and call `SetFixedWithAngle()` or add `SetFixedWithFlip()` method

2. **ESC Key Context Cancellation Not Connected**: ⚠️ **MEDIUM PRIORITY**
   - **Issue**: ESC key handler returns false to stop event processing, but cancel function not passed to display sink
   - **Problem**: Display sink's cancel function is not set, so context won't be cancelled when ESC is pressed
   - **Location**: `cmd/spectrometer/internal/calibrate/camera.go` 
     - Display sink creation: lines ~347-357 (no `gocv.WithCancel()` option)
     - Keyboard handler: line ~332 (returns false but no explicit context cancellation)
   - **Impact**: ESC key stops event processing but doesn't propagate context cancellation to main loop
   - **Fix Required**: 
     - Create cancelable context at start of `RunCameraCalibration()`
     - Pass cancel function via `gocv.WithCancel()` option to display sink
     - Verify that display sink properly cancels context when handler returns false

3. **Config Save Race Condition**: ⚠️ **MEDIUM PRIORITY**
   - **Issue**: `configSaved` flag is a regular `bool` accessed from main loop (potentially concurrent with event handlers)
   - **Problem**: Race condition between main loop and event handlers (mouse/keyboard) could cause multiple save attempts
   - **Location**: `cmd/spectrometer/internal/calibrate/camera.go` 
     - Flag declaration: line ~267 (`configSaved := false`)
     - Config save check: line ~398 (`if fixed && shouldSaveConfig && !configSaved`)
     - Flag set: line ~410 (`configSaved = true`)
   - **Impact**: Potential race condition - unlikely but possible, especially if event handlers modify state concurrently
   - **Fix Required**: 
     - Use `sync/atomic` for `configSaved` flag (atomic.Bool) OR
     - Use mutex to protect config save section OR
     - Move config save to separate goroutine with proper synchronization

4. **Bounding Box Extension Uses Detected Y Position (Not Center)**: ⚠️ **MEDIUM PRIORITY**
   - **Issue**: When extending bounding box horizontally, we use `detectedRect.Min.Y` which might not be optimal for rotated strips
   - **Problem**: For rotated strips, the bounding box Y position might not be centered, causing extension to be off-center
   - **Location**: `cmd/spectrometer/internal/calibrate/camera.go` - `detectStripBoundingBox()` line ~624
   - **Current Code**: `Min: image.Pt(0, detectedRect.Min.Y)` - uses top Y of detected bounding box
   - **Impact**: Extended bounding box might not be optimally centered for rotated strips
   - **Fix Required**: 
     - Use center Y from `bestCandidate.Rect` (center Y = `(Min.Y + Max.Y) / 2`)
     - Recalculate height from detected strip height
     - Extend symmetrically around center: `centerY - height/2` to `centerY + height/2`

5. **Missing Height Validation After Extension**: ⚠️ **MEDIUM PRIORITY**
   - **Issue**: After extending bounding box to full width, basic validation exists but height reasonableness not checked
   - **Problem**: Extended bounding box height might be unreasonably large (e.g., >50% of image height)
   - **Location**: `cmd/spectrometer/internal/calibrate/camera.go` - `detectStripBoundingBox()` lines ~628-645
   - **Current Validation**: Only checks bounds clamping and `Dx() > 0 && Dy() > 0`
   - **Missing**: No check that height is reasonable (e.g., <50% of image height, typical strip is ~100 pixels tall)
   - **Impact**: Invalid or unreasonably large bounding boxes might be detected
   - **Fix Required**: 
     - Add validation: height should be reasonable (e.g., < 500 pixels for typical camera, or < 50% of image height)
     - Add validation: Y position should leave reasonable margins (not at very top/bottom of image)
     - Log warning if bounding box seems unusual

6. **Config Save Blocks Main Loop**: ⚠️ **LOW PRIORITY**
   - **Issue**: Config save happens synchronously in main loop, could block frame capture
   - **Problem**: If file I/O is slow, frames might be missed during save
   - **Location**: `cmd/spectrometer/internal/calibrate/camera.go` - config save lines ~404-411
   - **Impact**: Minor - save is fast usually, but could cause frame drops on slow I/O
   - **Fix Required**: 
     - Move config save to separate goroutine (optional improvement)
     - Use channel to signal save completion
     - Ensure save completes before exit

7. **No Error Handling for Config Save Retry**: ⚠️ **LOW PRIORITY**
   - **Issue**: If config save fails, we log error but don't retry
   - **Problem**: Transient errors (e.g., file locked, disk full temporarily) cause save to fail permanently
   - **Location**: `cmd/spectrometer/internal/calibrate/camera.go` - config save lines ~406-411
   - **Impact**: User might lose calibration data if save fails due to transient error
   - **Fix Required**: 
     - Add retry logic with exponential backoff
     - Or: Retry save periodically if initial save failed
     - Or: Queue save and retry on next frame if save failed

8. **Missing Error Context Wrapping**: ⚠️ **LOW PRIORITY**
   - **Issue**: Some error returns don't wrap with context using `fmt.Errorf("...: %w", err)`
   - **Problem**: Error messages might not have enough context for debugging
   - **Location**: Various places in `camera.go`
   - **Example**: Line ~373 `return fmt.Errorf("failed to read frame: %w", err)` - good, but check all others
   - **Impact**: Debugging might be harder if errors don't have sufficient context
   - **Fix Required**: 
     - Review all error returns in `camera.go`
     - Ensure all errors are wrapped with context using `%w` verb
     - Add context to errors that currently just return wrapped errors without additional info

9. **Angle Preservation on Detection Failure**: ⚠️ **LOW PRIORITY** (Optional)
   - **Issue**: When detection fails or returns nil, the previously detected angle in state is lost (if detection was never successful)
   - **Problem**: If detection temporarily fails, angle information is lost
   - **Location**: `cmd/spectrometer/internal/calibrate/camera.go` - detection loop line ~388-394
   - **Impact**: Minor - angle will be re-detected on next successful detection
   - **Note**: Once detection succeeds and state is set, angle is preserved in `BoundingBoxState`
   - **Fix Required**: 
     - Optional: Consider preserving last detected angle if detection temporarily fails
     - Not critical since detection usually succeeds quickly

10. **No Window ID in Mouse Event Handler**: ⚠️ **LOW PRIORITY** (Future Issue)
    - **Issue**: Mouse event handler comment mentions MouseEvent doesn't have WindowID field
    - **Problem**: For multi-window support (dual window display), window identification will be needed
    - **Location**: `cmd/spectrometer/internal/calibrate/camera.go` - mouse handler lines ~278-305
    - **Impact**: Currently single window, but will need window ID for dual window display feature
    - **Fix Required**: 
      - When implementing dual window display, verify window identification works correctly
      - May need to use window title or other mechanism to identify windows
      - Check if gocv marshaller supports window identification in event handlers

11. **Frame Rate Limiting**: ✅ **RESOLVED - Not an Issue**
    - **Issue**: Continuous capture loop runs at maximum speed
    - **Status**: Camera capturer naturally limits frame rate, no additional limiting needed
    - **Location**: `cmd/spectrometer/internal/calibrate/camera.go` - continuous loop line ~365
    - **Decision**: No fix needed - frame rate is naturally limited by camera capture speed

---

## Next Work Session Tasks (MUTABLE)

**CRITICAL**: Prioritize tasks in the queue, keep queue full, work on ONE task at a time. Update WORK.md before and after each task.

### Planned Next Steps (Prioritized)

1. **Phase 1 - Camera Calibration** (IN PROGRESS): ⭐ **HIGHEST PRIORITY** - Camera-based spectrometer calibration
   - [x] **Task**: Basic camera calibration command structure ✅
     - [x] Create `calibrate/camera.go` with `RunCameraCalibration()` ✅
     - [x] Integrate with `calibrate camera` command ✅
     - [x] Register source and destination flags ✅
   - [x] **Task**: Basic image capture and display ✅
     - [x] Capture frame from camera using source package ✅
     - [x] Display frame using destination package ✅
   - [x] **Task**: Basic strip bounding box detection ✅
     - [x] Threshold + contour detection algorithm ✅
     - [x] Draw bounding box on image ✅
   - [ ] **Task**: Enhanced strip detection algorithm
     - [ ] Support ±45 degrees max (no vertical strips)
     - [ ] Improve detection accuracy for different lighting conditions
     - [ ] Handle rotated strips (up to 45 degrees)
   - [ ] **Task**: Dual window display system
     - [ ] Main window: Camera capture with bounding box
     - [ ] Second window: Calculated spectrum with peaks and wavelengths
     - [ ] Frame structure with two tensors (camera + spectrum)
   - [ ] **Task**: Exposure controls on camera window
     - [ ] Exposure trackbar (on the right of main display)
     - [ ] Exposure label
     - [ ] Auto exposure checkbox (on the right of main display)
     - [ ] Integrate with camera source exposure control
   - [x] **Task**: Bounding box interaction (partial) ✅
     - [x] Continuous frame capture loop with state management ✅
     - [x] Fixed/unfixed state tracking (thread-safe) ✅
     - [x] Red color when not fixed, green when fixed ✅
     - [x] Flip state tracking ✅
     - [x] Store fixed bounding box state ✅
     - [x] Click on bounding box to fix bounding box ✅
     - [x] Right-click on bounding box to flip bounding box ✅
     - [x] Keyboard shortcuts: 'f' to fix, 'r' to reset, 'x' to flip ✅
   - [x] **Task**: Config integration for bounding box ✅
     - [x] Load bounding box from config if provided (during normal operation, use fixed bbox) ✅
     - [x] Save bounding box to config (store as part of calibration data) ✅
     - [x] Support fresh config (calibrate from scratch, detect new bbox) ✅
     - [x] Support existing config (recalibration, optionally update bbox or use existing) ✅
     - [x] Bounding box is part of calibration data: during normal operation it's always fixed ✅
     - [x] Helper functions: convert image.Rectangle ↔ SpectrumWindow ✅
     - [x] Command-line flags: `--config=path` and `--config-output=path` ✅
   - [ ] **Task**: Spectrum extraction from bounding box
     - [ ] Extract image region using bounding box (cut out pixels from bbox region)
     - [ ] Decode spectrum from extracted region (row averaging to get intensity per x coordinate)
     - [ ] Convert to SPD format (linearization based on x coordinate, then wavelength calibration)
     - [ ] Handle rotated strips (±45 degrees) - rotate extracted region to horizontal if needed
     - [ ] During calibration: Extract from detected bounding box
     - [ ] During normal operation: Extract from fixed bounding box loaded from config
   - [ ] **Task**: Reusable spectrum rendering (in `internal/render`)
     - [ ] Render spectrum graph with peaks
     - [ ] Mark calibration target wavelengths (default: Hg lines)
     - [ ] Support different calibration targets (Hg, Ar, Ne)
     - [ ] Make rendering reusable by different acquirers
   - [ ] **Task**: Keyboard commands for spectrum (in `internal/measure`)
     - [ ] "b" - show black spectrum (toggle)
     - [ ] "B" - FIX black spectrum (store current)
     - [ ] "r" - show reference spectrum (toggle)
     - [ ] "R" - FIX reference spectrum (store current)
     - [ ] "c" - show calibration spectrum (toggle)
     - [ ] "X" - show XYZ colorimetry
     - [ ] "L" - show LAB colorimetry
     - [ ] "A" - start averaging
     - [ ] Logic: if "b" or "r" toggled, show current + corresponding spectrum; otherwise apply to current
     - [ ] Logic: if "B" or "R" pressed, store measured spectrum into corresponding slot
   - [ ] **Task**: Config save/reload functionality
     - [ ] Save config with bounding box and calibration data
     - [ ] Reload config from file
     - [ ] Command-line argument for calibration target selection
   - [ ] **Task**: Calibration target database
     - [ ] Built-in Hg emission lines (default)
     - [ ] Built-in Ar emission lines
     - [ ] Built-in Ne emission lines
     - [ ] Support custom calibration targets

2. **Phase 0 - Render Module** (COMPLETED): ✅
   - [x] **Task**: Mark as in_progress ✅
   - [x] Read `cmd/display/destination` package API ✅
   - [x] Implement Delta E calculation (CIE76 formula) ✅
   - [x] Implement colorimetry formatting (XYZ, LAB, RGB HEX) ✅
   - [x] Implement Patch struct definition ✅
   - [x] **Task**: Implement rendering functions (requires gocv drawing APIs) ✅
     - [x] Read gocv drawing examples/APIs for Mat drawing ✅
     - [x] Implement spectrum graph rendering (wavelength vs. intensity plot) ✅
     - [x] Implement color swatch rendering (rectangle drawing) ✅
     - [x] Implement colorimetry overlay rendering (text overlay) ✅
     - [x] Implement patch comparison rendering (half/half patch display) ✅
   - [x] Mark as completed when done, verify implementation ✅
   - [x] **Task**: Implement patch loading and patch-based measurement ✅
     - [x] Patch loading from YAML/JSON/Proto ✅
     - [x] Integration with measure command (`--patches` flag) ✅
     - [x] Colorimetry calculation (XYZ, LAB, RGB) ✅
     - [x] Delta E calculation (CIE76) ✅
     - [x] Export patch results (CSV, JSON) ✅
     - [ ] Display patch comparison rendering (requires display integration - Phase 1+)
     - [ ] Spectrum overlay toggle (press "s" key) (requires keyboard event handling - Phase 1+)

2. **Phase 0 - Measure Command** (COMPLETED): ✅
   - [x] **Task**: Implement measure command with CR30 support ✅
     - [x] Device selection via `-device` flag ✅
     - [x] CR30 device initialization (`--port`, `--baud` flags) ✅
     - [x] Multiple readings support (`--readings=N`) ✅
     - [x] Integration with `Start()` callback pattern (`--button` flag) ✅
     - [x] Export functionality (CSV, JSON, Proto) ✅
     - [x] Patch-based measurement (`--patches=path`) ✅

3. **Config Validator** (COMPLETED): ✅
   - [x] **Task**: Implement config validator ✅
     - [x] Validation logic ✅
     - [x] Error handling and reporting ✅

4. **Phase 1 - Camera Calibration** (IN PROGRESS): ⭐ **CURRENT PRIORITY** - Camera-based spectrometer calibration
   
   **Task Group 1: Enhanced Display and Controls** (Priority: HIGH)
   - [x] **Task**: Dual window display system ✅
     - [x] Main window: Camera capture with bounding box (title: "Camera Calibration") ✅
     - [x] Second window: Calculated spectrum with peaks and wavelengths (title: "Spectrum") ✅
     - [x] Frame structure with two tensors: [0] camera capture with BB, [1] decoded spectrum ✅
     - [x] Continuous frame updates (loop reading from camera) ✅
   - [ ] **Task**: Exposure controls on camera window (BLOCKED: requires trackbar infrastructure)
     - **Status**: Blocked - gocv trackbar API needs to be implemented first
     - **Prerequisites**: 
       - Implement trackbar support in `x/marshaller/gocv` or use gocv's native `cv.CreateTrackbar()` if available
       - Expose camera controller from source interface or store unmarshaller reference
     - [ ] Exposure trackbar (positioned on the right side of main display)
     - [ ] Exposure label showing current value
     - [ ] Auto exposure checkbox (positioned on the right side of main display)
     - [ ] Integrate with camera source exposure control API (`types.CameraController`)
     - [ ] Update exposure in real-time when trackbar/checkbox changes
   
   **Task Group 2: Bounding Box Interaction** (Priority: HIGH)
   - [x] **Task**: Enhanced strip detection algorithm ✅
     - [x] Support ±45 degrees max (no vertical strips) ✅
     - [x] Improve detection accuracy for different lighting conditions (adaptive thresholding, morphological operations) ✅
     - [x] Handle rotated strips (up to 45 degrees) ✅
     - [x] Filter detections by aspect ratio and orientation ✅
   - [x] **Task**: Bounding box interaction and state management ✅
     - [x] Continuous frame capture loop with state management ✅
     - [x] Fixed/unfixed state tracking (thread-safe) ✅
     - [x] Red color when bounding box is not fixed (detected but not confirmed) ✅
     - [x] Green color when bounding box is fixed (user confirmed) ✅
     - [x] Store fixed bounding box coordinates and flip state ✅
     - [x] Visual feedback for fixed vs unfixed state ✅
     - [x] Click on camera window to fix bounding box ✅ (mouse callbacks implemented)
     - [x] Right-click to flip bounding box horizontally ✅ (mouse callbacks implemented)
   
   **Task Group 3: Config Integration** (Priority: MEDIUM)
   - [x] **Task**: Config loading and saving for bounding box ✅
     - [x] Load bounding box from config if provided (read from `types.spectrometer.SpectrometerConfiguration`) ✅
     - [x] Save bounding box to config (write to config structure) ✅
     - [x] Support fresh config workflow (calibrate from scratch, create new config) ✅
     - [x] Support existing config workflow (recalibration, load existing bounding box) ✅
     - [x] Command-line argument for config file path (`--config=path`) ✅
     - [x] Helper functions: convert image.Rectangle ↔ SpectrumWindow ✅
     - [x] Command-line argument for calibration target selection (`--target=hg|ar|ne`) ✅
   - [x] **Task**: Fix calibration issues found during code review (Priority: HIGH) ✅
     - [x] **Issue #1 - HIGH**: Fix flip state save/load to config ✅
       - [x] Add `bool flipped = 4;` field to `SpectrumWindow` proto message in `proto/types/spectrometer/config.proto` ✅
       - [x] Regenerate proto files (`make proto`) ✅
       - [x] Update `rectangleToSpectrumWindow()` to include flip state in conversion ✅
       - [x] Update config load (lines ~250-262) to restore flip state from `cfg.Window.Flipped` ✅
       - [x] Add `SetFixedWithAngleAndFlip()` method or update existing method to restore flip state ✅
       - [ ] Test: Save config with flipped state, reload and verify flip state is restored
     - [x] **Issue #2 - MEDIUM**: Fix ESC key context cancellation ✅
       - [x] Create cancelable context with `context.WithCancel()` at start of `RunCameraCalibration()` ✅
       - [x] Pass cancel function via `gocv.WithCancel(cancelFunc)` option to display sink (line ~348) ✅
       - [x] Verify display sink properly cancels context when keyboard handler returns false ✅
       - [ ] Test: Press ESC key and verify main loop exits cleanly
     - [x] **Issue #3 - MEDIUM**: Fix config save race condition ✅
       - [x] Replace `configSaved` bool with `sync/atomic.Bool` for thread-safe access ✅
       - [ ] Test: Rapidly fix/unfix bounding box multiple times and verify only one save occurs
     - [x] **Issue #4 - MEDIUM**: Fix bounding box extension Y position for rotated strips ✅
       - [x] Update `detectStripBoundingBox()` line ~624 to use center Y instead of Min.Y ✅
       - [x] Calculate center Y: `centerY := (detectedRect.Min.Y + detectedRect.Max.Y) / 2` ✅
       - [x] Calculate height: `height := detectedRect.Dy()` ✅
       - [x] Extend symmetrically: `Min: image.Pt(0, centerY - height/2)`, `Max: image.Pt(imgWidth, centerY + height/2)` ✅
       - [ ] Test: Calibrate with rotated strip and verify extended bounding box is centered correctly
     - [x] **Issue #5 - MEDIUM**: Add height validation after bounding box extension ✅
       - [x] Add validation: height should be < 50% of image height (or reasonable limit like 500 pixels) ✅
       - [x] Add validation: Y position should have reasonable margins (not at very top/bottom) ✅
       - [x] Log warning if bounding box seems unusual (height too large, position at edges) ✅
       - [x] Location: `detectStripBoundingBox()` after line ~640 ✅
       - [ ] Test: Verify invalid bounding boxes are rejected or logged with warnings
     - [ ] **Issue #6 - LOW**: Move config save to separate goroutine (optional)
       - [ ] Use channel to signal when config save is needed
       - [ ] Save config in separate goroutine to avoid blocking main loop
       - [ ] Ensure save completes before exit
       - [ ] Test: Verify frames aren't dropped during config save
     - [ ] **Issue #7 - LOW**: Add retry logic for config save failures
       - [ ] Add retry logic with exponential backoff for transient errors
       - [ ] Or: Retry save periodically if initial save failed
       - [ ] Or: Queue save and retry on next frame if save failed
       - [ ] Test: Simulate file lock error and verify retry works
     - [ ] **Issue #8 - LOW**: Review and improve error context wrapping
       - [ ] Review all error returns in `camera.go`
       - [ ] Ensure all errors use `fmt.Errorf("...: %w", err)` for proper error wrapping
       - [ ] Add context to errors that currently lack sufficient information
       - [ ] Test: Verify error messages have sufficient context for debugging
   
   **Task Group 4: Spectrum Extraction** (Priority: HIGH)
   - [x] **Task**: Extract spectrum from bounding box region ✅
     - [x] Extract image region using bounding box coordinates ✅
     - [x] Handle rotated bounding boxes (±45 degrees) ✅
     - [x] Rotate extracted region to horizontal if needed ✅
     - [x] Average rows within bounding box to get intensity vector ✅
     - [x] Convert intensity vector to SPD format (wavelengths + values) ✅
     - [x] Handle flipped images (apply horizontal flip if bounding box was flipped) ✅
   
   **Task Group 5: Reusable Spectrum Rendering** (Priority: HIGH)
   - [x] **Task**: Enhanced spectrum rendering in `internal/render` ✅
     - [x] Render spectrum graph with detected peaks (use `colorscience.SPD.Peaks()`) ✅
     - [x] Mark calibration target wavelengths on spectrum (default: Hg lines) ✅
     - [x] Support different calibration targets (Hg, Ar, Ne) - configurable ✅
     - [x] Draw vertical lines at calibration target wavelengths ✅
     - [x] Label calibration wavelengths on spectrum ✅
     - [x] Make rendering reusable by different acquirers (camera, CR30, etc.) ✅
     - [x] Render to gocv.Mat for display in second window ✅
   
   **Task Group 6: Keyboard Commands** (Priority: MEDIUM)
   - [ ] **Task**: Keyboard commands for spectrum (implement in `internal/measure`)
     - [ ] "b" - toggle show black spectrum (display current + black overlay)
     - [ ] "B" - FIX black spectrum (store current measured spectrum as black reference)
     - [ ] "r" - toggle show reference spectrum (display current + reference overlay)
     - [ ] "R" - FIX reference spectrum (store current measured spectrum as reference)
     - [ ] "c" - toggle show calibration spectrum (display calibration target wavelengths)
     - [ ] "X" - toggle show XYZ colorimetry overlay
     - [ ] "L" - toggle show LAB colorimetry overlay
     - [ ] "A" - start/stop averaging mode
     - [ ] Logic: if "b" or "r" toggled ON, show current spectrum + corresponding spectrum overlay
     - [ ] Logic: if "b" or "r" toggled OFF, apply corresponding spectrum to current (subtract black, normalize by reference)
     - [ ] Logic: if "B" or "R" pressed, store current measured spectrum into corresponding slot
     - [ ] Handle keyboard events from display window (integrate with destination event handling)
   
   **Task Group 7: Calibration Target Database** (Priority: MEDIUM) - **MOSTLY COMPLETED** ✅
   - [x] **Task**: Built-in calibration target database ✅
     - [x] Hg (Mercury) emission lines: 405.4, 436.6, 546.1, 577.0, 579.1, 623.4 nm (default) ✅
     - [x] Ar (Argon) emission lines: 415.9, 427.2, 451.1, 459.0, 514.5 nm ✅
     - [x] Ne (Neon) emission lines: 540.1, 585.2, 588.2, 594.5, 603.0, 616.4 nm ✅
     - [x] Load target by name or command-line argument (`--target=hg|ar|ne`) ✅
     - [ ] Support custom calibration targets (user-provided wavelength list) - TODO (lower priority)
   
   **Implementation Order**:
   1. Enhanced strip detection (±45 degrees) ✅ **COMPLETED**
   2. Dual window display system ✅ **COMPLETED**
   3. Bounding box interaction (click to fix, right-click to flip, color coding) ✅ **COMPLETED** (mouse callbacks already work)
   4. Spectrum extraction from bounding box ✅ **COMPLETED**
   5. Reusable spectrum rendering with calibration targets ✅ **COMPLETED**
   6. Exposure controls (BLOCKED: requires trackbar infrastructure)
   7. Config integration ✅ **COMPLETED**
   8. Keyboard commands (TODO)
   9. Calibration target database ✅ **MOSTLY COMPLETED** (built-in targets + command-line arg implemented, custom targets pending)

5. **Phase 1 - Proto Verification** (Pending):
   - [ ] Verify generated Go code compiles correctly
   - [ ] Integration testing

---

## Potential Issues (IMMUTABLE)

### Technical Risks

1. **Filter Implementation**:
   - **Risk**: Savitzky-Golay coefficient calculation complexity
   - **Mitigation**: Use established algorithms from literature, verify with reference implementations
   - **Risk**: Median filter performance with large windows
   - **Mitigation**: Use efficient partial sorting algorithms (quickselect)

2. **Config Format Detection**:
   - **Risk**: Ambiguous file extensions (e.g., `.pb` vs `.proto`)
   - **Mitigation**: Support both extensions, prioritize `--output` flag if provided

3. **CR30 Integration**:
   - **Risk**: Device API changes or compatibility issues
   - **Mitigation**: Test with actual device, handle errors gracefully

4. **Rendering Performance**:
   - **Risk**: Real-time rendering may be slow
   - **Mitigation**: Profile early, optimize critical paths, use efficient rendering algorithms

### Code Quality Risks

1. **Type Safety**:
   - **Risk**: Incorrect type casting may cause runtime panics
   - **Mitigation**: Write comprehensive unit tests with `testify`, test type assertions

2. **Code Duplication**:
   - **Risk**: Repeating similar code patterns across modules
   - **Mitigation**: Extract common functionality, use composition

3. **Not Using Existing Packages**:
   - **Risk**: Implementing operations that `mat/vec/tensor/dsp/filter` already provide
   - **Mitigation**: Read package documentation thoroughly before implementing

---

## Progress Summary

**Overall Progress**: **60%** (Filters ✅, CLI structure ✅, Config loader/saver ✅, Cameras command ✅, Ports command ✅, Acquirer framework ✅ with Start/Stop callbacks, Render module ✅, Measure command ✅ with export and button support, Patch measurement ✅ works with any acquirer, Phase 0 ✅ COMPLETE, CSV Marshaller ✅ COMPLETE - Phase 9, Phase 1 Camera Calibration: Dual window ✅, Spectrum extraction ✅, Enhanced rendering with peaks/targets ✅)

**Next Milestone**: Phase 0 (CR30 Device Support & Framework) - ✅ **COMPLETE** (100%)

**Blockers**: None currently

**Dependencies Resolved**: Proto definitions complete

---

## SPEC/PLAN Reading Guide

### Before Implementing Filters
- ✅ Read `x/math/filter/SPEC.md`
- ✅ Read `x/math/filter/ma/ma.go` (reference implementation)
- ✅ Read `x/math/vec/vec.go` (vector operations)
- ✅ Read `x/math/mat/mat.go` (matrix operations)

### Before Implementing Config
- ✅ Read `cmd/spectrometer/internal/config/SPEC.md`
- ✅ Read `cmd/spectrometer/internal/config/PLAN.md`
- [ ] Read `x/marshaller/yaml/marshaller.go` (reference)
- [ ] Read `x/marshaller/json/marshaller.go` (reference)
- [ ] Read `x/marshaller/proto/marshaller.go` (reference)

### Before Implementing CR30 Support
- ✅ Read `cmd/spectrometer/internal/acquirer/SPEC.md`
- ✅ Read `cmd/spectrometer/internal/acquirer/PLAN.md`
- ✅ Read `cmd/spectrometer/internal/render/SPEC.md`
- ✅ Read `cmd/spectrometer/internal/render/PLAN.md`
- [ ] Read `cmd/cr30/main.go` (CR30 device usage)
- [ ] Read `cmd/cr30/display.go` (rendering patterns)
- [ ] Read `x/devices/cr30` package documentation

### Before Updating SPEC/PLAN
- Always read the existing SPEC.md and PLAN.md before making changes
- Update progress tracking in PLAN.md after completing tasks
- Mark implemented features in SPEC.md with checkboxes

