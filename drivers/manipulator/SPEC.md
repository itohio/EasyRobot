# Manipulator Driver Specification

## Purpose

The manipulator driver is designed to test manipulator **backwards (inverse) kinematics** on embedded hardware. It provides three build variants:

1. **Raw Mode**: Direct joint angle control (no kinematics)
2. **Planar Mode**: Planar kinematics - receives end effector position, calculates joint angles using planar inverse kinematics
3. **DH Mode**: Denavit-Hartenberg kinematics - receives end effector position, calculates joint angles using DH inverse kinematics

## Build Variants

### Raw Mode (Default)
- **Build tags**: `sam,xiao` (no additional tags)
- **Intent path**: `easyrobot.manipulator.raw`
- **Control**: Direct joint angle targets (degrees)
- **Use case**: Testing servo motors without kinematics calculations

### Planar Mode
- **Build tags**: `sam,xiao,planar`
- **Intent path**: `easyrobot.manipulator.planar`
- **Control**: End effector position target (3D position, optional orientation)
- **Kinematics**: Planar inverse kinematics calculates joint angles
- **Use case**: Testing planar manipulators where all joints lie in a single plane

### DH Mode
- **Build tags**: `sam,xiao,dh`
- **Intent path**: `easyrobot.manipulator.dh`
- **Control**: End effector position target (3D position with orientation)
- **Kinematics**: Denavit-Hartenberg inverse kinematics calculates joint angles
- **Use case**: Testing general 3D manipulators using DH parameters

## Build Commands

```bash
# Raw mode (default)
tinygo flash -target=xiao ./drivers/manipulator

# Planar mode
tinygo flash -target=xiao -tags planar ./drivers/manipulator

# DH mode
tinygo flash -target=xiao -tags dh ./drivers/manipulator
```

## Architecture

The manipulator system consists of two programs working in tandem:

### Driver Program (`drivers/manipulator/`)
- Runs on XIAO embedded board
- Controls servo motors
- Implements inverse kinematics (planar/dh modes)
- Publishes state via DNDM Intent
- Receives config and target commands via DNDM Interest
- Connects as a dndm edge (`drivers/manipulator/link.Open`, dndm `edge`): no Router and no Container on the board. Its goroutines
  are the link reader, the registration renewal and one for each route the host registers (5 with the client's three routes);
  `Send` never waits and returns `ErrNoInterest` until the client has subscribed to the state. The client is unchanged. When the link closes (the client unplugged or rebooted) the
  loop ends (`link.ErrClosed`), `main` returns as on any other failure, the servos keep their last pulse and the LED blinks; a
  message of the wrong type is dropped and counted.

### Client Program (`cmd/manipulator/`)
- Runs on host computer
- Connects to XIAO board via serial
- Subscribes to state via DNDM Interest
- Sends config and target commands via DNDM Intent
- Provides interactive command interface

## DNDM Communication

### Intent/Interest Pattern

**Driver (XIAO Board)**:
- **Intent** (Publisher): `easyrobot.manipulator.{mode}` → Publishes `ManipulatorState`
- **Interest** (Subscriber): `easyrobot.manipulator.{mode}.config` → Receives `ManipulatorConfig`
- **Interest** (Subscriber): `easyrobot.manipulator.{mode}.target` → Receives `ManipulatorTarget`

**Client (Host Computer)**:
- **Interest** (Subscriber): `easyrobot.manipulator.{mode}` → Receives `ManipulatorState`
- **Intent** (Publisher): `easyrobot.manipulator.{mode}.config` → Sends `ManipulatorConfig`
- **Intent** (Publisher): `easyrobot.manipulator.{mode}.target` → Sends `ManipulatorTarget`

### Intent Paths
The driver declares intent based on build mode:
- Raw: `easyrobot.manipulator.raw`
- Planar: `easyrobot.manipulator.planar`
- DH: `easyrobot.manipulator.dh`

### Topics

#### State Publisher
All modes publish state on: `easyrobot.manipulator.{mode}`

**Message**: `types.control.ManipulatorState`
- `joint_angles`: Current joint angles (degrees)
- `joint_velocities`: Current joint velocities (degrees/sec)
- `timestamp`: Timestamp in nanoseconds

#### Config Consumer
All modes subscribe to: `easyrobot.manipulator.{mode}.config`

**Message**: `types.control.ManipulatorConfig`
- `motors`: Motor configurations (always required)
- `joints`: Joint kinematics configuration (required for planar/dh modes, ignored in raw mode)
- `motion`: Motion constraints per joint; `max_speed`, `max_acceleration` and `max_jerk` of each entry are the joint's limits (see Motion Control)

#### Target Consumer
All modes subscribe to: `easyrobot.manipulator.{mode}.target`

**Message**: `types.control.ManipulatorTarget`

**For Raw Mode**:
- Uses `joint_angles` field (degrees)

**For Planar/DH Modes**:
- Uses `end_effector_position` field (3D position in meters)
- Uses `end_effector_orientation` field (quaternion, optional for planar, required for DH)

**How the joints get there** (all modes; see Motion Control): the optional `mode`, `duration_ms` and `curve` fields. A target that sets none of them is a TRACK target, exactly as before.

## Control Flow

### Raw Mode
1. Receive `ManipulatorConfig` → Configure motors
2. Receive `ManipulatorTarget` with `joint_angles` → Set motion targets directly
3. Motion controller updates servo positions
4. Publish `ManipulatorState` with current joint angles

### Planar/DH Modes
1. Receive `ManipulatorConfig` with `joints` → Configure motors and initialize kinematics
2. Receive `ManipulatorTarget` with `end_effector_position` → Calculate joint angles using inverse kinematics
3. Set calculated joint angles as motion targets
4. Motion controller updates servo positions
5. Publish `ManipulatorState` with current joint angles

## Hardware

### Supported Hardware
- **Platform**: Seeed Studio XIAO SAMD21 and XIAO RP2040 (`-target=xiao`, `-target=xiao-rp2040`)
- **Interface**: USB serial for DNDM communication
- **Motors**: 3 servo motors on pads D8, D9, D10 (wiring: `WIRING.md`)
- **Pads**: the host config names pads; `board_samd21.go` and `board_rp2040.go` hold each board's pad → chip-pin table (`x/devices/xiao/pads.go`). A config that names no pad is refused.

### Pin Configuration
| Motor | Pad | SAMD21 | RP2040 |
|---|---|---|---|
| 0 | D8 | PA07 (TCC1) | GPIO2 (PWM slice 1 A) |
| 1 | D9 | PA05 (TCC0) | GPIO4 (PWM slice 2 A) |
| 2 | D10 | PA06 (TCC1) | GPIO3 (PWM slice 1 B) |

## Motion Control

All modes use VAJ (Velocity-Acceleration-Jerk) motion profiles for smooth motion:
- Motion profiles are created per joint, from the host's `motion` limits (`max_speed`, `max_acceleration`, `max_jerk` of entry i for joint i; the profile has one deceleration limit, so `max_deceleration` and the turn fields are not used)
- No `motion`, or a nil or all-zero entry, keeps the defaults: 100 deg/s velocity, 100 deg/s² acceleration, 100 deg/s³ jerk (`limits.DefaultSpeed` and its siblings)
- A config whose limits are zero in one field of a filled entry, negative, NaN or infinite, or whose `motion` count differs from the motors (and is not zero), is refused whole with a logged error: the profile would never move or have no limit (`x/math/control/motion/vaj1d.go`, "Limits"). The arm keeps its previous configuration
- The mapping is `drivers/manipulator/limits`, which has host tests
- TRACK update rate: 100 ms (10 Hz)

### Move modes

A target's `mode` field picks how the joints get to it. It works the same in every build: in the planar and DH builds the end effector position is turned into joint angles first, and the mode then moves the joints.

| `mode` | What the joints do |
|---|---|
| `TRACK` (0, absent) | Follow the target through the VAJ profile and the host's limits, at the driver's own timing. Today's behaviour. |
| `TIMED` | All joints move together to the target in `duration_ms` milliseconds along `curve`, and arrive at the same instant. |
| `DIRECT` | Reserved for a later step. A target that names it is refused and logged. |

An unknown `mode` (a newer host) is refused and logged, and nothing changes.

**TIMED rules:**
- `duration_ms` must be above zero, and every angle finite; a command that breaks either is refused and logged.
- `curve` is one of `MINIMUM_JERK` (0, the default when absent), `LINEAR`, `SMOOTH_STEP`, `COSINE`, `IN_QUAD`, `OUT_QUAD`, `IN_OUT_QUAD`, `IN_CUBIC`, `OUT_CUBIC`, `IN_OUT_CUBIC`.
- **Over-limit moves are refused and logged, never lengthened.** For each joint the peak speed is `|distance| x the curve's steepest slope / duration`, and it must not pass the joint's speed limit (the host's `max_speed`, or 100 deg/s when none was sent). The steepest slopes are the named table in `timed/move.go` (MinimumJerk 1.875, Linear 1, SmoothStep 1.5, Cosine pi/2, the quad curves 2, the cubic curves 3). A peak exactly at the limit is allowed. A refused command changes nothing, and a move already running goes on.
- The move starts from where each joint is now. A new TIMED command mid-move restarts from the joint's current angle; the speed it had is dropped, a small jolt, so for targets that change often TRACK is the better mode.
- A TRACK target that arrives mid-move takes over: the profile carries on from the move's last angle and speed and brakes smoothly.
- A new `config` ends a running move where it is.

### Loop rates

The driver's loop ticks every 20 ms (`timed.TimedPeriod`, 50 Hz, the servo PWM frame). A TIMED move is stepped on every tick. TRACK (VAJ1D) and the `ManipulatorState` message run on every 5th tick (`timed.TrackEvery`), 10 Hz as before, and VAJ1D is not updated while a TIMED move runs. The TIMED path is float32 only and allocates nothing (`testing.AllocsPerRun` = 0 for `Controller.Step` and `Begin`); the tick period assumes the loop keeps up, and a late tick makes the move take that much longer, never end early.


## Kinematics Integration

### Planar Kinematics
- **Package**: `x/math/control/kinematics/joints/planar`
- **Configuration**: `types.control.kinematics.JointsConfig` with `planar_joints`
- **Inverse Kinematics**: Calculates joint angles from end effector position in XZ plane
- **Forward Kinematics**: (Optional) Validates IK solutions

### DH Kinematics
- **Package**: `x/math/control/kinematics/joints/dh`
- **Configuration**: `types.control.kinematics.JointsConfig` with `dh_params`
- **Inverse Kinematics**: Calculates joint angles from end effector pose (position + orientation)
- **Forward Kinematics**: (Optional) Validates IK solutions

## Proto Definitions

See `proto/types/control/manipulator.proto`:
- `MotorConfig`: Single servo motor configuration
- `ManipulatorConfig`: Full manipulator configuration
- `ManipulatorTarget`: Target (joint angles or end effector position), and how to get there (`mode`, `duration_ms`, `curve`)
- `ManipulatorState`: Current state

## Client Usage

### Build and Run Client

```bash
cd cmd/manipulator
go build
./manipulator --help
```

### Client Flags

- `--port <path>`: Serial port path (default: `/dev/ttyACM0`)
- `--baud <rate>`: Serial baud rate (default: `115200`)
- `--mode <mode>`: Build mode: `raw`, `planar`, or `dh` (default: `raw`)
- `--list`: List available serial ports
- `--help`: Show help message

### Client Commands

**Interactive Mode**:
- `config`: Send manipulator configuration (motors, kinematics, motion constraints)
- `target <joint1> [joint2] [joint3]`: Set joint angle targets in degrees (raw mode only)
- `timed <ms> <curve|-> <joint1> [joint2] [joint3]`: Move all joints to the angles in `<ms>` milliseconds along a curve (`-` is `minimum_jerk`); a move faster than a joint's limit is refused by the driver (raw mode only)
- `pose <x> <y> <z> [w x y z]`: Set end effector pose (planar/dh modes only)
  - Position: x, y, z in meters
  - Orientation: quaternion [w, x, y, z] (optional for planar, required for dh)
- `state`: Show last received state from driver
- `quit`: Exit client

### Example Usage

```bash
# Raw mode - direct joint control
./manipulator --mode raw --port /dev/ttyACM0
> config
> target 45 0 -45
> timed 2000 - 0 0 0

# Planar mode - end effector position control
./manipulator --mode planar --port /dev/ttyACM0
> config
> pose 0.1 0.0 0.15

# DH mode - end effector pose control (with orientation)
./manipulator --mode dh --port /dev/ttyACM0
> config
> pose 0.1 0.0 0.15 1.0 0.0 0.0 0.0
```

## Testing Inverse Kinematics

The primary purpose is to test backwards (inverse) kinematics:

1. **Planar Mode**:
   - Client sends end effector position target via `pose` command
   - Driver calculates joint angles using planar IK
   - Joints move to calculated positions
   - Driver publishes state, client displays it
   - Verify end effector reaches target position

2. **DH Mode**:
   - Client sends end effector pose target (position + orientation) via `pose` command
   - Driver calculates joint angles using DH IK
   - Joints move to calculated positions
   - Driver publishes state, client displays it
   - Verify end effector reaches target pose

## Dependencies

### Required (TinyGo Compatible)
- `github.com/itohio/dndm` - DNDM communication framework
- `tinygo.org/x/drivers` - TinyGo hardware drivers

### Required (To Be Migrated)
- `github.com/itohio/EasyRobot/x/devices/servos` - Servo motor control (currently using `pkg/control/actuator/servos`)
- `github.com/itohio/EasyRobot/x/math/control/kinematics/joints/planar` - Planar kinematics (integration pending)
- `github.com/itohio/EasyRobot/x/math/control/kinematics/joints/dh` - DH kinematics (integration pending)

### Already Using
- `github.com/itohio/EasyRobot/x/math/control/motion` - VAJ motion profiles
- `github.com/itohio/EasyRobot/types/control` - Proto types

## TODOs

1. Migrate servo controls from `pkg/control/actuator/servos` to `x/devices/servos`
2. Integrate planar kinematics from `x/math/control/kinematics/joints/planar`
3. Integrate DH kinematics from `x/math/control/kinematics/joints/dh`
4. Add forward kinematics validation (optional)
5. Handle workspace limits and unreachable targets
6. Add error reporting for IK failures

## Design Principles

- **Build-time selection**: Kinematics mode selected at compile time via build tags (driver) or flags (client)
- **Separation of concerns**: Motion control (VAJ) separate from kinematics
- **Proto-driven communication**: All messages use proto definitions
- **DNDM-based**: Uses DNDM for distributed communication via Intent/Interest pattern
- **Intent-based routing**: Different intent paths for different modes
- **Client-server architecture**: Client on host, driver on embedded device, communicate via serial DNDM
- **Interactive testing**: Client provides interactive commands for testing inverse kinematics

