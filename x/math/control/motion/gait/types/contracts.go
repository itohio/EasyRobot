package gaittypes

import (
	"context"
	"time"

	vec "github.com/itohio/EasyRobot/x/math/vec"
)

// TerrainMode enumerates the level of terrain awareness available to planners.
type TerrainMode uint8

const (
	// TerrainModeNone means no terrain feedback; the support planner leaves the touchdown target height unchanged.
	TerrainModeNone TerrainMode = iota
	// TerrainModeHeights means the TerrainProvider supplies footprint heights; the support planner sets the touchdown height to the sampled height plus the profile's touchdown clearance.
	TerrainModeHeights
	// TerrainModeContactOnly means only contact feedback is available; the support planner uses the observed contact height, plus touchdown clearance, when the request carries one.
	TerrainModeContactOnly
)

// PlannerFeature documents optional planner capabilities that callers can query.
type PlannerFeature string

const (
	// FeaturePresetSwitching is the feature key "preset_switching"; no planner in this repo reports it.
	FeaturePresetSwitching PlannerFeature = "preset_switching"
	// FeatureOrientationBlend is the feature key "orientation_blend"; the support path planner reports it.
	FeatureOrientationBlend PlannerFeature = "orientation_blend"
	// FeatureTerrainAware is the feature key "terrain_aware"; the support path planner reports it as true only when a terrain provider is configured.
	FeatureTerrainAware PlannerFeature = "terrain_aware"
	// FeatureVariableTimestep is the feature key "variable_timestep"; the rigid-body and support path planners report it.
	FeatureVariableTimestep PlannerFeature = "variable_timestep"
	// FeaturePreview is the feature key "preview"; no planner in this repo reports it.
	FeaturePreview PlannerFeature = "preview"
)

// FeatureSet captures the capabilities exposed by a planner implementation.
type FeatureSet map[PlannerFeature]bool

// PhaseMode enumerates the supported leg path sub-phases.
type PhaseMode uint8

const (
	// PhaseUnknown is the zero value, meaning no phase set; the support planner rejects it as "phase mode required".
	PhaseUnknown PhaseMode = iota
	// PhaseLift is the first part of the swing, where the foot leaves the ground.
	PhaseLift
	// PhaseSwing is the middle part of the swing between lift and touchdown.
	PhaseSwing
	// PhaseTouchdown is the last part of the swing, where the foot lands; the support planner resolves the landing target (and terrain height) in this phase.
	PhaseTouchdown
	// PhaseSupport is the stance phase, with the foot on the ground.
	PhaseSupport
)

// PhaseState conveys the leg's current sub-phase and progress within that phase.
type PhaseState struct {
	Mode     PhaseMode
	Progress float32 // Normalized progress [0,1] within the current sub-phase.
}

// EndpointPose captures desired endpoint kinematics.
type EndpointPose struct {
	Position    vec.Vector3D
	Orientation *vec.Quaternion // Optional; nil keeps previous orientation.
}

// FootState represents the planner output for a leg endpoint.
type FootState struct {
	Pose          EndpointPose
	Velocity      vec.Vector3D
	Contact       bool
	Phase         PhaseMode
	PhaseProgress float32
	Timestamp     time.Time
}

// SupportObservations carries sensor feedback relevant to the support planner.
type SupportObservations struct {
	ContactDetected bool
	ContactHeight   *float32
}

// SupportUpdateRequest groups the inputs required for a support planner update.
type SupportUpdateRequest struct {
	LegID        string
	DesiredPose  EndpointPose
	Phase        PhaseState
	Timestamp    time.Time
	Delta        time.Duration
	Observations SupportObservations
}

// SupportProfile defines default clearances and behaviors for sub-phases.
// Heights are in metres, relative to the foot's own lift-off and foothold heights;
// they do not stack.
type SupportProfile struct {
	// LiftHeight is the vertical lift-off (and touchdown approach) segment: the foot
	// rises this far before moving horizontally and descends this far onto the foothold.
	LiftHeight float32
	// SwingHeight is the swing apex above the higher of lift-off and foothold height.
	SwingHeight float32
	// TouchdownClearance is added to the touchdown target height. Normalize clamps it
	// to at most LiftHeight: the swing ends LiftHeight above the foothold, so a larger
	// clearance would make the foot rise during touchdown.
	TouchdownClearance float32
	SupportBlend       float32
}

// PathShape interpolates endpoint poses along a phase-specific curve.
type PathShape interface {
	Interpolate(start, target EndpointPose, t float32) EndpointPose
}

// Normalize coerces the profile values into valid ranges.
func (profile SupportProfile) Normalize() SupportProfile {
	if profile.LiftHeight < 0 {
		profile.LiftHeight = 0
	}
	if profile.SwingHeight < 0 {
		profile.SwingHeight = 0
	}
	if profile.LiftHeight > profile.SwingHeight {
		profile.LiftHeight = profile.SwingHeight
	}
	if profile.TouchdownClearance > profile.LiftHeight {
		profile.TouchdownClearance = profile.LiftHeight
	}
	if profile.SupportBlend < 0 {
		profile.SupportBlend = 0
	}
	if profile.SupportBlend > 1 {
		profile.SupportBlend = 1
	}
	return profile
}

// TerrainSample conveys surface data under the foot.
type TerrainSample struct {
	Position   vec.Vector3D
	Height     float32
	Normal     vec.Vector3D
	Confidence float32
	Contact    bool
	Timestamp  time.Time
}

// TerrainProvider supplies terrain feedback to planners.
type TerrainProvider interface {
	Mode() TerrainMode
	SampleFootprint(ctx context.Context, legID string, estimate vec.Vector3D) (TerrainSample, error)
}

// SupportEndpointPlanner defines the contract for support endpoint planners.
type SupportEndpointPlanner interface {
	Update(ctx context.Context, req SupportUpdateRequest) (FootState, error)
	Features() FeatureSet
}

// RigidBodyCommand encapsulates desired body motion.
type RigidBodyCommand struct {
	LinearVelocity  vec.Vector3D
	AngularVelocity vec.Vector3D
}

// RigidBodyState captures the pose estimate for the body.
type RigidBodyState struct {
	Position vec.Vector3D
	Rotation vec.Quaternion
	Twist    RigidBodyCommand
	Time     time.Time
}

// RigidBodyPlanner describes rigid body forward/backward kinematics contract.
type RigidBodyPlanner interface {
	Advance(ctx context.Context, cmd RigidBodyCommand, dt time.Duration) (RigidBodyState, error)
	EstimateFromEndpoints(ctx context.Context, feet map[string]FootState) (RigidBodyState, error)
	Features() FeatureSet
}

// GaitTemplate is a declarative description of gait timing. gait/scheduler.NewFromTemplate
// turns CycleTime, PhaseMap and DutyCycles into a running phase scheduler.
type GaitTemplate struct {
	ID        string
	CycleTime time.Duration
	// PhaseMap is each role's touchdown phase offset in [0,1): the role is in stance
	// while (φ − offset) mod 1 < duty.
	PhaseMap map[string]float32
	// DutyCycles is each role's duty factor (stance fraction of the cycle) in (0,1).
	DutyCycles      map[string]float32
	ContactSequence []string
	SwingProfile    map[string]SupportProfile
	TransitionHints map[string]time.Duration
}

// LegRoleBinding maps template leg roles to physical leg identifiers.
type LegRoleBinding struct {
	Role    string
	LegIDs  []string
	Weights []float32
}

// GaitInstance is the runtime binding of a template to a robot.
type GaitInstance struct {
	Template   GaitTemplate
	Bindings   []LegRoleBinding
	Phase      float32
	Features   FeatureSet
	LastUpdate time.Time
}

// TransitionPolicy enumerates gait switch strategies.
type TransitionPolicy uint8

const (
	// TransitionImmediate asks GaitScheduler.SetTarget to switch gait at once. Nothing in this repository reads
	// TransitionPolicy, so the behaviour is whatever a GaitScheduler implementation chooses.
	TransitionImmediate TransitionPolicy = iota
	// TransitionCompleteCycle asks to switch after the current gait cycle completes; no implementation in this
	// repository interprets it.
	TransitionCompleteCycle
	// TransitionAtNextSupport asks to switch at the next support phase; no implementation in this repository
	// interprets it.
	TransitionAtNextSupport
)

// GaitScheduler coordinates gait transitions.
type GaitScheduler interface {
	Active() GaitInstance
	SetTarget(templateID string, policy TransitionPolicy) error
	Tick(ctx context.Context, now time.Time) (GaitInstance, error)
}
