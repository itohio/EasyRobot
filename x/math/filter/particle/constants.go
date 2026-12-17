package particle

// The named constants of SPEC.md. Each says where to use it, its value, why and the source.

// ResampleESS is the default resampling threshold: resample when the effective sample size drops below this fraction of N
// (half of the particles effectively alive). Use it unless a filter must resample more often (noisy sensor, small N). The
// conventional choice: Arulampalam, Maskell, Gordon, Clapp, "A tutorial on particle filters", 2002.
const ResampleESS float32 = 0.5

// ParticlesCorridor1D is N for one forward ToF beam against a 1-D map with look-alike features (a corridor with obstacles).
// Use it as the start for 1-D localisation. 500 and not the desk's 200: at 200 some seeds lock onto a wrong alias (SPEC.md,
// decision D1; measured on the step-1 sketch: p95 error 3.3 m at 200, 3.5 cm at 500).
const ParticlesCorridor1D = 500

// ParticlesRoom2D is N for a pose (x, y, heading) in a room with 18 lidar beams (the 2-D step). Assumption within the range of
// ROS amcl (min 100, max 5000).
const ParticlesRoom2D = 300

// ParticlesGlobal2D is N when the robot may be anywhere on the map (global localisation, kidnapped). Assumption within Nav2
// amcl's 500 to 2000.
const ParticlesGlobal2D = 1000

// SigmaToF is the sigma, in metres, of the sensor model for a VL53L0X: the datasheet's 49 mm (sqrt of
// bocpd.BetaVL53L0XIndoor33ms, DS11555) times 1.4 for map error and multipath. The 1.4 is an assumption. It is also the default
// Sigma of the built-in weight models.
const SigmaToF float32 = 0.07

// SensorFloor is the constant added to every weight by the built-in weight models (a peak weight is 1), so that one outlier
// reading cannot kill every particle: the "random measurement" part of the beam model. Source: the step-1 sketch (0.02); ROS
// amcl laser_z_rand defaults to 0.05.
const SensorFloor float32 = 0.02

// MotionSigma1D is the noise, in metres per update, a 1-D motion model adds to each particle at 30 Hz and 0.25 m/s (wheel slip,
// odometer error). Wider means more diversity and a less sharp estimate. Assumption; the step-1 sketch's value.
const MotionSigma1D float32 = 0.004

// MotionAlpha2D is the value of the four odometry noise alphas of the rotation and translation motion model (the 2-D step).
// Source: ROS amcl odom_alpha1..4 default 0.2.
const MotionAlpha2D float32 = 0.2

// RecoverySlow is AlphaSlow, the rate of the slow average of the mean weight in augmented MCL (kidnapped-robot recovery) at
// 30 Hz. Recovery stays off unless both rates are set. 0.01 and not amcl's 0.001: SPEC.md decision D2 (the sketch recovered
// 16/100 at 0.001 and 0.1 where 0.01 and 0.3 gave 50/100).
const RecoverySlow float32 = 0.01

// RecoveryFast is AlphaFast, the rate of the fast average of the mean weight in augmented MCL. See RecoverySlow.
const RecoveryFast float32 = 0.3
