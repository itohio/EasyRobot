package particle

import (
	"math/rand/v2"

	"github.com/chewxy/math32"
)

// The 2-D room of the benchmarks. The package has no 2-D model (SPEC.md item 18 leaves it to a later step), so this one is for the benchmarks only:
// a pose (x, y, heading) in an empty rectangle, a unicycle motion model with noise, and a lidar that reads the distance to the walls. It is a LOWER
// bound on a real room's sensor cost: the walls are four planes, so one beam is a few divisions, where a grid map walks cells. The filter's own
// work (Predict, the weights, the resampling copy of a 12-byte state) is what these numbers show.

const (
	// roomW and roomH are the room, in metres, with a corner at the origin.
	roomW, roomH = 8.0, 6.0
	// roomBeams is the lidar's beam count (SPEC.md: 18 beams for the 2-D step), spread evenly over the full circle.
	roomBeams = 18
	// roomMaxRange is the longest range a beam reports, in metres.
	roomMaxRange = 8.0
	// roomLidarNoise is the sigma of a range reading, in metres: SigmaToF's order, the sensor of the 1-D step.
	roomLidarNoise = 0.05
	// roomRotNoise and roomTransNoise are the per-update sigmas of the motion model: MotionAlpha2D's role, in radians and metres.
	roomRotNoise, roomTransNoise = 0.01, 0.004
)

// roomTruth is where the benchmark robot stands. It is not at the room's centre, which a rectangle looks the same from when turned half a turn.
var roomTruth = pose{2, 3, 0.5}

// room2DModel selects the 2-D weight model of a row.
type room2DModel uint8

const (
	// room2DBell scores one forward beam with WeightBell.
	room2DBell room2DModel = iota
	// room2DGaussian scores one forward beam with WeightGaussian.
	room2DGaussian
	// room2DLidar scores all roomBeams beams with a user Sensor (the product of the Gaussian factors).
	room2DLidar
)

func (m room2DModel) String() string {
	switch m {
	case room2DBell:
		return "bell"
	case room2DGaussian:
		return "gaussian"
	}
	return "lidar18"
}

// pose is the 2-D state.
type pose struct{ x, y, th float32 }

// drive is the control: forward speed and turn rate.
type drive struct{ v, w float32 }

// ray returns the distance from (x, y) along heading th to the room's wall, at most roomMaxRange.
func ray(x, y, th float32) float32 {
	dx, dy := math32.Cos(th), math32.Sin(th)
	t := float32(roomMaxRange)
	if dx > 1e-6 {
		t = min(t, (roomW-x)/dx)
	} else if dx < -1e-6 {
		t = min(t, -x/dx)
	}
	if dy > 1e-6 {
		t = min(t, (roomH-y)/dy)
	} else if dy < -1e-6 {
		t = min(t, -y/dy)
	}
	return max(t, 0)
}

type roomMotion struct{}

func (roomMotion) Move(dst, src *pose, u drive, dt float32, r *rand.Rand) {
	th := src.th + u.w*dt + roomRotNoise*float32(r.NormFloat64())
	d := u.v*dt + roomTransNoise*float32(r.NormFloat64())
	dst.x = max(0, min(roomW, src.x+d*math32.Cos(th)))
	dst.y = max(0, min(roomH, src.y+d*math32.Sin(th)))
	dst.th = th
}

func initPose(s *pose, r *rand.Rand) {
	s.x, s.y, s.th = r.Float32()*roomW, r.Float32()*roomH, r.Float32()*2*math32.Pi
}

func meanPose(out *pose, ps []pose, w []float32) {
	var x, y float32
	for i := range ps {
		x += ps[i].x * w[i]
		y += ps[i].y * w[i]
	}
	out.x, out.y = x, y
}

func forward(s *pose) float32 { return ray(s.x, s.y, s.th) }

// lidar is the user Sensor: the product over the beams of 1/(1+u)^2 floors, u from the range error (a bell, as WeightBell, so that the row's cost is
// the beams and not an exp).
type lidar struct{}

func (lidar) Weight(s *pose, z [roomBeams]float32) float32 {
	l := float32(1)
	for k := 0; k < roomBeams; k++ {
		d := z[k] - ray(s.x, s.y, s.th+float32(k)*(2*math32.Pi/roomBeams))
		u := d * d * (1 / (2 * SigmaToF * SigmaToF))
		l *= SensorFloor + 1/((1+u)*(1+u))
	}
	return l
}

// room is a 2-D filter and its inputs. Two filter types share it, so it holds a closure for the step.
type room struct {
	do    func(i int)
	out   func() Estimate[pose]
	parts func() ([]pose, []float32)
}

func (r *room) step(i int) bool {
	r.do(i)
	return r.out().Resampled
}

// newRoom makes the filter of a row, with n particles, the model and the resampling threshold at, and its input ring.
func newRoom(n int, model room2DModel, at float32) *room {
	cfg := Config[pose]{N: n, Rand: rand.New(rand.NewPCG(1, 0)), Init: initPose, Mean: meanPose, ResampleAt: at}
	sim := rand.New(rand.NewPCG(1001, 0))
	var us [benchInputs]drive // the robot stands still at roomTruth: the control is zero and every reading is the same ranges plus noise
	var zs [benchInputs][roomBeams]float32
	for i := range us {
		truth := roomTruth
		for k := range zs[i] {
			zs[i][k] = ray(truth.x, truth.y, truth.th+float32(k)*(2*math32.Pi/roomBeams)) + roomLidarNoise*float32(sim.NormFloat64())
		}
	}
	if model == room2DLidar { // the 18 beams
		f := New[pose, drive, [roomBeams]float32](cfg, roomMotion{}, lidar{})
		return &room{do: func(i int) {
			f.Update(1/hz, Input[drive, [roomBeams]float32]{Control: us[i&(benchInputs-1)], Meas: zs[i&(benchInputs-1)], HasMeas: true})
		}, out: f.Output, parts: func() ([]pose, []float32) { return f.Particles(), f.Weights() }}
	}
	cfg.Weight, cfg.Expect = WeightBell, forward
	if model == room2DGaussian {
		cfg.Weight = WeightGaussian
	}
	f := New[pose, drive, float32](cfg, roomMotion{}, nil)
	return &room{do: func(i int) {
		f.Update(1/hz, Input[drive, float32]{Control: us[i&(benchInputs-1)], Meas: zs[i&(benchInputs-1)][0], HasMeas: true})
	}, out: f.Output, parts: func() ([]pose, []float32) { return f.Particles(), f.Weights() }}
}
