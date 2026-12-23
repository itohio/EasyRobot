// Command bench times one Update of the particle filter on a board, for the 1-D corridor (N = 100 and 500) and a 2-D room (N = 500), and prints
//
//	name N ns/update cycles/update updates
//
// one line per row, then END. The same rows run on the host in ../../bench_test.go (go test -bench), with the same models; the numbers here are the
// board's. Each row runs after a warm-up, for at least minUpdates updates and minRun, and divides the elapsed time by the updates: the clock is
// time.Now (1 us tick on the RP2040 and the ESP32-S3), so a row runs long enough that the tick is far below 1% of it. cycles/update is
// ns/update x the clock in MHz / 1000, so it is only as good as cpuHz, which clock_rp2040.go reads and clock_other.go assumes.
//
// The robot stands still, the filter has settled, and nothing allocates after the filters are made at the top of main: build with
// -print-allocs=particle to see that the constructors are the only sites.
//
//	tinygo build -target=xiao-esp32s3 ./x/math/filter/particle/example/bench
//	tinygo build -target=waveshare-rp2040-zero -o bench.uf2 ./x/math/filter/particle/example/bench
package main

import (
	"math/rand/v2"
	"time"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/filter/particle"
)

const (
	// bootWait lets a serial monitor attach before the first line.
	bootWait = 3 * time.Second
	// warm is the updates a filter runs before timing, so the particles have settled onto the map.
	warm = 200
	// minUpdates and minRun are what a row runs at least: the updates, and the time. A slow row (the 18-beam lidar on a chip without an FPU) stops at
	// minUpdates once it passes minRun; a fast one runs for minRun.
	minUpdates = 5
	minRun     = 300 * time.Millisecond
	// inputs is the ring of (control, reading) pairs, a power of two so the index is a mask. They are made before timing.
	inputs = 64
)

const (
	corridorLen = 10.0
	cell        = 0.05 // map cell, metres
	maxRange    = 2.0
	tofNoise    = 0.049
	hz          = 30.0
	standX      = 3.5 // where the 1-D robot stands, between the features at 2.0 and 5.5

	roomW, roomH   = 8.0, 6.0 // the 2-D room, metres
	roomBeams      = 18       // lidar beams, evenly over the full circle
	roomMaxRange   = 8.0
	roomLidarNoise = 0.05
	roomRotNoise   = 0.01
	roomTransNoise = 0.004
)

var features = [...]float32{2.0, 5.5, 8.0, 10.0} // map A of SPEC.md

// roomTruth is where the 2-D robot stands.
var roomTruth = pose{2, 3, 0.5}

var rangeMap [int(corridorLen/cell) + 1]float32

func trueRange(x float32) float32 {
	for _, o := range features {
		if o >= x {
			return min(o-x, maxRange)
		}
	}
	return maxRange
}

func expect(s *float32) float32 { return rangeMap[int(*s*(1/cell)+0.5)] }

type motion1D struct{}

func (motion1D) Move(dst, src *float32, u, dt float32, r *rand.Rand) {
	*dst = max(0, min(corridorLen, *src+u*dt+particle.MotionSigma1D*float32(r.NormFloat64())))
}

func initUniform(s *float32, r *rand.Rand) { *s = r.Float32() * corridorLen }

func weightedMean(out *float32, ps, w []float32) {
	var m float32
	for i := range ps {
		m += ps[i] * w[i]
	}
	*out = m
}

type pose struct{ x, y, th float32 }
type drive struct{ v, w float32 }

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

type lidar struct{}

func (lidar) Weight(s *pose, z [roomBeams]float32) float32 {
	l := float32(1)
	for k := 0; k < roomBeams; k++ {
		d := z[k] - ray(s.x, s.y, s.th+float32(k)*(2*math32.Pi/roomBeams))
		u := d * d * (1 / (2 * particle.SigmaToF * particle.SigmaToF))
		l *= particle.SensorFloor + 1/((1+u)*(1+u))
	}
	return l
}

// row is one thing to time: its name, N, and one update.
type row struct {
	name string
	n    int
	step func(i int)
}

var (
	ins1 [inputs]particle.Input[float32, float32]
	ins2 [inputs]particle.Input[drive, float32]
	insL [inputs]particle.Input[drive, [roomBeams]float32]
)

func corridor(name string, n int, model particle.WeightModel) row {
	f := particle.New[float32, float32, float32](particle.Config[float32]{
		N: n, Rand: rand.New(rand.NewPCG(1, 0)), Init: initUniform, Mean: weightedMean, Weight: model, Expect: expect,
	}, motion1D{}, nil)
	return row{name, n, func(i int) { f.Update(1/hz, ins1[i&(inputs-1)]) }}
}

func room(name string, n int, model particle.WeightModel) row {
	f := particle.New[pose, drive, float32](particle.Config[pose]{
		N: n, Rand: rand.New(rand.NewPCG(1, 0)), Init: initPose, Mean: meanPose, Weight: model, Expect: forward,
	}, roomMotion{}, nil)
	return row{name, n, func(i int) { f.Update(1/hz, ins2[i&(inputs-1)]) }}
}

func roomLidar(name string, n int) row {
	f := particle.New[pose, drive, [roomBeams]float32](particle.Config[pose]{
		N: n, Rand: rand.New(rand.NewPCG(1, 0)), Init: initPose, Mean: meanPose,
	}, roomMotion{}, lidar{})
	return row{name, n, func(i int) { f.Update(1/hz, insL[i&(inputs-1)]) }}
}

func main() {
	time.Sleep(bootWait)
	for i := range rangeMap {
		rangeMap[i] = trueRange(float32(i) * cell)
	}
	sim := rand.New(rand.NewPCG(1001, 0))
	for i := range inputs {
		ins1[i] = particle.Input[float32, float32]{Control: 0.01 * float32(sim.NormFloat64()), Meas: trueRange(standX) + tofNoise*float32(sim.NormFloat64()), HasMeas: true}
		var z [roomBeams]float32
		for k := range z {
			z[k] = ray(roomTruth.x, roomTruth.y, roomTruth.th+float32(k)*(2*math32.Pi/roomBeams)) + roomLidarNoise*float32(sim.NormFloat64())
		}
		ins2[i] = particle.Input[drive, float32]{Meas: z[0], HasMeas: true}
		insL[i] = particle.Input[drive, [roomBeams]float32]{Meas: z, HasMeas: true}
	}
	rows := [...]row{
		corridor("1d-bell", 100, particle.WeightBell), corridor("1d-bell", 500, particle.WeightBell),
		corridor("1d-gaussian", 100, particle.WeightGaussian), corridor("1d-gaussian", 500, particle.WeightGaussian),
		room("2d-bell", 500, particle.WeightBell), room("2d-gaussian", 500, particle.WeightGaussian),
		roomLidar("2d-lidar18", 500),
	}
	println("particle bench: cpu_hz", cpuHz, cpuNote, "timer time.Now, resample rule: default (ESS < 0.5 N)")
	println("name N ns/update cycles/update updates")
	for {
		for _, r := range rows {
			for i := 0; i < warm; i++ {
				r.step(i)
			}
			n := 0
			t0 := time.Now()
			for n < minUpdates || time.Since(t0) < minRun {
				r.step(n)
				n++
			}
			ns := time.Since(t0).Nanoseconds() / int64(n)
			println(r.name, r.n, ns, ns*int64(cpuHz/1000)/1_000_000, n)
		}
		println("END")
		time.Sleep(time.Second)
	}
}
