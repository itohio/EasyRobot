package ahrs

// Options configure the filter: GainP is the gain of the gradient-descent correction (Madgwick's beta); GainI is
// declared but nothing reads it; HasAccelerator, HasGyroscope and HasMagnetometer say which sensor rows are valid.
// Update panics unless the accelerometer and gyroscope are both on; with the magnetometer off it uses the 6-axis
// update.
type Options struct {
	GainP, GainI    float32
	HasAccelerator  bool
	HasGyroscope    bool
	HasMagnetometer bool
}

// Option changes one field of Options; pass it to NewMadgwick.
type Option func(cfg *Options)

func defaultOptions() Options {
	return Options{
		GainP:          0.1,
		GainI:          0.1,
		HasAccelerator: true,
		HasGyroscope:   true,
	}
}

func applyOptions(optionsStructPtr *Options, opts ...Option) {
	for _, opt := range opts {
		opt(optionsStructPtr)
	}
}

// WithKP sets GainP, the gradient-descent gain.
func WithKP(kp float32) Option {
	return func(o *Options) {
		o.GainP = kp
	}
}

// WithKI sets GainI, which the filter does not use.
func WithKI(ki float32) Option {
	return func(o *Options) {
		o.GainI = ki
	}
}

// WithAccelerator sets HasAccelerator; it must be true, or Update panics.
func WithAccelerator(b bool) Option {
	return func(o *Options) {
		o.HasAccelerator = b
	}
}

// WithGyroscope sets HasGyroscope; it must be true, or Update panics.
func WithGyroscope(b bool) Option {
	return func(o *Options) {
		o.HasGyroscope = b
	}
}

// WithMagnetometer sets HasMagnetometer; true makes Update use the magnetometer row, false the 6-axis update.
func WithMagnetometer(b bool) Option {
	return func(o *Options) {
		o.HasMagnetometer = b
	}
}
