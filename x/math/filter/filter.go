package filter

// Resetter is a stage that keeps state and can return to its initial one: Reset gives the state a new value has.
type Resetter interface {
	Reset()
}

// Updater is fed one input of type T at a time. Update takes the time step the input covers, as the filters here use it
// to advance their model; a filter that is per sample, as bocpd, ignores it.
type Updater[T any] interface {
	Update(timestep float32, input T)
}

// Filter is an Updater and a Resetter that also reports what it last saw and what it estimates: Input returns the last
// input given to Update and Output the estimate (type K) after it.
type Filter[T, K any] interface {
	Updater[T]
	Resetter
	Input() T
	Output() K
}

// Processor is a Resetter that maps each sample to an output sample of the same type, keeping state between calls:
// Process feeds input and returns the result.
type Processor[T any] interface {
	Resetter
	Process(input T) T
}
