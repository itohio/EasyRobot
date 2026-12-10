package noise

// The banks and tables are generated at build time by `go generate` (see
// tablegen_test.go: the only float code that makes them) into
// tables_data_48k.go and tables_data_24k.go, one per generator rate, as
// package-level array literals that nothing writes. They are only read; no
// start-up work, no heap. This file holds their sizes.

const (
	careSteps = 46 // Weibull care 0.5 to 5.0 in steps of 0.1
	quantiles = 64 // Weibull and revolution tables are read by 6 random bits

	// The pop bank is stored at popRate, well above the pops' own frequencies
	// (about 20 to 140 Hz), and played back at GenRate by a phase step of
	// popRate/GenRate with linear interpolation: a quarter of the memory.
	popRate     = 12000
	popLen      = 1200 // 100 ms
	popVariants = 12

	// The thump bank is the same shape (stored at popRate, popLen long) with higher low resonators, about 80 to 400 Hz,
	// excited by a short step: the body of a pop that is not a deep one.
	thumpVariants = 8

	// The crack bank is the pop's sharp edge: a burst of 1 to 8 samples through a high-Q resonator at 2 to 9 kHz that dies
	// in 0.3 to 3 ms. It is stored at GenRate and played at a phase step near 1.
	crackLen      = 288 >> genShift // 6 ms
	crackVariants = 16

	// Clustering (cluster.go): at most clusterMaxKids children per parent; clusterOff has clusterRows sorted offset sets for each
	// child count (row (n-1)*clusterRows + r), each a list of up to clusterMaxKids offsets in Q15 of the window.
	clusterMaxKids = 8
	clusterRows    = 16

	// mixBuckets are the severity classes of mixTab, the crack share of an event (Q8, 0 = a pure thump, 256 = a pure crack).
	mixBuckets = 4

	dustLen      = 160 >> genShift // 3.3 ms at GenRate
	dustVariants = 8

	scratchLen      = 480 // 10 ms at 48 kHz: the bank is stored at the link rate and read with a phase step
	scratchVariants = 8

	profiles   = 4
	profilePts = 64
)
