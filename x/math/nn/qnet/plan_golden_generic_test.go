//go:build !qi8pieemu || qi8generic

package qnet

// Golden plans of the generic qi8 build (no CPU scratch).
const (
	goldenChain = "seg cpu 0+1\nseg cpu 1+1\nseg cpu 2+1\nseg cpu 3+1\nseg cpu 4+1\n" +
		"scratch [{0 0} {0 0} {0 0} {0 0} {0 0}]\nout [{128 48} {0 128} {256 32} {0 256} {256 16}]\npersistent 0 activations 288 size 303\n"
	goldenAlias = "seg cpu 0+1\nseg cpu 1+1\nseg cpu 2+1\nseg cpu 3+1\nseg cpu 4+1\nseg cpu 5+1\nseg cpu 6+1\nseg cpu 7+1\nseg cpu 8+1\nseg cpu 9+1\n" +
		"scratch [{0 0} {0 0} {0 0} {0 0} {0 0} {0 0} {0 0} {0 0} {0 0} {0 0}]\n" +
		"out [{-1 12} {32 12} {-2 12} {-2 12} {-2 12} {32 12} {48 12} {0 24} {0 30} {0 12}]\npersistent 0 activations 64 size 79\n"
	goldenCorpus = "bb64a0d036bb1bf2"
)
