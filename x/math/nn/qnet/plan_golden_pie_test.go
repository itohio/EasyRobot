//go:build qi8pieemu && !qi8generic

package qnet

// Golden plans of the PIE build (Conv2D, depthwise and FC CPU layers carry a
// persistent scratch region).
const (
	goldenChain = "seg cpu 0+1\nseg cpu 1+1\nseg cpu 2+1\nseg cpu 3+1\nseg cpu 4+1\n" +
		"scratch [{0 199} {208 399} {608 159} {768 719} {1488 119}]\nout [{1744 48} {1616 128} {1872 32} {1616 256} {1872 16}]\npersistent 1616 activations 288 size 1919\n"
	goldenAlias = "seg cpu 0+1\nseg cpu 1+1\nseg cpu 2+1\nseg cpu 3+1\nseg cpu 4+1\nseg cpu 5+1\nseg cpu 6+1\nseg cpu 7+1\nseg cpu 8+1\nseg cpu 9+1\n" +
		"scratch [{0 0} {0 0} {0 0} {0 0} {0 0} {0 0} {0 0} {0 239} {240 279} {0 0}]\n" +
		"out [{-1 12} {560 12} {-2 12} {-2 12} {-2 12} {560 12} {576 12} {528 24} {528 30} {528 12}]\npersistent 528 activations 64 size 607\n"
	goldenCorpus = "d3e69acb98dc9b10"
)
