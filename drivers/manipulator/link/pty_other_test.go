//go:build integration && !darwin

package link

import (
	"os"
	"testing"
)

// ptyPair is only written for darwin, the host that measured; elsewhere the pty half of the measurement skips.
func ptyPair(t testing.TB) (master, slave *os.File) {
	t.Helper()
	t.Skip("the pty helper is darwin only")
	return nil, nil
}
