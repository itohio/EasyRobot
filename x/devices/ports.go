//go:build !tinygo && linux

package devices

import (
	"os"
	"path/filepath"
	"sort"
)

// serialPortPatterns are the device name patterns ListSerialPorts looks for.
var serialPortPatterns = []string{
	"/dev/ttyUSB*", // USB-to-serial adapters
	"/dev/ttyACM*", // USB CDC ACM devices
	"/dev/ttyS*",   // Serial ports
	"/dev/ttyAMA*", // Primary UART (Raspberry Pi)
}

// ListSerialPorts enumerates serial ports on Linux/Unix by checking /dev/tty* devices.
func ListSerialPorts() ([]string, error) {
	return listSerialPorts(serialPortPatterns)
}

// listSerialPorts returns the sorted, distinct paths matching patterns.
func listSerialPorts(patterns []string) ([]string, error) {
	ports := make([]string, 0)
	seen := make(map[string]bool)

	for _, pattern := range patterns {
		matches, err := filepath.Glob(pattern)
		if err != nil {
			continue
		}
		for _, match := range matches {
			// Check if it's actually accessible (os.Stat follows symlinks; a loop fails here)
			info, err := os.Stat(match)
			if err != nil {
				continue
			}
			// Real ports are character devices; plain files stand in for them in tests and on some systems.
			// Directories (and symlinks to them), sockets and pipes are skipped.
			if mode := info.Mode(); !mode.IsRegular() && mode&os.ModeCharDevice == 0 {
				continue
			}
			if !seen[match] {
				ports = append(ports, match)
				seen[match] = true
			}
		}
	}

	sort.Strings(ports)
	return ports, nil
}
