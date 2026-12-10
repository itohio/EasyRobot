//go:build tinygo

package devices

import "machine"

// Use device-specific serial directly

// TinyGoSerial adapts a *machine.UART to Serial. The UART has Read, Write
// and Buffered already, on a pointer receiver; this type fixes the method set to the Serial
// interface, so a UART can be passed where a Serial is wanted.
type TinyGoSerial struct{ uart *machine.UART }

var _ Serial = (*TinyGoSerial)(nil)

// NewTinyGoSerial wraps a configured UART, such as machine.UART0 (a
// *machine.UART in TinyGo 0.43), as a Serial.
func NewTinyGoSerial(uart *machine.UART) *TinyGoSerial {
	return &TinyGoSerial{uart: uart}
}

// Read implements io.Reader.
func (s *TinyGoSerial) Read(p []byte) (int, error) { return s.uart.Read(p) }

// Write implements io.Writer.
func (s *TinyGoSerial) Write(p []byte) (int, error) { return s.uart.Write(p) }

// Buffered returns the number of bytes waiting in the receive buffer.
func (s *TinyGoSerial) Buffered() int { return s.uart.Buffered() }
