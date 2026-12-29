// Package mlx90614 drives the Melexis MLX90614 infrared thermometer over its SMBus interface, through a
// devices.I2CTx the caller hands in.
//
// It reads the sensor die (ambient) temperature and the object temperature of one or both IR zones, the
// object emissivity and the 64-bit ID, and sets the emissivity. Temperatures are degrees Celsius, one
// least-significant bit being 0.02 K. Every read is one SMBus "read word" and checks the packet error code
// (PEC, a CRC-8) the sensor sends after the data; a reading whose error flag is set is returned as an error, not
// as a temperature. A read allocates nothing: the transaction buffers belong to the [Device].
//
// The sensor has to be in SMBus mode (its factory default) and at 10 to 100 kHz. The first measurement after
// power-on is valid about 250 ms later (datasheet, electrical specifications).
//
// Datasheet: MLX90614 Single and dual zone IR sensor in TO39, datasheet rev 021, DOC#3901090614, read from
// the Melexis site (the page numbers cited in this package are that revision's).
package mlx90614
