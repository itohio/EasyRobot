#!/bin/sh
# Prints the serial device of the CrowPanel's CH340 (USB 1A86:7523) on macOS.
# Fails unless exactly one such device is attached: the port is found by USB
# identity, never by its name.
set -eu

ports=$(ioreg -r -c IOUSBHostDevice -l -w0 | awk '
	/^\+-o / { vid = ""; pid = "" }
	/"idVendor" = /  && vid == "" { vid = $NF }
	/"idProduct" = / && pid == "" { pid = $NF }
	/"IOCalloutDevice" = / && vid == 6790 && pid == 29987 { gsub(/"/, "", $NF); print $NF }
')

count=$(printf '%s' "$ports" | grep -c . || true)
if [ "$count" -ne 1 ]; then
	echo "findport: want exactly one CH340 (1A86:7523), found $count: $ports" >&2
	exit 1
fi
printf '%s\n' "$ports"
