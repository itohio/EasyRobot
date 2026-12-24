// smuxLowConfig and smuxHighConfig below are the SMUX RAM contents that Adafruit's AS7341 library writes
// in setup_F1F4_Clear_NIR and setup_F5F8_Clear_NIR (Adafruit_AS7341.cpp,
// https://github.com/adafruit/Adafruit_AS7341). That library is licensed as follows (its license.txt, verbatim):
//
// Software License Agreement (BSD License)
//
// Copyright (c) 2019 Bryan Siepert for Adafruit Industries
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright
// notice, this list of conditions and the following disclaimer in the
// documentation and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holders nor the
// names of its contributors may be used to endorse or promote products
// derived from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

package as734x

// SMUX configurations for AS7341
var smuxLowConfig = [20]byte{
	0x30, 0x01, 0x00, 0x00, 0x00,
	0x42, 0x00, 0x00, 0x50, 0x00,
	0x00, 0x00, 0x20, 0x04, 0x00,
	0x30, 0x01, 0x50, 0x00, 0x06,
}

var smuxHighConfig = [20]byte{
	0x00, 0x00, 0x00, 0x40, 0x02,
	0x00, 0x10, 0x03, 0x50, 0x10,
	0x03, 0x00, 0x00, 0x00, 0x24,
	0x00, 0x00, 0x50, 0x00, 0x06,
}

var smuxFlickerConfig = [20]byte{
	0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x60,
}

