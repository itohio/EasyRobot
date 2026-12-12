> Copied from lofi-pedal's REAL-SCRATCH-1 report (LOFI-RS-4B). In it `analysis/make_bank.py` is now `bankgen/make_bank.py` here and `internal/play/rs_bank.go` is `bank_scratch_data.go` in this package; the cut and every number are unchanged.

# The real-scratch impulse bank (LOFI-RS-4B (a))

One recorded event per variant: a once-per-revolution scratch heard from a playing vinyl record, cut from CC0 Freesound recordings (RS-4A). Made by `analysis/make_bank.py`, reported by `analysis/bank_report.py`; the Go table is `internal/play/rs_bank.go` of branch lofi-eval-rs2.

How an event was cut (no resynthesis, no de-noising):
- the event is the one of the source's chain (events one revolution apart, RS-4A `screen_refs2.py`) that correlates best with the chain's median shape;
- window: 2 ms before the onset to where the 150 Hz high-passed envelope of both channels falls to 2x the surface noise measured 30 to 4 ms before the onset (+1 ms), at least 1.5 ms after the onset, 40 ms in all at most;
- a 2nd-order 60 Hz high-pass (zero phase: rumble and the DC step), FFT resampling to the port's 48,046.875 Hz, a 1 ms fade in, a raised-cosine fade out over the last 12 % (1 ms at least), peak 30,000 of int16 over both channels;
- stereo as recorded (interleaved L R); every variant is stored at the same peak, the level is the player's.

Sources are the Freesound HQ Ogg previews (lossy; the originals need a login), all **CC0 1.0** (the licence line of each page, RS-4A SOURCES.md).

| # | name | what | source (author, title, URL) | cut from the file (s) | event at (s) | chain turns / period | corr to the chain median | length (ms / frames) | peak / RMS (int16), crest | centroid / f90 (Hz) | L-R corr | licence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | jup0 | hairline tick | jupiterr, vinyl record groove loop, https://freesound.org/people/jupiterr/sounds/705990/ | 116.15-116.155 | 116.152 | 93 / 1.7688 s | 0.964 | 4.5 / 216 | 30000 / 2793.3, 20.6 dB | 5624 / 7413 | -0.35 | CC0 1.0 |
| 1 | jup2 | bright tick, secondary ticks | jupiterr, vinyl record groove loop, https://freesound.org/people/jupiterr/sounds/705990/ | 139.13-139.169 | 139.132 | 91 / 1.7688 s | 0.843 | 39.2 / 1885 | 30000 / 1947.8, 23.8 dB | 3197 / 5783 | -0.09 | CC0 1.0 |
| 2 | jup1 | tick with secondary ticks | jupiterr, vinyl record groove loop, https://freesound.org/people/jupiterr/sounds/705990/ | 82.454-82.483 | 82.456 | 91 / 1.7688 s | 0.979 | 29.3 / 1407 | 30000 / 1712.4, 24.9 dB | 1786 / 5437 | -0.08 | CC0 1.0 |
| 3 | end0 | low tick | TheEndOfACycle, Vinyl Ending, https://freesound.org/people/TheEndOfACycle/sounds/660428/ | 10.779-10.783 | 10.781 | 19 / 1.8098 s | 0.868 | 4.5 / 216 | 30000 / 8147.0, 11.3 dB | 1102 / 2768 | 0.95 | CC0 1.0 |
| 4 | ben0 | low thud | benfractal, ungrooved vinyl 2, https://freesound.org/people/benfractal/sounds/831730/ | 11.223-11.228 | 11.225 | 7 / 1.8006 s | 0.882 | 5.0 / 241 | 30000 / 4459.9, 16.6 dB | 1385 / 2768 | 1.0 | CC0 1.0 |
| 5 | jup5 | tick with a 7 ms tail | jupiterr, vinyl record groove loop, https://freesound.org/people/jupiterr/sounds/705990/ | 122.399-122.439 | 122.401 | 90 / 1.7688 s | 0.956 | 40.0 / 1922 | 30000 / 2675.7, 21.0 dB | 1374 / 4997 | 0.62 | CC0 1.0 |
| 6 | stuck4 | thump | TRP, Record stuck at end, https://freesound.org/people/TRP/sounds/577307/ | 24.601-24.639 | 24.603 | 19 / 1.3276 s | 0.993 | 37.2 / 1789 | 30000 / 5268.6, 15.1 dB | 2611 / 3666 | 0.61 | CC0 1.0 |
| 7 | stuck0 | deep thump (ringing) | TRP, Record stuck at end, https://freesound.org/people/TRP/sounds/577307/ | 11.981-12.021 | 11.983 | 35 / 1.3276 s | 0.996 | 40.0 / 1922 | 30000 / 5968.1, 14.0 dB | 1218 / 1906 | 0.56 | CC0 1.0 |

Total 9598 frames x 2 channels x int16 = 38392 bytes (37.5 KiB). Plot: bank.png; the cut variants as WAV (48,047 Hz label, 16-bit stereo): v*.wav named as in the table.

The numbers are click-detector and spectrum numbers on the stored window; nobody has listened to the bank.
