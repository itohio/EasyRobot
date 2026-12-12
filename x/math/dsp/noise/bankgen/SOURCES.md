# Sources of the scratch bank

Four recordings, all **CC0 1.0** (the licence line of each Freesound page), the Freesound HQ Ogg Vorbis previews as fetched on 2026-12-11 (the site serves the lossless original only to a logged-in user; CC0 allows derivatives). The audio files are not kept in this repository (9.2 MB); `make_bank.py --sources DIR` takes them from a directory and checks each one's SHA-256, so the table is reproduced from exactly these bytes.

| file | bytes | SHA-256 | author, title | URL | licence | variants cut from it |
|---|---|---|---|---|---|---|
| `scratch-705990-jupiterr-vinyl-record-groove-loop.preview.ogg` | 4,197,000 | `489b8037ad83da441b010d4ca223fb23054a22ba49dd50daa096ccc23de11941` | jupiterr, "vinyl record groove loop" | https://freesound.org/people/jupiterr/sounds/705990/ | CC0 1.0 | jup0, jup2, jup1, jup5 (0, 1, 2, 5) |
| `fs-660428-TheEndOfACycle-Vinyl-Ending.preview.ogg` | 813,067 | `8287b1a35bd933997bdace496a659aa4de1e99953262c08d462462e9615012fd` | TheEndOfACycle, "Vinyl Ending" | https://freesound.org/people/TheEndOfACycle/sounds/660428/ | CC0 1.0 | end0 (3) |
| `scratch-831730-benfractal-ungrooved-vinyl-2.preview.ogg` | 3,180,205 | `b718d475521eb7dd8bb82b64c25d4a49d7854d6551baaa0050cb542d3a1087c1` | benfractal, "ungrooved vinyl 2" | https://freesound.org/people/benfractal/sounds/831730/ | CC0 1.0 | ben0 (4) |
| `fs-577307-TRP-Record-stuck-at-end-flac.preview.ogg` | 1,043,069 | `62c592d6a3bffac8ef018de8304575c97c1db9e2bda76888bba5c8b4b04a08dc` | TRP, "Record stuck at end" | https://freesound.org/people/TRP/sounds/577307/ | CC0 1.0 | stuck4, stuck0 (6, 7) |

## Reproduce

```
python3 x/math/dsp/noise/bankgen/make_bank.py --sources <dir with the four files> --out <dir>
cmp <dir>/bank_scratch_data.go x/math/dsp/noise/bank_scratch_data.go
```

`bank.json` here is the generator's report of the same run (its `file` fields are the file names above). The table's bytes (the int16 array, little endian) have the MD5 `10a92cfd762cd4adf2e407b806d79473`, the same as the table of lofi-pedal 48e6719's `rs_bank.go`; `TestScratchBankIsE4sBank` pins it.
