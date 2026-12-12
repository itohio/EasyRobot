"""make_bank.py: cut the real-scratch bank of the pedal image E4 from its four CC0 recordings, and write the Go table.

This is lofi-pedal's analysis/make_bank.py (LOFI-RS-4B) with its two helper modules inlined (rslib.load/hp/detect, screen_refs2.period_hist, copied
unchanged) and its inputs and outputs made arguments; the cutting is untouched, so it makes E4's table byte for byte (checked: the table of the Go file
this makes has the same bytes as lofi-pedal 48e6719's rs_bank.go).

    python3 make_bank.py --sources DIR --out DIR

  --sources DIR  holds the four files of SOURCES.md under their names (Freesound HQ previews, Ogg Vorbis); each is checked against its SHA-256.
  --out DIR      receives bank_scratch_data.go (package noise) and bank.json.
Needs python3 with numpy and scipy, and ffmpeg and ffprobe (FFMPEG, FFPROBE or PATH); the output was made with numpy 2.5.3, scipy 1.18.1, ffmpeg 8.0.1.
A different decoder or library version may change the last bit of a sample: if the table then differs, the table in the repository is the reference.

Method: a variant = ONE real event of a once-per-revolution chain (the event of the chain that correlates best with the chain's median shape), cut
from the file's L/R (the recording's own channels), from 2 ms before its onset to where it falls to 2x the surface noise that came before it (cap 40 ms,
1.5 ms at least after the onset). Processing: a 2nd-order 60 Hz high-pass (zero phase, to take out rumble and the DC step), resampling to the port's
48,046.875 Hz (FFT, of the cut with a 50 ms margin each side), a 1 ms raised-cosine fade in, a raised-cosine fade out over the last 12 % (min 1 ms)
of the window, a peak normalisation to 30,000 of int16 over both channels. No de-noising, no resynthesis.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys
import numpy as np
from scipy import signal
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import median_filter

FFMPEG = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = os.environ.get("FFPROBE") or shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"

# --- copied unchanged from lofi-pedal analysis/rslib.py and analysis/screen_refs2.py ---

def load(path):
    """Decode any file to (L, R, fs) as float64; a mono file gives L = R."""
    fs = int(subprocess.run([FFPROBE, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
                             "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip())
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-ac", "2", "-f", "f32le", "-"], capture_output=True).stdout
    a = np.frombuffer(raw, np.float32).astype(np.float64).reshape(-1, 2)
    # ffmpeg upmixes mono to identical channels; the pedal's mono width-0 effects are identical too
    return a[:, 0], a[:, 1], fs


def hp(x, fs, f):
    return sosfiltfilt(butter(2, f, "high", fs=fs, output="sos"), x)


def detect(x, fs, k=8.0, fdet=500.0, min_gap=0.015, floor_min=1e-7):
    """Event sample positions and their ratio over the running median. x is mono."""
    h = hp(x, fs, fdet)
    blk = max(int(fs * 0.001), 1)
    n = len(h) // blk
    em = np.abs(h[: n * blk]).reshape(n, blk).max(axis=1)
    base = median_filter(em, size=501, mode="nearest")
    base = np.maximum(base, floor_min)
    r = em / base
    pk, _ = find_peaks(r, height=k, distance=int(min_gap / 0.001))
    x100 = hp(x, fs, 100.0)
    out = []
    w = int(0.0015 * fs)
    for p in pk:
        c = p * blk + blk // 2
        a, b = max(c - w, 0), min(c + w, len(x100))
        out.append(a + int(np.argmax(np.abs(x100[a:b]))))
    return np.array(out, dtype=int), r[pk] if len(pk) else np.array([]), x100


def period_hist(t, lo=0.3, hi=2.6, tol=0.008):
    d = []
    for i in range(len(t)):
        dd = t[i + 1:] - t[i]
        d.extend(dd[(dd > lo) & (dd < hi)])
    if not d:
        return None, []
    d = np.array(d)
    h, e = np.histogram(d, bins=np.arange(lo, hi, 0.004))
    best, bestc = None, []
    for c0 in (0.5 * (e[1:] + e[:-1]))[np.argsort(h)[::-1][:6]]:
        P = float(np.median(d[np.abs(d - c0) < 0.01]))
        nxt = {}
        for i in range(len(t)):
            dd = np.abs(t - (t[i] + P))
            j = int(np.argmin(dd))
            if dd[j] < tol:
                nxt[i] = j
        prv = set(nxt.values())
        chains = []
        for i in range(len(t)):
            if i not in prv and i in nxt:
                c = [i]
                while c[-1] in nxt:
                    c.append(nxt[c[-1]])
                chains.append(c)
        if chains:
            c = max(chains, key=len)
            if len(c) > len(bestc):
                best, bestc = P, c
    return best, bestc

# --- the generator proper (analysis/make_bank.py) ---

PORT = 48046.875
CAP_MS, PRE_MS, MIN_MS = 40.0, 2.0, 1.5
PEAK = 30000

# name -> (source key, chain index, label); chain index = the order of chains_all (longest first) for that file
PICK = [  # lightest to deepest: the order of the Go table (the player maps the depth control onto it)
    ("jup0", "hairline tick"), ("jup2", "bright tick, secondary ticks"), ("jup1", "tick with secondary ticks"), ("end0", "low tick"),
    ("ben0", "low thud"), ("jup5", "tick with a 7 ms tail"), ("stuck4", "thump"), ("stuck0", "deep thump (ringing)"),
]
SRC = {
    "jup": dict(file="scratch-705990-jupiterr-vinyl-record-groove-loop.preview.ogg", url="https://freesound.org/people/jupiterr/sounds/705990/",
                author="jupiterr", lic="CC0 1.0", title="vinyl record groove loop"),
    "end": dict(file="fs-660428-TheEndOfACycle-Vinyl-Ending.preview.ogg", url="https://freesound.org/people/TheEndOfACycle/sounds/660428/",
                author="TheEndOfACycle", lic="CC0 1.0", title="Vinyl Ending"),
    "ben": dict(file="scratch-831730-benfractal-ungrooved-vinyl-2.preview.ogg", url="https://freesound.org/people/benfractal/sounds/831730/",
                author="benfractal", lic="CC0 1.0", title="ungrooved vinyl 2"),
    "stuck": dict(file="fs-577307-TRP-Record-stuck-at-end-flac.preview.ogg", url="https://freesound.org/people/TRP/sounds/577307/",
                  author="TRP", lic="CC0 1.0", title="Record stuck at end"),
}
CHAIN = {"jup0": 0, "jup1": 1, "jup2": 2, "jup5": 5, "end0": 0, "stuck0": 0, "stuck4": 4, "ben0": 0}


def chains_all(t, P, tol=0.006, minlen=6):
    used = np.zeros(len(t), bool)
    out = []
    while True:
        best = []
        for i in range(len(t)):
            if used[i]:
                continue
            c, cur = [i], t[i]
            while True:
                d = np.abs(t - (cur + P))
                d[used] = 9
                j = int(np.argmin(d))
                if d[j] < tol and j not in c:
                    c.append(j)
                    cur = t[j]
                else:
                    break
            if len(c) > len(best):
                best = c
        if len(best) < minlen:
            break
        for j in best:
            used[j] = True
        out.append(best)
    return out


def centroid_f90(x, fs):
    w = np.hanning(len(x))
    n = 1 << int(np.ceil(np.log2(len(x) * 4)))
    S = np.abs(np.fft.rfft(x * w, n)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    c = float((f * S).sum() / S.sum())
    cs = np.cumsum(S) / S.sum()
    return c, float(f[np.searchsorted(cs, 0.9)])


SHA256 = {  # of the files named in SRC (the Freesound HQ previews as fetched on 2026-12-11)
    "scratch-705990-jupiterr-vinyl-record-groove-loop.preview.ogg": "489b8037ad83da441b010d4ca223fb23054a22ba49dd50daa096ccc23de11941",
    "fs-660428-TheEndOfACycle-Vinyl-Ending.preview.ogg": "8287b1a35bd933997bdace496a659aa4de1e99953262c08d462462e9615012fd",
    "scratch-831730-benfractal-ungrooved-vinyl-2.preview.ogg": "b718d475521eb7dd8bb82b64c25d4a49d7854d6551baaa0050cb542d3a1087c1",
    "fs-577307-TRP-Record-stuck-at-end-flac.preview.ogg": "62c592d6a3bffac8ef018de8304575c97c1db9e2bda76888bba5c8b4b04a08dc",
}
SOURCES_DIR = "."


def source_path(name):
    p = os.path.join(SOURCES_DIR, name)
    got = hashlib.sha256(open(p, "rb").read()).hexdigest()
    if got != SHA256[name]:
        sys.exit(f"{p}: SHA-256 {got}, SOURCES.md says {SHA256[name]}")
    return p


def build():
    cache, out = {}, []
    for name, label in PICK:
        key = name.rstrip("0123456789")
        s = SRC[key]
        if key not in cache:
            L, R, fs = load(source_path(s["file"]))
            x = 0.5 * (L + R)
            ev, ratio, x100 = detect(x, fs, k=8)
            P, _ = period_hist(ev / fs)
            cache[key] = (L, R, fs, ev, x100, P, chains_all(ev / fs, P))
        L, R, fs, ev, x100, P, cs = cache[key]
        c = cs[CHAIN[name]]
        w0, w1 = int(0.003 * fs), int(CAP_MS / 1000 * fs)
        segs = {i: x100[ev[i] - w0: ev[i] + w1] for i in c if ev[i] > int(0.06 * fs) and ev[i] + w1 + int(0.06 * fs) < len(x100)}
        med = np.median(np.array([v / (np.abs(v).max() + 1e-12) for v in segs.values()]), axis=0)
        cor = {i: float(np.corrcoef(v / (np.abs(v).max() + 1e-12), med)[0, 1]) for i, v in segs.items()}
        i = max(cor, key=cor.get)
        e0 = ev[i]
        # context for filtering and resampling: 0.2 s before, 0.1 s after the event
        a, b = e0 - int(0.2 * fs), e0 + int(0.1 * fs)
        sos = signal.butter(2, 60.0, "hp", fs=fs, output="sos")
        ch = [signal.sosfiltfilt(sos, v[a:b].astype(np.float64)) for v in (L, R)]
        ratio = PORT / fs
        n_out = int(round((b - a) * ratio))
        rs = [signal.resample(v, n_out) for v in ch]
        e_out = (e0 - a) * ratio
        hp150 = signal.butter(2, 150, "hp", fs=PORT, output="sos")
        env = signal.sosfiltfilt(signal.butter(2, 500, "lp", fs=PORT, output="sos"), np.abs(signal.sosfiltfilt(hp150, rs[0])) + np.abs(signal.sosfiltfilt(hp150, rs[1])))
        pre = env[int(e_out - 0.030 * PORT): int(e_out - 0.004 * PORT)]
        noise = float(np.median(pre)) + 1e-12
        i0 = int(round(e_out - PRE_MS / 1000 * PORT))
        lo = int(e_out + MIN_MS / 1000 * PORT)
        hi = int(e_out + (CAP_MS - PRE_MS) / 1000 * PORT)
        above = np.where(env[lo:hi] > 2.0 * noise)[0]
        i1 = lo + (int(above[-1]) + 1 if len(above) else 0)
        i1 = min(i1 + int(0.001 * PORT), hi)
        seg = np.stack([v[i0:i1] for v in rs], 1)
        n = len(seg)
        fi = int(0.001 * PORT)
        fo = max(int(0.12 * n), fi)
        seg[:fi] *= (0.5 - 0.5 * np.cos(np.pi * (np.arange(fi) + 0.5) / fi))[:, None]
        seg[-fo:] *= (0.5 + 0.5 * np.cos(np.pi * (np.arange(fo) + 0.5) / fo))[:, None]
        srcpk = float(np.abs(seg).max())
        q = np.round(seg / srcpk * PEAK).astype(np.int16)
        raw_pk = 20 * np.log10(max(float(np.abs(np.stack([L[e0 - 5: e0 + 5 * 48]]) ).max()), 1e-9))
        mono = 0.5 * (q[:, 0].astype(float) + q[:, 1])
        cen, f90 = centroid_f90(mono, PORT)
        lr = float(np.corrcoef(q[:, 0], q[:, 1])[0, 1]) if q[:, 0].std() > 0 and q[:, 1].std() > 0 else 1.0
        pk = int(np.abs(q).max())
        rms = float(np.sqrt(np.mean(q.astype(float) ** 2)))
        t_on = float(e0 / fs)
        out.append(dict(name=name, label=label, source=key, url=s["url"], author=s["author"], licence=s["lic"], title=s["title"], file=s["file"],
                        chain_turns=len(c), chain_period_s=round(P, 4), event_time_s=round(t_on, 3), cut_s=[round(t_on - PRE_MS / 1000, 3), round(t_on - PRE_MS / 1000 + n / PORT, 3)],
                        len_samples=n, len_ms=round(n / PORT * 1000, 1), shape_corr_in_chain=round(cor[i], 3), peak=pk, rms=round(rms, 1),
                        peak_to_rms_db=round(20 * np.log10(pk / rms), 1), centroid_hz=round(cen), f90_hz=round(f90), lr_corr=round(lr, 2),
                        src_peak_dbfs=round(raw_pk, 1), data=q.tolist()))
    return out


def write_all(out, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    meta = [{k: v[k] for k in v if k != "data"} for v in out]
    json.dump(meta, open(f"{out_dir}/bank.json", "w"), indent=1)
    off = 0
    lines = ["// Code generated by bankgen/make_bank.py; DO NOT EDIT.", "",
             "package noise", "",
             "// The bank of real scratch impulses: ONE recorded event each of a once-per-revolution scratch on a vinyl record, from CC0 recordings (NOTICE).",
             "// Stereo, interleaved L R, int16 peak 30,000, at the port's 48,046.875 Hz; the window runs from 2 ms before the onset to the surface noise.",
             "// Variant 0 is the lightest (a hairline tick), the last the deepest (a thump). rsBankData is placed in .data (RAM, copied from flash at boot) so that",
             "// core 1 plays it without flash reads, like the other noise banks; a plain var that is only indexed would be linked into flash (.rodata) by TinyGo.", ""]
    lines.append("const rsBankVariants = %d" % len(out))
    lines += ["", "// rsBankOff and rsBankLen are each variant's first frame and its length in frames, in rsBankData (two int16 a frame).", "var rsBankOff = [rsBankVariants]int32{"]
    offs = []
    for v in out:
        offs.append(off); off += v["len_samples"]
    lines.append("\t" + ", ".join(str(o) for o in offs) + ",\n}")
    lines.append("\nvar rsBankLen = [rsBankVariants]int32{\n\t" + ", ".join(str(v["len_samples"]) for v in out) + ",\n}")
    lines.append("\n// rsBankFrames is the frames of all the variants (the length of rsBankData is two int16 a frame); every variant peaks at 30,000.")
    lines.append("const rsBankFrames = %d\n" % off)
    flat = np.concatenate([np.array(v["data"], np.int16).reshape(-1) for v in out])
    lines.append("//go:section .data\nvar rsBankData = [2 * rsBankFrames]int16{")
    for k in range(0, len(flat), 16):
        lines.append("\t" + ", ".join(str(int(x)) for x in flat[k:k + 16]) + ",")
    lines.append("}")
    open(f"{out_dir}/bank_scratch_data.go", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sources", required=True, help="directory with the four files of SOURCES.md")
    ap.add_argument("--out", required=True, help="directory that receives bank_scratch_data.go and bank.json")
    a = ap.parse_args()
    SOURCES_DIR = a.sources
    out = build()
    write_all(out, a.out)
    for v in out:
        print({k: v[k] for k in v if k not in ("data", "file", "url")})
    print("total frames", sum(v["len_samples"] for v in out), "bytes", 4 * sum(v["len_samples"] for v in out))
