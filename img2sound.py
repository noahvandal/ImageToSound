"""
img2sound.py - hide an image in an audio file's mel spectrogram, and get it back.

Encode:  each image row becomes a sine tone at a mel-spaced frequency
         (top row = highest pitch), each column is a slice of time, and the
         pixel brightness drives that tone's loudness. The result, viewed as a
         mel spectrogram, *is* the image.

Boundary: while an image segment plays, a constant "pilot" tone sits just above
         the image band. The decoder finds segments by looking for a sharp,
         steady tone at a pilot frequency, and uses its loudness as the
         brightness reference, so volume changes don't wreck the decode.

Colour:  an RGB image becomes three segments played one after another (R, G,
         B). Each channel has its own pilot frequency, so the pilot says which
         channel a segment is; the decoder stacks them back into a colour
         image no matter what order they arrive in.
             grayscale pilot = base, R = base+400 Hz, G = +800, B = +1200

Layouts: which frequency band the image lives in ("full", "high", "mid").
         The decoder can auto-detect the layout from the pilots.

Hiding in another track (the "host"):
  overwrite - the host's energy in the image band is removed for the
              duration of the image, then the image tones are added. Decodes
              blind (from the mix alone) almost as well as a clean encode.
  add       - the image tones are simply added on top of the host. Blind
              decoding suffers (the music is noise); if the decoder also has
              the host it can subtract it and recover the image near-perfectly.

Usage:
    python img2sound.py encode photo.jpg out.wav [--color] [--layout high]
    python img2sound.py decode out.wav recovered.png [--host song.wav]
    python img2sound.py mix photo.jpg song.wav out.wav [--color] [--mode add]
    python img2sound.py roundtrip photo.jpg [--color]
"""
import argparse
from dataclasses import dataclass, replace

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import wavfile
from scipy.signal import correlate, istft, resample_poly, stft

# ---------------- shared settings (encoder & decoder must agree) -------------
SR = 44100
N_MELS = 128            # image height in the spectrogram
SEC_PER_COL = 0.05      # time per image column
GAP_SEC = 0.5           # silence around a standalone image
CHANNEL_GAP_SEC = 0.3   # silence between the R, G and B segments
N_FFT, HOP = 4096, 256  # decoder analysis
WINDOW = np.hanning(N_FFT).astype(np.float32)

MIN_ROWS = 8            # smallest image height the encoder will use
CHANNELS = ("gray", "R", "G", "B")
PILOT_STEP = 400.0      # Hz between the per-channel pilots


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


@dataclass(frozen=True)
class Layout:
    name: str
    fmin: float
    fmax: float
    pilot: float          # base pilot (grayscale); 0 = none (display only)
    n_mels: int = N_MELS  # image height (rows) in this layout
    note: str = ""
    scale: str = "mel"    # row spacing: "mel" or "linear" (better up high)
    pilot_step: float = PILOT_STEP

    def points(self):
        """n_mels+2 edge points; centres are [1:-1]."""
        if self.scale == "linear":
            return np.linspace(self.fmin, self.fmax, self.n_mels + 2)
        return mel_to_hz(np.linspace(hz_to_mel(self.fmin), hz_to_mel(self.fmax),
                                     self.n_mels + 2))

    def centres(self):
        return self.points()[1:-1]

    def pilot_for(self, channel):
        return self.pilot + CHANNELS.index(channel) * self.pilot_step

    @property
    def top(self):
        """Highest frequency this layout uses (top pilot)."""
        return self.pilot_for(CHANNELS[-1])


LAYOUTS = {
    "full": Layout("full", 300, 12000, 15000,
                   note="300 Hz-12 kHz, most detail, very audible"),
    "high": Layout("high", 10000, 16000, 16800,
                   note="10-16 kHz, subtle under music, needs good speakers/WAV"),
    "mid": Layout("mid", 2000, 7000, 7800,
                  note="2-7 kHz, survives MP3 and cheap speakers, audible"),
    "ultra": Layout("ultra", 18000, 20600, 20900, n_mels=96, scale="linear",
                    pilot_step=250,
                    note="18-20.6 kHz, 96 rows, inaudible to most adults; "
                         "WAV/FLAC only (MP3/AAC and many speakers cut it)"),
}
DEFAULT = LAYOUTS["full"]
DISPLAY = Layout("display", 40, 22000, 0, n_mels=256)


def get_layout(layout):
    return layout if isinstance(layout, Layout) else LAYOUTS[layout]


def with_rows(layout, rows):
    """Same band and pilots, but `rows` image rows spread across it.
    A layout's n_mels is the *maximum* height; images can use fewer rows."""
    return replace(get_layout(layout), n_mels=int(rows))


# ------------------------------- images -------------------------------------
def load_image(path, color=False, width=None, layout=DEFAULT, keep_aspect=True):
    img = cv2.imread(path, cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"could not read image: {path}")
    return prep_image(img, color=color, n_mels=get_layout(layout).n_mels, width=width,
                      keep_aspect=keep_aspect)


def fit_size(w, h, max_rows=N_MELS, width=None, keep_aspect=True):
    """Image size (columns, rows) to encode at.
    width=None  -> use every row, width follows the aspect ratio.
    keep_aspect -> rows follow the chosen width (capped at max_rows; if the
                   cap is hit the width shrinks so the aspect still holds).
    otherwise   -> stretch to (width, max_rows)."""
    if width is None:
        return max(1, round(w * max_rows / h)), max_rows
    if not keep_aspect:
        return width, max_rows
    rows = round(width * h / w)
    if rows > max_rows:
        rows, width = max_rows, max(1, round(w * max_rows / h))
    return width, max(MIN_ROWS, rows)


def prep_image(img, color=False, n_mels=N_MELS, width=None, keep_aspect=True):
    """cv2 image (gray, or BGR) -> float 0..1 array, at most n_mels rows:
    (rows, width) for grayscale, (rows, width, 3) RGB for colour.
    See fit_size for how width/keep_aspect pick the size."""
    if color and img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if not color and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]
    width, rows = fit_size(w, h, n_mels, width, keep_aspect)
    img = cv2.resize(img, (width, rows), interpolation=cv2.INTER_AREA)
    if color:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def prep_gray(img, n_mels=N_MELS, width=None):  # backwards compatible helper
    return prep_image(img, False, n_mels, width)


def to_bgr8(img):
    """float image (gray or RGB) -> uint8 for cv2.imwrite / imencode."""
    out = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR) if out.ndim == 3 else out


def channel_planes(img):
    """-> [(channel name, 2-D plane)] in playback order."""
    if img.ndim == 2:
        return [("gray", img)]
    return [(c, img[..., i]) for i, c in enumerate("RGB")]


# ------------------------------- encoding -----------------------------------
def synth_segment(plane, layout=DEFAULT, channel="gray", seed=0):
    """plane: (n_mels, width) float 0..1, row 0 = top = highest freq.
    Returns tones + this channel's pilot; a white pixel and the pilot both
    have amplitude 1. The plane's height sets how many rows the band uses."""
    layout = with_rows(layout, plane.shape[0])
    rng = np.random.default_rng(seed)
    n_mels, width = plane.shape
    n = int(round(width * SEC_PER_COL * SR))
    t = np.arange(n) / SR
    col_t = (np.arange(width) + 0.5) * SEC_PER_COL
    freqs = layout.centres()[::-1]  # flip so top row = high pitch
    out = np.zeros(n, dtype=np.float64)
    for row, f in enumerate(freqs):
        env = np.interp(t, col_t, plane[row])
        out += env * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    out += np.sin(2 * np.pi * layout.pilot_for(channel) * t)
    ramp = min(n // 10, int(0.01 * SR))  # 10ms fade to avoid clicks
    fade = np.ones(n)
    fade[:ramp] = np.linspace(0, 1, ramp)
    fade[-ramp:] = np.linspace(1, 0, ramp)
    return out * fade


def synth_image(img, layout=DEFAULT, seed=0):
    """Gray -> one segment; RGB -> R, G, B segments separated by short gaps."""
    gap = np.zeros(int(CHANNEL_GAP_SEC * SR))
    parts = []
    for i, (ch, plane) in enumerate(channel_planes(img)):
        if i:
            parts.append(gap)
        parts.append(synth_segment(plane, layout, ch, seed + i))
    return np.concatenate(parts)


def encode_array(img, layout=DEFAULT, seed=0, level_db=0.0):
    """Image (gray or RGB float) -> standalone float audio.
    Peak is 0.9 * 10^(level_db/20): the decoder rescales using the pilot, so
    any level works until it sinks into the file's quantisation noise."""
    gap = np.zeros(int(GAP_SEC * SR))
    audio = np.concatenate([gap, synth_image(img, layout, seed), gap])
    return audio * (0.9 * 10 ** (level_db / 20) / np.max(np.abs(audio)))


def encode(image_path, wav_path, width=None, layout=DEFAULT, color=False,
           level_db=0.0, float_wav=False, keep_aspect=True):
    img = load_image(image_path, color, width, layout, keep_aspect)
    audio = encode_array(img, layout, level_db=level_db)
    write_wav(wav_path, audio, float_wav=float_wav)
    print(f"encoded {image_path} ({img.shape[1]}x{img.shape[0]}, "
          f"{'RGB' if color else 'gray'}) -> {wav_path} "
          f"({len(audio) / SR:.1f}s, layout {get_layout(layout).name})")
    return img


# ------------------------------ host mixing ---------------------------------
def rms(x):
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def clear_band(host, layout, t0, t1, sr=SR, margin_s=0.15):
    """Remove the host's energy from the image+pilot band between t0 and t1."""
    layout = get_layout(layout)
    nper = 2048
    f, t, Z = stft(host, fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
    band = (f >= layout.points()[0] - 120) & (f <= layout.top + 150)
    # 1 inside [t0-margin, t1+margin], 50ms ramps either side
    inside = np.clip(np.minimum((t - (t0 - margin_s)) / 0.05,
                                ((t1 + margin_s) - t) / 0.05), 0, 1)
    Z[band] = Z[band] * (1 - inside)[None, :]
    _, y = istft(Z, fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
    y = y[:len(host)]
    return np.pad(y, (0, len(host) - len(y)))


def mix_into_host(img, host, layout=DEFAULT, mode="overwrite", level_db=-6.0,
                  offset_s=1.0, max_len_s=60.0, seed=0):
    """Hide the image (gray or RGB) in host audio (float, SR).
    Returns (mix, info).

    level_db: image loudness relative to the host's RMS where it is placed.
    The host is cropped to max_len_s (but always long enough for the image).
    """
    layout = get_layout(layout)
    tones = synth_image(img, layout, seed)
    n0 = int(offset_s * SR)
    n1 = n0 + len(tones)
    total = max(min(len(host), int(max_len_s * SR)), n1 + SR)
    h = np.zeros(total)
    m = min(len(host), total)
    h[:m] = host[:m]

    host_level = rms(h[n0:n1]) or 0.05
    tones *= host_level * 10 ** (level_db / 20) / rms(tones)
    if mode == "overwrite":
        h = clear_band(h, layout, n0 / SR, n1 / SR)
    elif mode != "add":
        raise ValueError(f"unknown mode {mode!r}")
    y = h.copy()
    y[n0:n1] += tones
    g = min(1.0, 0.95 / np.max(np.abs(y)))
    return y * g, dict(start_s=n0 / SR, end_s=n1 / SR, seconds=total / SR,
                       gain=g, mode=mode, layout=layout.name)


def subtract_host(mix, host, max_lag_s=5.0, sr=SR):
    """Known-host decoding helper: align host to mix, fit its gain, subtract.
    Returns (residual, lag_seconds, gain)."""
    n = min(len(mix), len(host), int(20 * sr))
    c = correlate(mix[:n], host[:n], mode="full", method="fft")
    lags = np.arange(-n + 1, n)
    ok = np.abs(lags) <= int(max_lag_s * sr)
    lag = int(lags[ok][np.argmax(c[ok])])
    h = np.zeros(len(mix))
    if lag >= 0:
        seg = host[:max(0, len(mix) - lag)]
        h[lag:lag + len(seg)] = seg
    else:
        seg = host[-lag:-lag + len(mix)]
        h[:len(seg)] = seg
    a = float(np.dot(mix, h) / (np.dot(h, h) or 1.0))
    return mix - a * h, lag / sr, a


# ------------------------------- decoding -----------------------------------
def mel_filterbank(layout, fft_f):
    """Triangular filters, peak 1 at each centre frequency."""
    pts = layout.points()
    fb = np.zeros((layout.n_mels, len(fft_f)), dtype=np.float32)
    for i in range(layout.n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0, np.minimum((fft_f - lo) / (c - lo),
                                         (hi - fft_f) / (hi - c)))
    return fb


def tone_response(freqs, sr, weights_fn):
    """What the analysis reads for a unit-amplitude sine at each freq."""
    t = np.arange(N_FFT) / sr
    return np.array([weights_fn(i, np.abs(np.fft.rfft(np.sin(2 * np.pi * f * t) * WINDOW)))
                     for i, f in enumerate(freqs)])


def analyse(sr, x, layouts, chunk=1024):
    """One STFT pass, read out for several layouts.
    -> {layout name: (mel (n_mels, frames), {channel: (pilot, side)})}
    mel/pilot are in unit-sine units; side = background level near a pilot.
    Frame k covers samples [k*HOP, k*HOP + N_FFT]."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    fft_f = np.fft.rfftfreq(N_FFT, 1 / sr)
    prep = {}
    for L in layouts:
        fb = mel_filterbank(L, fft_f)
        resp = tone_response(L.centres(), sr, lambda i, s, fb=fb: fb[i] @ s)
        pilots = {}
        if L.pilot > 0:
            for ch in CHANNELS:
                pb = int(np.argmin(np.abs(fft_f - L.pilot_for(ch))))
                band = slice(pb - 3, pb + 4)
                side = np.r_[pb - 30:pb - 8, pb + 9:pb + 31]
                ref = tone_response([L.pilot_for(ch)], sr,
                                    lambda i, s, band=band: s[band].max())[0]
                pilots[ch] = (band, side, ref)
        prep[L.name] = (fb, resp.astype(np.float32), pilots)

    mels = {n: [] for n in prep}
    pil = {n: {ch: ([], []) for ch in prep[n][2]} for n in prep}
    frames = sliding_window_view(x, N_FFT)[::HOP]
    for i in range(0, len(frames), chunk):
        mag = np.abs(np.fft.rfft(frames[i:i + chunk] * WINDOW, axis=1)).T
        for n, (fb, resp, pilots) in prep.items():
            mels[n].append((fb @ mag) / resp[:, None])
            for ch, (band, side, ref) in pilots.items():
                pil[n][ch][0].append(mag[band].max(axis=0) / ref)
                pil[n][ch][1].append(np.median(mag[side], axis=0) / ref)
    return {n: (np.concatenate(mels[n], axis=1),
                {ch: (np.concatenate(p), np.concatenate(s))
                 for ch, (p, s) in pil[n].items()})
            for n in prep}


def find_segments(pilot, side, frame_sec, min_s=0.2, bridge_s=0.05):
    """Runs of frames where a steady pilot tone is present -> [(start, end)]."""
    tonal = pilot > 6 * side + 1e-7  # a pure tone stands far above its neighbours
    if not tonal.any():
        return []
    level = np.percentile(pilot[tonal], 90)
    on = tonal & (pilot > 0.5 * level)
    edges = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    runs = list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))
    merged = []
    for s, e in runs:  # bridge tiny dropouts (e.g. a loud transient)
        if merged and s - merged[-1][1] <= bridge_s / frame_sec:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if e - s >= min_s / frame_sec]


def is_real_pilot(pilots, ch, s, e, max_cv=0.2, exclusivity=4.0):
    """Reject image tones that happen to sit on a pilot frequency (e.g. a
    'full' image band covers the 'mid' pilots). A real pilot is
      - steady: constant amplitude across the segment, and
      - exclusive: the layout's other channel pilots are silent meanwhile."""
    pad = N_FFT // HOP // 2
    a, b = s + pad, max(s + pad + 1, e - pad)
    p = pilots[ch][0][a:b]
    level = np.median(p)
    if level <= 0 or np.std(p) / level > max_cv:
        return False
    return all(np.median(pilots[o][0][a:b]) * exclusivity < level
               for o in pilots if o != ch)


def detect_rows(sr, x, s, e, layout):
    """How many rows was this segment encoded with?

    Each row is a steady tone at a known frequency, so one long FFT over the
    whole segment shows them as sharp lines. Try every row count and keep the
    one whose frequency grid lands on those lines. A grid with half as many
    rows can land on a subset of the same lines, so among near-ties take the
    largest row count."""
    a = s * HOP + N_FFT // 2 + int(0.05 * sr)  # skip the fades
    b = e * HOP + N_FFT // 2 - int(0.05 * sr)
    seg = np.asarray(x[a:b], dtype=np.float64)
    if len(seg) < sr // 4:
        return layout.n_mels
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    df = sr / len(seg)
    lo, hi = int(layout.fmin / df), int(layout.fmax / df) + 1
    bg = np.median(spec[lo:hi]) + 1e-12
    scores = {}
    for n in range(MIN_ROWS, layout.n_mels + 1):
        idx = np.round(with_rows(layout, n).centres() / df).astype(int)
        peaks = np.max([spec[idx - 1], spec[idx], spec[idx + 1]], axis=0)
        scores[n] = np.mean(peaks > 30 * bg)
    best = max(scores.values())
    if best == 0:
        return layout.n_mels
    return max(n for n, sc in scores.items() if sc >= 0.9 * best)


def _read_plane(mel, pilot, s, e, frame_sec, n_mels):
    pad = N_FFT // HOP // 2  # use the middle (away from fades) for the ref
    ref = np.median(pilot[s + pad:max(s + pad + 1, e - pad)])
    plane = mel[:, s:e] / ref  # brightness relative to a white pixel
    width = max(1, round((e - s) * frame_sec / SEC_PER_COL))
    plane = cv2.resize(plane[::-1].astype(np.float32), (width, n_mels),
                       interpolation=cv2.INTER_AREA)
    return np.clip(plane, 0, 1), ref


def _assemble(found):
    """found: [(start_frame, channel, plane)] -> list of images.
    Gray segments stand alone; consecutive R/G/B segments form one colour
    image (a missing channel is left black)."""
    images, group = [], {}

    def flush():
        if group:
            w = max(p.shape[1] for p in group.values())
            h = next(iter(group.values())).shape[0]
            rgb = np.zeros((h, w, 3), np.float32)
            for i, c in enumerate("RGB"):
                if c in group:
                    rgb[..., i] = cv2.resize(group[c], (w, h))
            images.append(rgb)
            group.clear()

    for _, ch, plane in sorted(found, key=lambda f: f[0]):
        if ch == "gray":
            flush()
            images.append(plane)
        else:
            if ch in group:
                flush()
            group[ch] = plane
    flush()
    return images


def decode_signal(sr, x, layout="auto", details=False):
    """Float audio -> (list of decoded images, layout name used).
    Images are (H, W) grayscale or (H, W, 3) RGB floats.
    With details=True also returns the channel order found, e.g. ['R','G','B']."""
    cands = list(LAYOUTS.values()) if layout == "auto" else [get_layout(layout)]
    res = analyse(sr, x, cands)
    frame_sec = HOP / sr
    best = None
    for L in cands:
        mel, pilots = res[L.name]
        segs = [(s, e, ch) for ch, (p, sd) in pilots.items()
                for s, e in find_segments(p, sd, frame_sec)
                if is_real_pilot(pilots, ch, s, e)]
        if not segs:
            continue
        # drop weak pilots (e.g. a sustained note in the music that happens
        # to sit on an unused pilot frequency)
        levels = [np.median(pilots[ch][0][s:e]) for s, e, ch in segs]
        segs = [sg for sg, lv in zip(segs, levels) if lv >= 0.25 * max(levels)]
        score = sum(e - s for s, e, _ in segs)
        if best is None or score > best[0]:
            best = (score, L, segs)
    if best is None:
        raise ValueError("no pilot-framed segment found in the audio")
    _, L, segs = best
    found = []
    for s, e, ch in segs:
        # re-read this segment with a filterbank matching its row count
        rows = detect_rows(sr, x, s, e, L)
        Lr = with_rows(L, rows)
        sub = x[s * HOP:e * HOP + N_FFT]
        mel, pilots = analyse(sr, sub, [Lr])[L.name]
        plane = _read_plane(mel, pilots[ch][0], 0, e - s, frame_sec, rows)[0]
        found.append((s, ch, plane))
    images = _assemble(found)
    if details:
        return images, L.name, [ch for _, ch, _ in sorted(found, key=lambda f: f[0])]
    return images, L.name


def spectrogram_image(sr, x, height=256, max_width=1200, db_range=70.0):
    """Colourised mel spectrogram (40 Hz-20 kHz) of the whole clip, BGR."""
    mel = analyse(sr, x, [DISPLAY])[DISPLAY.name][0]
    db = 20 * np.log10(mel + 1e-7)
    db = np.clip((db - (db.max() - db_range)) / db_range, 0, 1)
    img = (db[::-1] * 255).astype(np.uint8)
    w = min(max_width, img.shape[1])
    img = cv2.resize(img, (w, height), interpolation=cv2.INTER_AREA)
    return cv2.applyColorMap(img, cv2.COLORMAP_MAGMA)


# ------------------------------- audio io -----------------------------------
def to_float_mono(sr, x, target_sr=SR):
    if x.dtype.kind == "i":
        x = x.astype(np.float64) / np.iinfo(x.dtype).max
    elif x.dtype.kind == "u":
        x = (x.astype(np.float64) - 128) / 128
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if target_sr and sr != target_sr:
        g = np.gcd(int(sr), int(target_sr))
        x = resample_poly(x, target_sr // g, sr // g)
        sr = target_sr
    return sr, x


def read_wav(path, target_sr=None):
    sr, x = wavfile.read(path)
    return to_float_mono(sr, x, target_sr)


def write_wav(path, audio, sr=SR, float_wav=False):
    """16-bit PCM by default; float_wav=True writes 32-bit float, which keeps
    very quiet images far above the quantisation noise."""
    audio = np.clip(audio, -1, 1)
    data = audio.astype(np.float32) if float_wav else (audio * 32767).astype(np.int16)
    wavfile.write(path, sr, data)


def quantize16(x):
    """Simulate saving to a 16-bit WAV."""
    return np.round(np.clip(x, -1, 1) * 32767) / 32767


def decode(wav_path, out_path=None, layout="auto", host_path=None):
    sr, x = read_wav(wav_path, target_sr=SR)
    if host_path:
        _, h = read_wav(host_path, target_sr=SR)
        x, lag, a = subtract_host(x, h)
        print(f"subtracted host (lag {lag * 1000:.1f} ms, gain {a:.3f})")
    images, used, chans = decode_signal(sr, x, layout, details=True)
    print(f"decoded {len(images)} image(s) from {wav_path} (layout {used}, "
          f"segments {'/'.join(chans)}): "
          + ", ".join(f"{im.shape[1]}x{im.shape[0]}{' RGB' if im.ndim == 3 else ''}"
                      for im in images))
    if out_path:
        cv2.imwrite(out_path, to_bgr8(images[0]))
        print(f"wrote {out_path}")
    return images


# --------------------------------- cli --------------------------------------
def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


def score(src, rec):
    """Resize rec to src (matching gray/colour) -> (rec, PSNR, correlation)."""
    if src.ndim == 3 and rec.ndim == 2:
        rec = np.repeat(rec[..., None], 3, axis=2)
    elif src.ndim == 2 and rec.ndim == 3:
        rec = rec.mean(axis=2)
    rec = cv2.resize(rec, (src.shape[1], src.shape[0]))
    return rec, float(psnr(src, rec)), float(np.corrcoef(src.ravel(), rec.ravel())[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    lay = dict(choices=list(LAYOUTS), default="full")
    col = dict(action="store_true", help="encode R, G, B as three segments")
    st = dict(action="store_true",
              help="with --width: stretch to the full height instead of keeping aspect")
    e = sub.add_parser("encode"); e.add_argument("image"); e.add_argument("wav")
    e.add_argument("--width", type=int, help="columns (default: keep aspect)")
    e.add_argument("--layout", **lay); e.add_argument("--color", **col)
    e.add_argument("--level", type=float, default=0.0,
                   help="output level in dB (0 = peak 0.9, -40 = very quiet)")
    e.add_argument("--float", action="store_true", help="write 32-bit float WAV")
    e.add_argument("--stretch", **st)
    d = sub.add_parser("decode"); d.add_argument("wav"); d.add_argument("out")
    d.add_argument("--layout", choices=["auto", *LAYOUTS], default="auto")
    d.add_argument("--host", help="original host track, subtracted before decoding")
    mx = sub.add_parser("mix"); mx.add_argument("image"); mx.add_argument("host")
    mx.add_argument("wav"); mx.add_argument("--width", type=int)
    mx.add_argument("--layout", **lay); mx.add_argument("--color", **col)
    mx.add_argument("--mode", choices=["overwrite", "add"], default="overwrite")
    mx.add_argument("--level", type=float, default=-6.0, help="dB vs host RMS")
    mx.add_argument("--offset", type=float, default=1.0, help="start time (s)")
    mx.add_argument("--float", action="store_true", help="write 32-bit float WAV")
    mx.add_argument("--stretch", **st)
    r = sub.add_parser("roundtrip"); r.add_argument("image")
    r.add_argument("--width", type=int); r.add_argument("--layout", **lay)
    r.add_argument("--color", **col); r.add_argument("--prefix", default="roundtrip")
    r.add_argument("--stretch", **st)
    a = p.parse_args()

    if a.cmd == "encode":
        encode(a.image, a.wav, a.width, a.layout, a.color, a.level, a.float,
               not a.stretch)
    elif a.cmd == "decode":
        decode(a.wav, a.out, a.layout, a.host)
    elif a.cmd == "mix":
        img = load_image(a.image, a.color, a.width, a.layout, not a.stretch)
        _, host = read_wav(a.host, target_sr=SR)
        y, info = mix_into_host(img, host, a.layout, a.mode, a.level, a.offset)
        write_wav(a.wav, y, float_wav=a.float)
        print(f"mixed {a.image} into {a.host} -> {a.wav}: {info}")
    else:
        wav = f"{a.prefix}.wav"
        src = encode(a.image, wav, a.width, a.layout, a.color, keep_aspect=not a.stretch)
        rec, ps, cc = score(src, decode(wav, f"{a.prefix}_decoded.png")[0])
        sep = np.ones((src.shape[0], 4) + src.shape[2:], np.float32)
        cv2.imwrite(f"{a.prefix}_compare.png", to_bgr8(np.hstack([src, sep, rec])))
        print(f"PSNR {ps:.1f} dB, correlation {cc:.3f} -> {a.prefix}_compare.png "
              "(left original, right decoded)")


if __name__ == "__main__":
    main()
