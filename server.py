"""
Web playground for img2sound.

    .venv/bin/python server.py          # then open http://localhost:5050
"""
import base64
import io
import os

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from scipy.io import wavfile

import img2sound as m

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
MAX_HOST_S = 60.0  # longer hosts are cropped to keep responses snappy


def png_url(img):
    """float gray / RGB image (or uint8 BGR from cv2) -> PNG data URL."""
    if img.dtype != np.uint8:
        img = m.to_bgr8(img)
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def wav_url(audio, sr=m.SR, float_wav=False):
    bio = io.BytesIO()
    audio = np.clip(audio, -1, 1)
    wavfile.write(bio, sr, audio.astype(np.float32) if float_wav
                  else (audio * 32767).astype(np.int16))
    return "data:audio/wav;base64," + base64.b64encode(bio.getvalue()).decode()


def read_upload_wav(field):
    f = request.files.get(field)
    if not f:
        return None
    sr, x = wavfile.read(io.BytesIO(f.read()))
    return m.to_float_mono(sr, x, target_sr=m.SR)[1]


def read_upload_image(layout="full"):
    f = request.files.get("image")
    if not f:
        raise ValueError("no image uploaded")
    color = request.form.get("color") == "1"
    raw = cv2.imdecode(np.frombuffer(f.read(), np.uint8),
                       cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError("could not read that image")
    width = request.form.get("width", type=int) or None
    return m.prep_image(raw, color=color, n_mels=m.get_layout(layout).n_mels,
                        width=int(np.clip(width, 8, 1200)) if width else None,
                        keep_aspect=request.form.get("keep_aspect", "1") == "1")


def form_layout(default="full"):
    name = request.form.get("layout", default)
    if name != "auto" and name not in m.LAYOUTS:
        raise ValueError(f"unknown layout {name}")
    return name


def scored(src, audio, layout="auto"):
    try:
        images, used, chans = m.decode_signal(m.SR, audio, layout, details=True)
    except ValueError:
        return dict(psnr=None, corr=None, image=None, layout=None, channels=[])
    rec, ps, cc = m.score(src, images[0])
    return dict(psnr=round(ps, 1), corr=round(cc, 3), image=png_url(rec),
                layout=used, channels=chans)


@app.errorhandler(ValueError)
def bad_request(e):
    return jsonify(error=str(e)), 400


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/api/settings")
def get_settings():
    return jsonify(
        rows=m.N_MELS, sec_per_col=m.SEC_PER_COL, sr=m.SR, max_host_s=MAX_HOST_S,
        layouts={k: dict(fmin=v.fmin, fmax=v.fmax, pilot=v.pilot, note=v.note, rows=v.n_mels)
                 for k, v in m.LAYOUTS.items()})


@app.post("/api/encode")
def api_encode():
    """Image (+ optional host track) -> audio, with decode scores."""
    layout = form_layout()
    img = read_upload_image(layout)
    float_wav = request.form.get("float") == "1"
    # simulate exactly what the saved file will contain
    store = (lambda y: y.astype(np.float32).astype(np.float64)) if float_wav else m.quantize16
    host = read_upload_wav("host")

    if host is None:
        out_db = request.form.get("out_db", type=float, default=0.0)
        audio = store(m.encode_array(img, layout, level_db=out_db))
        res = scored(img, audio, layout)
        return jsonify(
            original=png_url(img), decoded=res["image"],
            spectrogram=png_url(m.spectrogram_image(m.SR, audio)),
            wav=wav_url(audio, float_wav=float_wav), width=img.shape[1], height=img.shape[0],
            peak_db=round(20 * np.log10(np.max(np.abs(audio)) + 1e-12), 1),
            seconds=round(len(audio) / m.SR, 2), psnr=res["psnr"], corr=res["corr"],
            layout=layout, color=img.ndim == 3, channels=res["channels"],
            comparisons=[])

    mode = request.form.get("mode", "overwrite")
    level = request.form.get("level_db", type=float, default=-6.0)
    offset = request.form.get("offset_s", type=float, default=1.0)
    kw = dict(layout=layout, level_db=level, offset_s=offset, max_len_s=MAX_HOST_S)

    # build both mixes so the page can show the trade-off side by side
    mixes = {md: m.mix_into_host(img, host, mode=md, **kw) for md in ("overwrite", "add")}
    mixes = {md: (store(y), info) for md, (y, info) in mixes.items()}
    audio, info = mixes[mode]

    ow = scored(img, mixes["overwrite"][0])
    ad = scored(img, mixes["add"][0])
    resid, lag, gain = m.subtract_host(mixes["add"][0], host)
    sub = scored(img, resid)
    comparisons = [
        dict(label="Overwrite band · decoded blind", **ow),
        dict(label="Add on top · decoded blind", **ad),
        dict(label="Add on top · host subtracted", **sub),
    ]
    main = ow if mode == "overwrite" else ad
    host_crop = np.zeros(len(audio))
    host_crop[:min(len(host), len(audio))] = host[:len(audio)]
    return jsonify(
        original=png_url(img), decoded=main["image"],
        spectrogram=png_url(m.spectrogram_image(m.SR, audio)),
        host_spectrogram=png_url(m.spectrogram_image(m.SR, host_crop)),
        wav=wav_url(audio, float_wav=float_wav), width=img.shape[1], height=img.shape[0],
        seconds=round(len(audio) / m.SR, 2), psnr=main["psnr"], corr=main["corr"],
        layout=layout, color=img.ndim == 3, channels=main["channels"],
        mode=mode, start_s=round(info["start_s"], 2),
        end_s=round(info["end_s"], 2), cropped=len(host) / m.SR > MAX_HOST_S,
        comparisons=comparisons)


@app.post("/api/decode")
def api_decode():
    x = read_upload_wav("audio")
    if x is None:
        raise ValueError("no audio uploaded")
    layout = form_layout("auto")
    host = read_upload_wav("host")

    gain = request.form.get("gain", type=float) or 1.0
    noise_db = request.form.get("noise_db", type=float)
    x = x * gain
    if noise_db is not None:  # add white noise this many dB below the signal
        x = x + np.random.default_rng().standard_normal(len(x)) * (m.rms(x) or 1e-9) \
            * 10 ** (noise_db / 20)

    out = dict(seconds=round(len(x) / m.SR, 2), sr=m.SR)
    if host is not None:
        x, lag, g = m.subtract_host(x, host)
        out.update(host_lag_ms=round(lag * 1000, 1), host_gain=round(g, 3))
    out["spectrogram"] = png_url(m.spectrogram_image(m.SR, x))
    try:
        images, used, chans = m.decode_signal(m.SR, x, layout, details=True)
        out.update(images=[png_url(im) for im in images], layout=used,
                   channels=chans,
                   kinds=["RGB" if im.ndim == 3 else "gray" for im in images])
    except ValueError as e:
        out.update(images=[], error=str(e))
    return jsonify(out)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    print(f"img2sound playground on http://localhost:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
