# ImageToSound

Hide an image in audio so the audio's **spectrogram is the picture**, then decode it back.
Works in grayscale or colour, can be hidden inside another song, and can go quiet or ultrasonic.

![original (left) vs decoded from audio (right)](samples/color_compare.png)

## How it works

- **Encode:** each image row becomes a sine tone at a mel-spaced frequency (the top row is the highest pitch). Each column is 50 ms of time, and pixel brightness sets the tone's loudness.
- **Pilot tone:** while an image plays, a steady pilot tone sits just above the image band. It marks where each segment starts and ends, and it sets the brightness scale, so changing the volume doesn't break decoding.
- **Colour:** an RGB image plays as three segments, R, then G, then B. Each channel has its own pilot frequency, so the decoder knows which segment is which channel, even if they arrive out of order.
- **Size:** the image height is the number of tone rows. The decoder works out the row count from where the tone lines sit, and the width from the segment's length, so it needs no separate metadata.
- **Bands (layouts):** pick where the image lives. The decoder auto-detects it.

  | layout | band | rows | notes |
  |---|---|---|---|
  | `full` | 300 Hz – 12 kHz | 128 | most detail, very audible |
  | `high` | 10 – 16 kHz | 128 | subtle under music |
  | `mid` | 2 – 7 kHz | 128 | survives MP3 and cheap speakers |
  | `ultra` | 18 – 20.6 kHz | 96 | inaudible to most adults; WAV/FLAC only |

- **Hiding in a song:**
  - `overwrite`: the song's sound in the image band is removed while the image plays, then the image goes in. It decodes from the mix alone at nearly clean quality, even 50 dB below the music.
  - `add`: the image is added on top of the song. The music acts as noise for blind decoding. Give the decoder the original song to subtract and recovery is near-perfect.
- **Quiet output:** the decoder rescales using the pilot, so very quiet output works. Use `--float` (32-bit float WAV) below about −50 dB so the image stays above 16-bit quantisation noise.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Web playground

```bash
.venv/bin/python server.py
```

Open http://localhost:5050. In the web playground you can:

- encode an image, optionally hiding it in a song
- compare overwrite, add, and add with the song subtracted, side by side
- decode any audio file, or a mic recording
- add noise or change the volume to stress-test decoding

## Command line

```bash
# encode / decode
.venv/bin/python img2sound.py encode photo.png out.wav --color --width 160
.venv/bin/python img2sound.py decode out.wav recovered.png

# encode, decode, and score (PSNR) in one go
.venv/bin/python img2sound.py roundtrip photo.png --color

# hide inside a song (WAV), then decode blind or with the song subtracted
.venv/bin/python img2sound.py mix photo.png song.wav mixed.wav --mode overwrite --layout high
.venv/bin/python img2sound.py decode mixed.wav recovered.png --host song.wav

# quiet ultrasonic encode
.venv/bin/python img2sound.py encode photo.png quiet.wav --layout ultra --level -40 --float
```

`--width` keeps the aspect ratio. Rows are capped at the layout's maximum, and the width shrinks to match if needed. Add `--stretch` to fill the full height instead.

## Limitations

- Colour audio is three times longer than grayscale. A 256-column image is about 40 s.
- `high` and `ultra` don't survive MP3/AAC, which usually cut everything above 16–19 kHz. They also don't survive many laptop speakers and mics.
- Blind decoding of an `add` mix degrades quickly below about −20 dB relative to the music.
- Very low frequencies aren't supported. Telling rows apart there needs analysis windows seconds long, so images would be tiny or take minutes to play.

`samples/host.wav` is a synthetic test "song" (chords, bass, drums and noise) for trying out the mixing modes.
