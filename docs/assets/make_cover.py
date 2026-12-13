"""Draw docs/assets/cover.html: the paper's "pack / back" pair, from two real recordings.

Both words come from LibriSpeech dev-clean (CC BY 4.0). Usage:
    python docs/assets/make_cover.py pack.wav back.wav > docs/assets/cover.html
then open the page at 1280 x 640 and take a screenshot.
"""

import base64
import io
import sys

import numpy as np
import soundfile
from PIL import Image

from psc.speech.features import voice_onset_time

SECONDS = 0.40  # shown per word
LEAD = 0.06  # silence kept before the stop in each clip


def picture(path: str) -> tuple[str, float, float]:
    """Spectrogram as white ink on a transparent background, plus the puff's start and length."""
    audio, rate = soundfile.read(path, dtype="float32")
    onset = voice_onset_time(audio, LEAD, LEAD + 0.08, "P")
    # The burst is the steepest rise in energy, as in voice_onset_time.
    energy = [np.log((audio[i : i + 80] ** 2).mean() + 1e-8) for i in range(960, 2240, 32)]
    burst = LEAD + int(np.argmax(np.diff(energy))) * 32 / rate
    audio = np.pad(audio, (200, int(SECONDS * rate)))[: int(SECONDS * rate) + 400]
    frames = np.lib.stride_tricks.sliding_window_view(audio, 200)[::8] * np.hanning(200)
    power = np.abs(np.fft.rfft(frames, 1024))[:, :384].T ** 2  # up to 6 kHz
    for axis, width in ((0, 9), (1, 7)):  # smooth away the speckle between harmonics
        kernel = np.hanning(width + 2)[1:-1]
        power = np.apply_along_axis(np.convolve, axis, power, kernel / kernel.sum(), "same")
    level = 10 * np.log10(power + 1e-10)
    ink = np.clip((level - level.max() + 56) / 56, 0, 1) ** 1.5
    fade = np.clip(np.minimum(np.arange(ink.shape[1]), np.arange(ink.shape[1])[::-1]) / 60, 0, 1)
    ink = ink * fade
    pixels = np.full((*ink.shape, 4), 255, np.uint8)
    pixels[..., 3] = (ink[::-1] * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).resize((1440, 440), Image.Resampling.BICUBIC).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode(), burst, onset


def strip(word: str, path: str) -> str:
    data, burst, onset = picture(path)
    left, width = 100 * burst / SECONDS, max(100 * onset / SECONDS, 0.8)
    return f"""<figure>
  <figcaption>{word}</figcaption>
  <div class="sound"><i style="left:{left:.2f}%;width:{width:.2f}%"></i>
  <img alt="" src="data:image/png;base64,{data}">
  <b style="left:{left:.2f}%">{onset * 1000:.0f} ms of air</b></div>
</figure>"""


print(f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>PSC cover</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bai+Jamjuree:wght@400;500;600&display=block">
<style>
  * {{ margin: 0; box-sizing: border-box; }}
  body {{ width: 1280px; height: 640px; overflow: hidden; background: #000; color: #fff;
    font: 400 23px/1.4 "Bai Jamjuree"; display: grid; grid-template-columns: 468px 1fr; }}
  header {{ padding: 54px 0 50px 60px; display: flex; flex-direction: column; }}
  h1 {{ font-size: 132px; font-weight: 600; line-height: .86; letter-spacing: -.045em; margin-left: -8px; }}
  h1 + p {{ font-size: 29px; line-height: 1.28; font-weight: 500; margin-top: 36px; }}
  header p:last-child {{ margin-top: auto; color: #b3b3b3; font-size: 20px; }}
  main {{ padding: 50px 0 50px 36px; display: grid; grid-template-rows: 1fr 1fr; gap: 26px; }}
  figure {{ display: grid; grid-template-columns: 124px 1fr; align-items: end; }}
  figcaption {{ font-size: 46px; font-weight: 500; line-height: 1; padding-bottom: 2px; }}
  .sound {{ position: relative; height: calc(100% - 36px); border-bottom: 2px solid #777; }}
  .sound img {{ position: absolute; inset: 0; width: 100%; height: 100%; mix-blend-mode: difference; }}
  .sound i {{ position: absolute; inset-block: 0; background: #fff; }}
  .sound b {{ position: absolute; bottom: calc(100% + 5px); line-height: 1; font-weight: 500;
    font-size: 23px; color: #fff; white-space: nowrap; }}
</style>
<header><h1>PSC</h1><p>Personalized<br>sentence-level<br>pronunciation coaching<br>for Thai learners of English</p>
<p>AIED 2026</p></header>
<main>{strip("pack", sys.argv[1])}{strip("back", sys.argv[2])}</main></html>""")
