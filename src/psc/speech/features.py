"""Frozen HuBERT frames and the shallow acoustic cues (paper section 2.2)."""

import numpy as np
import soundfile
import torch

from .labels import STOPS

ENCODER = "facebook/hubert-large-ll60k"
RATE = 16000
FRAME = 0.02  # HuBERT emits one vector every 20 ms


def read_audio(path) -> np.ndarray:
    audio, rate = soundfile.read(path, dtype="float32", always_2d=True)
    if rate != RATE:
        raise ValueError(f"{path}: expected {RATE} Hz audio, got {rate}")
    return audio.mean(axis=1)


def load_encoder(device: str):
    from transformers import HubertModel

    return HubertModel.from_pretrained(ENCODER).eval().requires_grad_(False).to(device)


@torch.inference_mode()
def encode(encoder, audio: np.ndarray, layers: tuple[int, ...]) -> list[torch.Tensor]:
    """One (frames, 1024) tensor per requested transformer layer.

    transformers is pinned because 4.x normalises the last layer's output and 5.27 does not.
    """
    x = torch.from_numpy(audio).to(encoder.device)
    x = (x - x.mean()) / (x.var() + 1e-7).sqrt()
    states = encoder(x[None], output_hidden_states=True).hidden_states
    return [states[i][0] for i in layers]


def _frames(audio: np.ndarray, start: float, end: float, width: int, hop: int) -> np.ndarray:
    first, last = max(0, int(start * RATE)), min(len(audio), int(end * RATE))
    clip = audio[first:last]
    if len(clip) < width:
        clip = np.pad(clip, (0, width - len(clip)))
    return np.lib.stride_tricks.sliding_window_view(clip, width)[::hop]


def frication(audio: np.ndarray, start: float, end: float) -> float:
    """Share of the segment's energy above 3 kHz, from 0 to 1."""
    frames = _frames(audio, start, end, 400, 80) * np.hanning(400)
    power = (np.abs(np.fft.rfft(frames)) ** 2).sum(axis=0)
    return float(power[75:].sum() / (power.sum() + 1e-10))  # bin 75 is 3 kHz


def voice_onset_time(audio: np.ndarray, start: float, end: float, phone: str) -> float:
    """Seconds from the release burst to the start of voicing; 0 for sounds that are not stops.

    ponytail: burst = steepest rise in energy, voicing = first periodic frame after it. Creaky or
    noisy speech will fool this; use a trained VOT model if the cue ever has to stand alone.
    """
    if phone not in STOPS:
        return 0.0
    hop, width = 32, 320  # 2 ms steps, 20 ms windows
    frames = _frames(audio, start, end + 0.06, width, hop)
    energy = np.log((frames[:, :80] ** 2).mean(axis=1) + 1e-8)  # 5 ms windows for the burst
    inside = max(2, int((end - start) * RATE / hop))
    burst = int(np.argmax(np.diff(energy[:inside]))) if len(energy[:inside]) > 1 else 0
    centred = frames[burst:] - frames[burst:].mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(centred, 2 * width)) ** 2
    correlation = np.fft.irfft(spectrum)[:, :width]
    periodicity = correlation[:, 40:230].max(axis=1) / (correlation[:, 0] + 1e-8)  # 70-400 Hz
    voiced = np.flatnonzero((periodicity > 0.5) & (energy[burst:] > energy.max() - 5))
    return float((voiced[0] if len(voiced) else len(centred)) * hop / RATE)
