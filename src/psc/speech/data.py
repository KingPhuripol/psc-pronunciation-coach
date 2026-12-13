"""Turn recordings, alignments and labels into tensors the diagnostic head can read."""

from pathlib import Path

import torch

from . import features
from .align import Segment, read_phones
from .labels import FAMILIES, Phone, family
from .model import PHONE_ID, SILENCE, gather


def frame_rows(start: float, end: float, count: int) -> tuple[int, int]:
    """First and last HuBERT frame of a sound; always at least one frame."""
    first = min(max(0, round(start / features.FRAME)), count - 1)
    return first, min(max(first, round(end / features.FRAME) - 1), count - 1)


def describe(audio, segments: list[Segment], phones: list[Phone], count: int) -> dict:
    """Everything the head needs about one sentence except the HuBERT frames themselves."""
    ids = [SILENCE, *(PHONE_ID[p.phone] for p in phones), SILENCE]
    rows = {k: [] for k in ("rows", "phones", "position", "acoustic", "duration")}
    for i, ((start, end, _), p) in enumerate(zip(segments, phones, strict=True)):
        rows["rows"].append(frame_rows(start, end, count))
        rows["phones"].append(ids[i : i + 3])
        rows["position"].append([p.initial, p.final, p.cluster])
        vot = features.voice_onset_time(audio, start, end, p.phone)
        rows["acoustic"].append([vot * 10, features.frication(audio, start, end)])
        rows["duration"].append(end - start)
    return {k: torch.tensor(v) for k, v in rows.items()}


def encode_learners(encoder, root: Path, alignment: Path, corpus, layers) -> dict:
    """Encode both official splits. Sentences that MFA could not align are listed, not hidden."""
    tables = {layer: [] for layer in layers}
    parts, skipped, offset = [], [], 0
    speaker_ids: dict[str, int] = {}
    for split in ("train", "test"):
        for line in (root / split / "wav.scp").read_text().splitlines():
            utt, wav = line.split()
            speaker = Path(wav).parent.name
            path = alignment / speaker / f"{utt}.csv"
            segments = read_phones(path) if path.exists() else []
            phones = corpus[utt]
            if [s[2] for s in segments] != [p.phone for p in phones]:
                skipped.append(utt)
                continue
            audio = features.read_audio(root / wav)
            states = features.encode(encoder, audio, layers)
            count = len(states[0])
            part = describe(audio, segments, phones, count)
            part["rows"] += offset
            n = len(phones)
            part["bounds"] = torch.tensor([[offset, offset + count - 1]] * n)
            part["score"] = torch.tensor([p.score for p in phones])
            part["family"] = torch.tensor(
                [FAMILIES.index(family(p, p.heard)) if p.error else -100 for p in phones]
            )
            part["speaker"] = torch.full((n,), speaker_ids.setdefault(speaker, len(speaker_ids)))
            part["test"] = torch.full((n,), split == "test")
            parts.append(part)
            for layer, state in zip(layers, states, strict=True):
                tables[layer].append(state.half().cpu())
            offset += count
    sounds = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    return {
        "frames": {k: torch.cat(v) for k, v in tables.items()},
        "sounds": sounds,
        "speakers": list(speaker_ids),
        "skipped": skipped,
    }


def encode_native(encoder, root: Path, alignment: Path, layers) -> dict:
    """Frame labels and sound durations from native speech (LibriSpeech)."""
    tables = {layer: [] for layer in layers}
    labels, durations = [], []
    for path in sorted(alignment.glob("*/*.csv")):
        segments = read_phones(path)
        if not segments or any(s[2] == "spn" for s in segments):
            continue
        audio = features.read_audio(root / path.parent.name / f"{path.stem}.flac")
        states = features.encode(encoder, audio, layers)
        label = torch.full((len(states[0]),), SILENCE)
        for start, end, phone in segments:
            first, last = frame_rows(start, end, len(label))
            label[first : last + 1] = PHONE_ID[phone]
            durations.append((PHONE_ID[phone], end - start))
        labels.append(label)
        for layer, state in zip(layers, states, strict=True):
            tables[layer].append(state.half().cpu())
    return {
        "frames": {k: torch.cat(v) for k, v in tables.items()},
        "labels": torch.cat(labels),
        "durations": torch.tensor(durations),
    }


def make_batch(
    frames: torch.Tensor, sounds: dict, index: torch.Tensor, jitter: int = 0, graded: bool = False
) -> dict:
    """Pick sounds by index. A graded target keeps the experts' mean score instead of rounding it
    to right or wrong. With jitter, move each edge by up to that many frames and ask the
    span head to undo it: the corpus has no hand-marked boundaries to learn from."""
    pick = {k: v[index] for k, v in sounds.items()}
    first, last = pick["rows"].unbind(1)
    lo, hi = pick["bounds"].unbind(1)
    shift = torch.zeros(len(index), 2, device=frames.device)
    if jitter:
        moves = torch.randint(-jitter, jitter + 1, (len(index), 2), device=frames.device)
        new_first = torch.minimum(torch.maximum(first + moves[:, 0], lo), hi)
        new_last = torch.maximum(torch.minimum(last + moves[:, 1], hi), new_first)
        shift = torch.stack([first - new_first, last - new_last], 1).float()
        # The duration has to move too, or it would give the true edges away.
        pick["duration"] = pick["duration"] + features.FRAME * (shift[:, 0] - shift[:, 1])
        first, last = new_first, new_last
    cut, mask, edges = gather(frames, first, last, lo, hi)
    pick |= {"frames": cut, "mask": mask, "edges": edges, "shift": shift}
    pick["error"] = 1 - pick["score"] / 2 if graded else (pick["score"] < 0.5).float()
    return pick
