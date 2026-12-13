"""Diagnose one recording: python -m psc.speech.diagnose audio.wav "Please pack the blue bag." """

import argparse
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from ..adapter import Span, load_profile
from ..judge import words
from ..pipeline import run_attempt
from . import data, features
from .align import align_one, read_words
from .labels import FAMILIES, Phone, word_phones
from .model import DiagnosticHead

# Learners see these names on the card, never ARPAbet codes.
VOWEL_NAMES = {
    "AA": "o in hot", "AE": "a in cat", "AH": "u in cup", "AO": "aw in saw", "AW": "ow in now",
    "AY": "i in time", "EH": "e in bed", "ER": "ir in bird", "EY": "ay in day", "IH": "i in ship",
    "IY": "ee in sheep", "OW": "o in go", "OY": "oy in boy", "UH": "oo in good", "UW": "oo in food",
}  # fmt: skip
CONSONANT_NAMES = {"DH": "th", "HH": "h", "JH": "j"}


def sound_name(phones: list[Phone], i: int) -> str:
    """A spelling a learner can read. Cluster members are named together, such as "pl"."""
    name = VOWEL_NAMES.get(phones[i].phone) or CONSONANT_NAMES.get(
        phones[i].phone, phones[i].phone.lower()
    )
    return sound_name(phones, i - 1) + name if phones[i].cluster else name


WEIGHTS = Path(__file__).parent / "head.pt"


def load_head(path: Path = WEIGHTS, device: str = "cpu") -> tuple[DiagnosticHead, int]:
    saved = torch.load(path, map_location=device, weights_only=True)
    head = DiagnosticHead()
    head.load_state_dict(saved["state"])
    return head.eval().to(device), saved["layer"]


class Diagnoser:
    """Keeps the models in memory between recordings."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.head, self.layer = load_head(device=device)
        self.encoder = features.load_encoder(device)

    @torch.inference_mode()
    def __call__(self, audio_path: Path, sentence: str) -> list[Span]:
        """Return every sound of the sentence with its error probability."""
        audio = features.read_audio(audio_path)
        with tempfile.TemporaryDirectory() as folder:
            aligned = read_words(align_one(audio_path, words(sentence), Path(folder)))
        segments = [s for _, sounds in aligned for s in sounds]
        phones = [
            p
            for i, (text, sounds) in enumerate(aligned)
            for p in word_phones(i, text, [s[2] for s in sounds])
        ]
        if not phones or any(p.phone == "spn" for p in phones):
            raise ValueError("the sentence could not be matched to the recording")
        frames = features.encode(self.encoder, audio, (self.layer,))[0]
        n = len(phones)
        sounds = data.describe(audio, segments, phones, len(frames)) | {
            "bounds": torch.tensor([[0, len(frames) - 1]] * n),
            "score": torch.full((n,), 2.0),  # not used here, but make_batch expects it
        }
        sounds = {k: v.to(self.device) for k, v in sounds.items()}
        out = self.head(data.make_batch(frames, sounds, torch.arange(n, device=self.device)))
        errors = self.head.probability(out["error"]).tolist()
        return [
            Span(
                p.text, sound_name(phones, i), start, end, error,
                dict(zip(FAMILIES, logits, strict=True)),
            )
            for i, (p, (start, end, _), error, logits) in enumerate(
                zip(phones, segments, errors, out["family"].tolist(), strict=True)
            )
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="16 kHz recording")
    parser.add_argument("sentence")
    parser.add_argument("--transcript", help="what speech recognition heard (default: sentence)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        spans = Diagnoser(args.device)(args.audio, args.sentence)
    except ValueError as error:  # wrong sample rate, unknown word, no speech
        parser.error(str(error))
    print(f"{'word':12}{'sound':14}{'start':>6}{'end':>7}{'p(error)':>10}  likely family")
    for s in spans:
        flag = max(s.family_logits, key=s.family_logits.get) if s.p_error >= 0.5 else ""
        print(f"{s.word:12}{s.sound:14}{s.start:6.2f}{s.end:7.2f}{s.p_error:10.2f}  {flag}")
    feedback = run_attempt(args.sentence, args.transcript or args.sentence, spans, load_profile())
    print()
    for name, value in asdict(feedback).items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
