"""Word and sound timestamps from the Montreal Forced Aligner (paper section 2.2).

MFA is a separate conda program, so this module only prepares its input and reads its output.
Run it as a command to align both training corpora; see docs/speech-model.md.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

from .labels import PHONES, VOWELS, Phone, load_corpus, strip_stress

Segment = tuple[float, float, str]  # start, end, sound


def _arpa(phone: str) -> str:
    """MFA wants a stress digit. The corpus rarely marks stress, and AH is usually a schwa."""
    return "AH0" if phone == "AH" else phone + "1" if phone in VOWELS else phone


def write_learner_corpus(root: Path, corpus: dict[str, list[Phone]], out: Path) -> Path:
    """Link the recordings and write a dictionary holding exactly the annotated pronunciations.

    Each (word, pronunciation) pair gets its own token, so MFA cannot choose another variant.
    """
    tokens: dict[tuple[str, ...], str] = {}
    for split in ("train", "test"):
        for line in (root / split / "wav.scp").read_text().splitlines():
            utt, wav = line.split()
            words: dict[int, list[str]] = {}
            for p in corpus[utt]:
                words.setdefault(p.word, []).append(p.phone)
            transcript = [
                tokens.setdefault(tuple(phones), f"w{len(tokens)}") for phones in words.values()
            ]
            source = (root / wav).resolve()
            folder = out / source.parent.name
            folder.mkdir(parents=True, exist_ok=True)
            link = folder / f"{utt}.wav"
            if not link.exists():
                link.symlink_to(source)
            (folder / f"{utt}.lab").write_text(" ".join(transcript))
    dictionary = out.parent / f"{out.name}.dict"
    dictionary.write_text(
        "".join(
            f"{token}\t{' '.join(_arpa(p) for p in phones)}\n"
            for phones, token in tokens.items()
        )
    )
    return dictionary


def write_native_corpus(root: Path, out: Path) -> None:
    """Lay out LibriSpeech the way MFA expects it."""
    for transcript in sorted(root.glob("*/*/*.trans.txt")):
        folder = out / transcript.parent.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        for line in transcript.read_text().splitlines():
            utt, text = line.split(" ", 1)
            link = folder / f"{utt}.flac"
            if not link.exists():
                link.symlink_to((transcript.parent / f"{utt}.flac").resolve())
            (folder / f"{utt}.lab").write_text(text)


def run_mfa(corpus: Path, dictionary: str | Path, out: Path, jobs: int = 8) -> None:
    """Needs `mfa` on PATH and the english_us_arpa acoustic model downloaded."""
    command = ["mfa", "align", corpus, dictionary, "english_us_arpa", out]
    options = ["--output_format", "csv", "--clean", "--single_speaker", "-j", jobs]
    subprocess.run([str(x) for x in command + options], check=True)


def expected_sounds(words: list[str], dictionary: Path | None = None) -> dict[str, str]:
    """The most common pronunciation of each word.

    MFA's dictionary also lists reduced forms, such as "that" without its final T. Left to choose,
    the aligner would pick the form the learner said and the missing sound would go unnoticed.
    """
    if dictionary is None:
        home = Path(os.environ.get("MFA_ROOT_DIR", Path.home() / "Documents" / "MFA"))
        dictionary = home / "pretrained_models" / "dictionary" / "english_us_arpa.dict"
    best: dict[str, tuple[float, str]] = {}
    with dictionary.open(encoding="utf-8") as f:
        for line in f:
            word, *numbers, sounds = line.rstrip("\n").split("\t")
            if word in words:
                probability = float(numbers[0]) if numbers else 1.0
                if probability > best.get(word, (-1.0, ""))[0]:
                    best[word] = probability, sounds
    unknown = [w for w in words if w not in best]
    if unknown:
        raise ValueError(f"not in the pronunciation dictionary: {', '.join(unknown)}")
    return {word: sounds for word, (_, sounds) in best.items()}


def align_one(audio: Path, words: list[str], folder: Path) -> Path:
    """Align a single recording; faster than run_mfa because it builds no corpus database."""
    transcript, out = folder / "a.lab", folder / "a.json"  # align_one cannot write CSV
    transcript.write_text(" ".join(words))
    entries = sorted(expected_sounds(words).items())
    content = "".join(f"{word}\t{sounds}\n" for word, sounds in entries)
    # MFA caches a compiled dictionary under its file name and never checks the content, so the
    # name has to change with the words.
    # ponytail: leaves a few KB per distinct sentence in MFA's folder; clear it if that adds up.
    dictionary = folder / f"psc-{hashlib.sha256(content.encode()).hexdigest()[:16]}.dict"
    dictionary.write_text(content)
    command = ["mfa", "align_one", audio, transcript, dictionary, "english_us_arpa", out]
    done = subprocess.run(
        [str(x) for x in command + ["--output_format", "json"]], capture_output=True, text=True
    )
    if done.returncode or not out.exists():
        raise RuntimeError(f"MFA could not align this recording:\n{done.stderr[-2000:]}")
    return out


def _tier(path: Path, name: str) -> list[Segment]:
    """Read the "words" or "phones" tier from either of MFA's two formats used here."""
    if path.suffix == ".json":
        entries = json.loads(path.read_text(encoding="utf-8"))["tiers"][name]["entries"]
        return [(float(start), float(end), label) for start, end, label in entries]
    with path.open(newline="", encoding="utf-8") as f:
        return [
            (float(row["Begin"]), float(row["End"]), row["Label"])
            for row in csv.DictReader(f)
            if row["Type"] == name
        ]


def read_phones(path: Path) -> list[Segment]:
    """Sounds in order. Silence is dropped and unknown words come back as "spn"."""
    sounds = [(start, end, strip_stress(label)) for start, end, label in _tier(path, "phones")]
    return [s for s in sounds if s[2] in PHONES or s[2] == "spn"]


def read_words(path: Path) -> list[tuple[str, list[Segment]]]:
    """Words in order, each with its sounds."""
    sounds = read_phones(path)
    return [
        (text, [s for s in sounds if start <= (s[0] + s[1]) / 2 < end])
        for start, end, text in _tier(path, "words")
        if text and text != "<eps>"
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learner", type=Path, required=True, help="speechocean762 folder")
    parser.add_argument("--native", type=Path, required=True, help="LibriSpeech dev-clean folder")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    corpus = load_corpus(args.learner)
    dictionary = write_learner_corpus(args.learner, corpus, args.work / "learner")
    write_native_corpus(args.native, args.work / "native")
    run_mfa(args.work / "learner", dictionary, args.work / "learner_align", args.jobs)
    run_mfa(args.work / "native", "english_us_arpa", args.work / "native_align", args.jobs)


if __name__ == "__main__":
    main()
