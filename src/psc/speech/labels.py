"""Turn speechocean762's phone annotations into the paper's five error families.

The corpus says which sound was expected and what was heard. It does not name error
families, so the rules below are ours, written from the examples in Table 1.
"""

import json
from dataclasses import dataclass
from pathlib import Path

VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
STOPS = frozenset("P T K B D G".split())
PHONES = sorted(VOWELS | STOPS | set("CH DH F HH JH L M N NG R S SH TH V W Y Z ZH".split()))
CONSONANTS = frozenset(PHONES) - VOWELS
VOICED = {"P": "B", "T": "D", "K": "G"}
DELETED, UNCLEAR = "<DEL>", "<unk>"

# "other" keeps the classifier honest: most learner errors fit none of the five families.
FAMILIES = ("final_stop", "aspiration", "cluster", "vowel_quality", "interdental", "other")


@dataclass(frozen=True)
class Phone:
    word: int  # position of the word in the sentence
    text: str
    phone: str  # expected sound, without the stress digit
    initial: bool
    final: bool
    cluster: bool  # L, R, W or Y directly after another consonant at the start of the word
    score: float  # mean of five experts: 2 is correct, 0 is wrong or missing
    heard: str | None  # what the annotators heard, only given when score < 0.5

    @property
    def error(self) -> bool:
        return self.score < 0.5


def strip_stress(phone: str) -> str:
    return phone.rstrip("012")


def word_phones(index: int, text: str, phones: list[str]) -> list[Phone]:
    """Describe one word's expected sounds, as if every one had been said correctly."""
    plain = [strip_stress(p) for p in phones]
    onset = next((i for i, p in enumerate(plain) if p in VOWELS), 0)
    last = len(plain) - 1
    return [
        Phone(index, text, p, i == 0, i == last, 0 < i < onset and p in "LRWY", 2.0, None)
        for i, p in enumerate(plain)
    ]


def family(phone: Phone, heard: str) -> str:
    """Name the error family for an expected sound and the sound that was heard instead."""
    heard = heard.strip()
    distorted = heard.endswith("*")  # "T*": close to T, but not quite T
    heard = strip_stress(heard.rstrip("*"))
    if phone.final and phone.phone in STOPS and (heard == DELETED or distorted):
        return "final_stop"
    if phone.initial and phone.phone in VOICED and heard == VOICED[phone.phone]:
        return "aspiration"
    if phone.cluster and heard == DELETED:
        return "cluster"
    if phone.phone in VOWELS and heard in VOWELS:
        return "vowel_quality"
    # Table 1 names /t/ and /d/, the usual Thai substitutes. Other consonants count too, because
    # the advice (tongue between the teeth) is the same: "three" said as "sree".
    if phone.phone in ("TH", "DH") and (distorted or heard in CONSONANTS - {phone.phone}):
        return "interdental"
    return "other"


def load_corpus(root: str | Path) -> dict[str, list[Phone]]:
    """Read resource/scores.json from the GitHub version of speechocean762."""
    raw = json.loads((Path(root) / "resource" / "scores.json").read_text(encoding="utf-8"))
    corpus = {}
    for utt, entry in raw.items():
        corpus[utt] = []
        for w, word in enumerate(entry["words"]):
            heard = {m["index"]: m["pronounced-phone"] for m in word.get("mispronunciations", [])}
            for i, p in enumerate(word_phones(w, word["text"], word["phones"])):
                score = float(word["phones-accuracy"][i])
                fields = p.__dict__ | {"score": score, "heard": heard.get(i)}
                corpus[utt].append(Phone(**fields))
    return corpus
