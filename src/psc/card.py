"""Evidence Card (paper section 2.3, Fig. 2)."""

from dataclasses import dataclass

from .adapter import Diagnosis, Family


@dataclass(frozen=True)
class EvidenceCard:
    sentence: str
    word: str
    start: float
    end: float
    family: str
    target: str
    minimal_pair: tuple[str, str]
    mouth_cue: str

    def __str__(self) -> str:
        return "\n".join(
            [
                "Evidence Card",
                f"Sentence: {self.sentence}",
                f"Localized span: {self.word}",
                f"Target: {self.target}",
                f"CEFR-matched minimal pair: {' vs '.join(self.minimal_pair)}",
                f"Mouth cue: {self.mouth_cue}",
                "Practice: Listen and say the full sentence.",
            ]
        )


def build_card(sentence: str, diagnosis: Diagnosis, profile: dict[str, Family]) -> EvidenceCard:
    span, family = diagnosis.span, profile[diagnosis.family]
    word = span.word.lower()
    # Words outside the small pair list fall back to the family's first example pair.
    pair = word if word in family.minimal_pairs else next(iter(family.minimal_pairs))
    return EvidenceCard(
        sentence=sentence,
        word=span.word,
        start=span.start,
        end=span.end,
        family=diagnosis.family,
        target=family.target.format(sound=span.sound),
        minimal_pair=(pair, family.minimal_pairs[pair]),
        mouth_cue=family.mouth_cue.format(sound=span.sound),
    )
