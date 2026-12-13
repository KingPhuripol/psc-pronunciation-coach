"""One practice attempt: semantic gate -> diagnosis -> Evidence Card -> Coach (Fig. 1)."""

from collections.abc import Callable
from dataclasses import dataclass

from .adapter import Family, Span, prioritise
from .card import EvidenceCard, build_card
from .coach import coach
from .judge import semantic_score, words


@dataclass(frozen=True)
class Feedback:
    status: str  # "retry_content", "correct" or "coach"
    semantic_score: float
    reply: str
    card: EvidenceCard | None = None


def run_attempt(
    sentence: str,
    transcript: str,
    spans: list[Span],
    profile: dict[str, Family],
    keywords: list[str] | None = None,
    semantic_threshold: float = 0.5,
    llm: Callable[[str, str], str] | None = None,
) -> Feedback:
    """Read-aloud items use every word of the sentence as keywords unless told otherwise.

    semantic_threshold is our choice; the paper does not state its value.
    """
    score = semantic_score(transcript, words(sentence) if keywords is None else keywords)
    if score < semantic_threshold:
        return Feedback("retry_content", score, "Let's try the whole sentence again first.")
    diagnoses = prioritise(spans, profile)
    if not diagnoses:
        return Feedback("correct", score, "Nice work! That was clear.")
    card = build_card(sentence, diagnoses[0], profile)
    reply, _ = coach(card, profile, llm)
    return Feedback("coach", score, reply, card)
