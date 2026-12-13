"""Coach Agent: prompt, deterministic guardrails and fallback (paper section 2.5)."""

import re
from collections.abc import Callable
from http.client import HTTPException

from .adapter import Family
from .card import EvidenceCard

MAX_WORDS = 20  # the paper says "under 20 words", the slides "<= 20"; we use <= 20

SYSTEM_PROMPT = (
    "You are an expert IELTS pronunciation coach for Thai learners. Your goal is to provide "
    "brief, encouraging feedback based on the provided Evidence Card.\n"
    "Constraint: Do not use complex linguistic jargon. Give ONE tip, using a body analogy. "
    "Keep the response under 20 words.\n"
    "Tone: Supportive and direct."
)

# Symbols between slashes or brackets, IPA letters, and metalanguage a learner should not see.
JARGON = re.compile(
    r"/[^/\s]+/|\[[^\]]+\]|[ɐ-ʯʰ-˿θð]"
    r"|\b(?:aspirat\w*|plosive\w*|fricative\w*|phonem\w*|voiceless|voiced|glottal\w*"
    r"|interdental\w*|alveolar\w*|bilabial\w*|allophon\w*|syllab\w*)\b",
    re.IGNORECASE,
)


def _mentions(text: str, keywords: list[str]) -> bool:
    options = "|".join(map(re.escape, keywords))
    return re.search(rf"\b(?:{options})(?:s|es|ed|ing)?\b", text, re.IGNORECASE) is not None


def check_reply(reply: str, family: str, profile: dict[str, Family]) -> list[str]:
    """Return the guardrails a reply breaks; an empty list means it is safe to show.

    ponytail: keyword matching cannot see negation ("no puff of air" passes). Swap in an
    entailment check if logged replies show this happening.
    """
    problems = []
    if not reply.strip():
        problems.append("empty")
    if len(reply.split()) > MAX_WORDS:
        problems.append("too long")
    if not _mentions(reply, profile[family].keywords):
        problems.append("no cue for the detected family")
    if any(_mentions(reply, f.keywords) for name, f in profile.items() if name != family):
        problems.append("cue for another family")
    if JARGON.search(reply):
        problems.append("jargon")
    return problems


def coach(
    card: EvidenceCard,
    profile: dict[str, Family],
    llm: Callable[[str, str], str] | None = None,
) -> tuple[str, str]:
    """Return (reply, source), where source is "llm", "retry" or "fallback".

    llm takes (system_prompt, user_prompt). Without one the fallback template is used.
    """
    family = profile[card.family]
    if llm:
        heard_as = ""
        if card.word.lower() == card.minimal_pair[0]:
            heard_as = f" Context: User said '{card.minimal_pair[1]}'."
        user = f"Error: {family.label}. Word: '{card.word}'.{heard_as} Mouth cue: {card.mouth_cue}"
        system = SYSTEM_PROMPT
        for source in ("llm", "retry"):
            try:
                reply = llm(system, user)
            except (OSError, HTTPException, ValueError, LookupError, TypeError):
                # Unreachable, cut off, or not a chat reply.
                break
            problems = check_reply(reply, card.family, profile)
            if not problems:
                return reply.strip(), source
            system = (
                f"{SYSTEM_PROMPT}\nYour last reply was rejected: {', '.join(problems)}. "
                f"Use at least one of these words: {', '.join(family.keywords)}."
            )
    return family.fallback, "fallback"
