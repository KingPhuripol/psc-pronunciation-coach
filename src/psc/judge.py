"""Semantic gate of the Judge Agent (paper section 2.4, Eq. 1)."""

import re


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


def semantic_score(transcript: str, keywords: list[str]) -> float:
    """S_sem = |detected keywords & target keywords| / |target keywords|.

    A keyword may be a phrase, or alternatives separated by "/" (e.g. "hot/iced").
    """
    targets = {
        tuple(" ".join(words(option)) for option in keyword.split("/")) for keyword in keywords
    }
    if not targets or any(not option for target in targets for option in target):
        raise ValueError("keywords must be non-empty")
    said = f" {' '.join(words(transcript))} "
    detected = sum(any(f" {option} " in said for option in target) for target in targets)
    return detected / len(targets)
