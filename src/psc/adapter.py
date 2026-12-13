"""L1-aware adapter (paper section 2.3, Table 1)."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Family:
    label: str
    weight: float
    target: str
    minimal_pairs: dict[str, str]
    mouth_cue: str
    cue_source: str  # "paper", or "draft" when the wording still needs a linguist's review
    keywords: list[str]
    fallback: str


@dataclass(frozen=True)
class Span:
    """One aligned segment, as the Speaking Agent's diagnostic head would emit it."""

    word: str
    sound: str
    start: float
    end: float
    p_error: float
    family_logits: dict[str, float]


@dataclass(frozen=True)
class Diagnosis:
    span: Span
    family: str
    priority: float


def load_profile(path: str | Path | None = None) -> dict[str, Family]:
    """Load an L1 profile. Another L1 is another JSON file; no model retraining."""
    path = Path(path) if path else Path(__file__).parent / "configs" / "thai.json"
    families = json.loads(path.read_text(encoding="utf-8"))["families"]
    profile = {name: Family(**fields) for name, fields in families.items()}
    for name, family in profile.items():
        if not (math.isfinite(family.weight) and family.weight > 0):
            raise ValueError(f"{name}: weight must be a positive number")
    return profile


def priority_weight(impact: float, prevalence: float, alpha: float, beta: float) -> float:
    """W_c = alpha * I_c + beta * F_L1. The paper gives no values for alpha and beta."""
    return alpha * impact + beta * prevalence


def apply_prior(logits: dict[str, float], profile: dict[str, Family]) -> dict[str, float]:
    """Add log(W_c) to each family logit, i.e. multiply its unnormalised probability by W_c.

    A family the profile does not list, such as the model's "other", keeps its logit.
    """
    return {
        name: z + math.log(profile[name].weight) if name in profile else z
        for name, z in logits.items()
    }


def prioritise(
    spans: list[Span], profile: dict[str, Family], min_p_error: float = 0.5
) -> list[Diagnosis]:
    """Label each likely error and order them, most urgent first.

    min_p_error is our choice; the paper does not state a detection threshold. With a calibrated
    p_error, 0.5 means a sound is corrected only when it is more likely wrong than right.
    """
    found = []
    for span in spans:
        if not 0 <= span.p_error <= 1:  # also catches NaN
            raise ValueError(f"{span.word}: p_error must be between 0 and 1")
        if span.p_error < min_p_error:
            continue
        adjusted = apply_prior(span.family_logits, profile)
        family = max(adjusted, key=adjusted.__getitem__)
        if family not in profile:
            continue  # an error, but not one this profile has teaching content for
        found.append(Diagnosis(span, family, span.p_error * profile[family].weight))
    return sorted(found, key=lambda d: d.priority, reverse=True)
