"""Evaluation metrics (paper section 3.1)."""

Interval = tuple[float, float]


def mae(predicted: list[float], gold: list[float]) -> float:
    if not gold:
        raise ValueError("no scores")
    return sum(abs(p - g) for p, g in zip(predicted, gold, strict=True)) / len(gold)


def iou(a: Interval, b: Interval) -> float:
    overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - overlap
    return overlap / union if union > 0 else 0.0


def span_f1(
    predicted: list[list[Interval]], gold: list[list[Interval]], threshold: float = 0.5
) -> float:
    """F1 over all utterances; a match needs IoU strictly above the threshold.

    ponytail: first-fit matching, exact when spans within one utterance do not overlap.
    Use Hungarian matching if annotators start marking overlapping spans.
    """
    hits = total = 0
    for pred_spans, gold_spans in zip(predicted, gold, strict=True):
        total += len(pred_spans) + len(gold_spans)
        unmatched = list(gold_spans)
        for p in pred_spans:
            match = next((g for g in unmatched if iou(p, g) > threshold), None)
            if match is not None:
                unmatched.remove(match)
                hits += 1
    if not total:
        raise ValueError("F1 is undefined without any spans")
    return 2 * hits / total


def macro_f1(predicted: list[str], gold: list[str]) -> float:
    """Unweighted mean F1 over every family that appears in either list."""
    if not gold:
        raise ValueError("no labels")
    pairs = list(zip(predicted, gold, strict=True))
    labels = set(predicted) | set(gold)
    return sum(
        2 * sum(p == g == c for p, g in pairs) / (predicted.count(c) + gold.count(c))
        for c in labels
    ) / len(labels)


def fix_rate(attempts: list[list[bool]], k: int = 3) -> float:
    """FixRate_k: share of sentences said correctly within the first k attempts."""
    if not attempts:
        raise ValueError("no sentences")
    return sum(any(tries[:k]) for tries in attempts) / len(attempts)
