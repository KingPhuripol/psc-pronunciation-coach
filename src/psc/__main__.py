"""Walk the paper's running example through the pipeline: python -m psc"""

from .adapter import Span, load_profile
from .pipeline import run_attempt

SENTENCE = "Please pack the blue bag today."

# Written by hand so this demo needs no model. For real audio use psc.speech.diagnose.
EXAMPLE_SPANS = [
    Span("pack", "p", 0.46, 0.71, 0.82, {"aspiration": 2.0, "final_stop": 0.3}),
    Span("blue", "bl", 0.95, 1.30, 0.20, {"cluster": 1.0}),
]


def main() -> None:
    feedback = run_attempt(SENTENCE, SENTENCE, EXAMPLE_SPANS, load_profile())
    print("[example diagnosis written by hand, not produced by a model]\n")
    print(feedback.card)
    print(f"\nCoach: {feedback.reply}")


if __name__ == "__main__":
    main()
