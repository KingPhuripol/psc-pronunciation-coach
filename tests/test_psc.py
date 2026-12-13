import math

import pytest

from psc.__main__ import EXAMPLE_SPANS, SENTENCE
from psc.adapter import Span, apply_prior, load_profile, prioritise
from psc.coach import MAX_WORDS, check_reply
from psc.judge import semantic_score
from psc.metrics import fix_rate, iou, macro_f1, mae, span_f1
from psc.pipeline import run_attempt

THAI = load_profile()


def span(word="cat", p_error=0.9, **logits):
    return Span(word, "t", 0.0, 0.2, p_error, logits)


def attempt(llm=None, transcript=SENTENCE, spans=EXAMPLE_SPANS):
    return run_attempt(SENTENCE, transcript, spans, THAI, llm=llm)


# Adapter

def test_weights_match_table_1():
    assert {name: f.weight for name, f in THAI.items()} == {
        "final_stop": 1.5, "aspiration": 1.4, "cluster": 1.2,
        "vowel_quality": 1.0, "interdental": 0.8,
    }


def test_prior_breaks_ties_towards_final_stops():
    assert prioritise([span(interdental=1.0, final_stop=1.0)], THAI)[0].family == "final_stop"


def test_prior_multiplies_odds_by_the_weight_ratio():
    z = apply_prior({"final_stop": 0.0, "interdental": 0.0}, THAI)
    assert math.exp(z["final_stop"] - z["interdental"]) == pytest.approx(1.5 / 0.8)


def test_strong_acoustic_evidence_beats_the_prior():
    assert prioritise([span(interdental=3.0, final_stop=1.0)], THAI)[0].family == "interdental"


def test_equally_likely_errors_are_coached_by_priority():
    found = prioritise([span("think", interdental=1.0), span("cat", final_stop=1.0)], THAI)
    assert [d.span.word for d in found] == ["cat", "think"]


def test_invalid_probability_is_rejected():
    with pytest.raises(ValueError):
        prioritise([span(p_error=math.nan, final_stop=1.0)], THAI)


# Judge

def test_semantic_score():
    assert semantic_score("A hot latte, please", ["size", "hot/iced"]) == 0.5
    assert semantic_score("Don’t stop", ["don't"]) == 1.0
    assert semantic_score("a hotel", ["hot"]) == 0.0
    with pytest.raises(ValueError):
        semantic_score("anything", [])


def test_wrong_content_gets_no_card():
    feedback = attempt(transcript="I like coffee")
    assert (feedback.status, feedback.card) == ("retry_content", None)


def test_empty_role_play_keywords_are_rejected():
    with pytest.raises(ValueError):
        run_attempt(SENTENCE, SENTENCE, EXAMPLE_SPANS, THAI, keywords=[])


# Evidence Card

def test_running_example_matches_figure_2():
    assert str(attempt().card) == (
        "Evidence Card\n"
        "Sentence: Please pack the blue bag today.\n"
        "Localized span: pack\n"
        "Target: Aspirated p at word onset\n"
        "CEFR-matched minimal pair: pack vs back\n"
        "Mouth cue: Release a soft puff of air after p before the vowel.\n"
        "Practice: Listen and say the full sentence."
    )


def test_no_error_means_no_card():
    feedback = attempt(spans=[span(p_error=0.1, final_stop=1.0)])
    assert (feedback.status, feedback.card) == ("correct", None)


# Coach guardrails

@pytest.mark.parametrize("family", THAI)
def test_fallbacks_pass_their_own_guardrails(family):
    assert check_reply(THAI[family].fallback, family, THAI) == []


@pytest.mark.parametrize("reply, problem", [
    ("Puff " * (MAX_WORDS + 1), "too long"),
    ("Put your tongue between your teeth.", "cue for another family"),
    ("Nice try, say it again!", "no cue for the detected family"),
    ("Aspirate it with a puff of air.", "jargon"),
    ("Say /p/ with a puff of air.", "jargon"),
    ("", "empty"),
])
def test_unsafe_replies_fall_back(reply, problem):
    assert problem in check_reply(reply, "aspiration", THAI)
    assert attempt(llm=lambda system, user: reply).reply == THAI["aspiration"].fallback


def test_exactly_twenty_words_is_allowed():
    assert check_reply("puff " * MAX_WORDS, "aspiration", THAI) == []


def test_one_retry_then_accept():
    replies = iter(["Say it again!", "Add a puff of air, like blowing out a candle."])
    assert attempt(llm=lambda s, u: next(replies)).reply.startswith("Add a puff")


# Metrics

def test_iou_must_exceed_the_threshold():
    assert iou((0, 2), (0, 1)) == 0.5
    assert span_f1([[(0, 2)]], [[(0, 1)]]) == 0.0
    assert span_f1([[(0, 1), (5, 6)]], [[(0, 1)]]) == pytest.approx(2 / 3)


def test_duplicate_predictions_count_once():
    assert span_f1([[(0, 1), (0, 1)]], [[(0, 1)]]) == pytest.approx(2 / 3)


def test_macro_f1_weights_families_equally():
    assert macro_f1(["a", "a", "a", "a"], ["a", "a", "a", "b"]) == pytest.approx((6 / 7) / 2)


def test_fix_rate_ignores_the_fourth_attempt():
    assert fix_rate([[False, False, False, True], [False, True]]) == 0.5


def test_mae():
    assert mae([5.0, 6.5], [5.5, 6.5]) == 0.25
    with pytest.raises(ValueError):
        mae([5.0], [5.0, 6.0])


def test_error_outside_the_profile_gets_no_card():
    assert prioritise([span(other=3.0, final_stop=1.0)], THAI) == []
    assert prioritise([span(other=1.0, final_stop=3.0)], THAI)[0].family == "final_stop"
