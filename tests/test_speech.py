import math

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("soundfile")

from psc.speech import data, features, train
from psc.speech.labels import FAMILIES
from psc.speech.model import PHONE_ID, DiagnosticHead, loss, possible_families


def stop(vot: float) -> np.ndarray:
    """Silence, a click of noise, breath noise for `vot` seconds, then a 120 Hz buzz."""
    rng = np.random.default_rng(0)
    t = np.arange(int(0.15 * 16000)) / 16000
    buzz = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 8)) * 0.3
    breath = rng.normal(0, 0.05, int(vot * 16000))
    burst = rng.normal(0, 0.3, 48)
    return np.concatenate([np.zeros(800), burst, breath, buzz]).astype("float32")


def test_voice_onset_time_separates_aspirated_from_plain_stops():
    aspirated = features.voice_onset_time(stop(0.07), 0, 0.12, "P")
    plain = features.voice_onset_time(stop(0.005), 0, 0.06, "B")
    assert aspirated == pytest.approx(0.07, abs=0.02)
    assert plain < 0.03
    assert features.voice_onset_time(stop(0.07), 0, 0.12, "S") == 0


def test_frication_is_high_for_noise_and_low_for_a_vowel():
    noise = np.diff(np.random.default_rng(0).normal(size=8001)).astype("float32")
    buzz = np.sin(2 * np.pi * 300 * np.arange(8000) / 16000).astype("float32")
    assert features.frication(noise, 0, 0.5) > 0.6
    assert features.frication(buzz, 0, 0.5) < 0.01


def toy(n=12, frames=200):
    torch.manual_seed(0)
    first = torch.arange(n) * 10
    return torch.randn(frames, 1024), {
        "rows": torch.stack([first, first + 4], 1),
        "bounds": torch.tensor([[0, frames - 1]] * n),
        "phones": torch.randint(0, 39, (n, 3)),
        "position": torch.zeros(n, 3, dtype=torch.bool),
        "acoustic": torch.zeros(n, 2),
        "duration": torch.full((n,), 0.1),
        "score": torch.tensor([0.0, 2.0] * (n // 2)),
        "family": torch.tensor([FAMILIES.index("other"), -100] * (n // 2)),
    }


def test_impossible_families_are_never_predicted():
    phone = torch.tensor([PHONE_ID[p] for p in ("K", "K", "K", "L", "IH", "TH")])
    position = torch.tensor(
        [[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=torch.bool
    )
    names = [
        {f for f, ok in zip(FAMILIES, row) if ok} - {"other"}
        for row in possible_families(phone, position).tolist()
    ]
    assert names == [
        {"aspiration"}, set(), {"final_stop"}, {"cluster"}, {"vowel_quality"}, {"interdental"}
    ]  # fmt: skip


def test_jitter_target_restores_the_original_edges():
    frames, sounds = toy()
    batch = data.make_batch(frames, sounds, torch.arange(12), jitter=2)
    assert batch["shift"].abs().max() > 0
    for i in range(12):
        first = sounds["rows"][i, 0] - batch["shift"][i, 0].int()
        assert torch.equal(batch["frames"][i, 0], frames[first])
    length = batch["mask"].sum(1)
    assert torch.allclose(batch["duration"], length * features.FRAME)  # no hint of the true edges


def test_head_learns_and_all_three_outputs_get_gradients():
    frames, sounds = toy()
    head = DiagnosticHead(dropout=0.0)
    batch = data.make_batch(frames, sounds, torch.arange(12), jitter=2)
    optimiser = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], 1e-3)
    start = loss(head(batch), batch)
    for _ in range(30):
        optimiser.zero_grad()
        loss(head(batch), batch).backward()
        optimiser.step()
    assert loss(head(batch), batch) < start / 2
    assert all(p.grad is not None for p in head.parameters() if p.requires_grad)


def test_swapped_targets_stay_inside_the_family_rules():
    frames, sounds = toy()
    sounds["phones"][:, 1] = PHONE_ID["D"]
    sounds["position"][:, 0] = True
    batch = data.make_batch(frames, sounds, torch.arange(12))
    train.swap_targets(batch, 1.0)
    correct = sounds["score"] == 2
    allowed = {("T", "aspiration"), ("TH", "interdental"), ("DH", "interdental")}
    from psc.speech.labels import PHONES

    for i in correct.nonzero()[:, 0].tolist():
        assert (PHONES[batch["phones"][i, 1]], FAMILIES[batch["family"][i]]) in allowed
        assert batch["error"][i] == 1
    assert (batch["phones"][~correct, 1] == PHONE_ID["D"]).all()
    assert (sounds["phones"][:, 1] == PHONE_ID["D"]).all()  # the cached data is not changed


def test_speakers_never_cross_splits():
    speaker = torch.arange(250).repeat_interleave(4)
    splits = train.split_speakers({"speaker": speaker, "test": speaker >= 125})
    groups = [set(speaker[i].tolist()) for i in splits]
    assert [len(g) for g in groups] == [100, 25, 125]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_detection_metrics_on_a_worked_example():
    score = torch.tensor([0.9, 0.8, 0.3, 0.1])
    wrong = torch.tensor([True, False, True, False])
    assert train.average_precision(score, wrong) == pytest.approx((1 + 2 / 3) / 2)
    assert train.best_threshold(score, wrong) == pytest.approx(0.3)
    assert train.f1_at(score, wrong, 0.3)["f1"] == pytest.approx(0.8)


def test_calibration_keeps_the_ranking_and_fits_the_error_rate():
    torch.manual_seed(0)
    logit = torch.randn(4000) * 3
    wrong = torch.rand(4000) < torch.sigmoid(0.5 * logit - 2)
    head = DiagnosticHead()
    train.calibrate(head, logit, wrong)
    assert head.scale.item() == pytest.approx(0.5, abs=0.1)
    assert head.shift.item() == pytest.approx(-2, abs=0.2)
    assert math.isclose(head.probability(logit).mean(), wrong.float().mean(), abs_tol=1e-3)


def test_average_over_seeds():
    runs = [{"epoch": 9, "n": 5, "x": {"f1": 0.5}}, {"epoch": 11, "n": 5, "x": {"f1": 0.7}}]
    assert train.average(runs) == {
        "epoch": {"mean": 10, "sd": 1.4142},
        "n": 5,
        "x": {"f1": {"mean": 0.6, "sd": 0.1414}},
    }
    assert train.average([{"f1": 0.5}]) == {"f1": {"mean": 0.5, "sd": 0.0}}
