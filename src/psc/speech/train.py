"""Encode, train and evaluate the diagnostic head. See docs/speech-model.md for the commands."""

import argparse
import itertools
import json
import math
import random
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F

from ..metrics import macro_f1
from . import data
from .labels import FAMILIES, PHONES, VOICED, VOWELS, load_corpus
from .model import PHONE_ID, DiagnosticHead, loss

LAYERS = (12, 18, 24)
COACH_AT = 0.5  # the adapter only corrects sounds that are more likely wrong than right


def fit_native(head: DiagnosticHead, frames, native: dict, steps: int = 3000) -> float:
    """Fill the reference buffers and fit the linear phone classifier behind GOP.

    Returns frame accuracy on native frames from the last tenth of the corpus, which is not
    fitted (those sentences come from speakers that are mostly unseen).
    """
    ref, labels = head.reference, native["labels"]
    cut = int(len(labels) * 0.9)
    ref.mean.copy_(frames[:cut].float().mean(0))
    ref.std.copy_(frames[:cut].float().std(0))
    for i in range(len(PHONES)):
        rows = frames[:cut][labels[:cut] == i].float()
        if len(rows):
            ref.prototypes[i] = ((rows - ref.mean) / ref.std).mean(0)
        seconds = native["durations"][native["durations"][:, 0] == i, 1].clamp_min(0.01).log()
        if len(seconds) > 1:
            ref.log_duration[i] = torch.stack([seconds.mean(), seconds.std()]).to(frames.device)
    classifier = ref.phone_classifier.requires_grad_(True)
    optimiser = torch.optim.AdamW(classifier.parameters(), 1e-3, weight_decay=1e-2)
    for _ in range(steps):
        rows = torch.randint(cut, (4096,), device=frames.device)
        x = (frames[rows].float() - ref.mean) / ref.std
        optimiser.zero_grad()
        F.cross_entropy(classifier(x), labels[rows]).backward()
        optimiser.step()
    classifier.requires_grad_(False)
    with torch.no_grad():
        x = (frames[cut:].float() - ref.mean) / ref.std
        return (classifier(x).argmax(-1) == labels[cut:]).float().mean().item()


def swap_targets(batch: dict, probability: float) -> None:
    """Make extra errors by changing the expected sound of some correct ones.

    A clear "d" in a word that should start with "t" is an aspiration error. Real audio, invented
    target. Covers families the corpus hardly contains; deletions cannot be made this way.
    """
    if not probability:
        return
    phones, initial = batch["phones"][:, 1].tolist(), batch["position"][:, 0].tolist()
    rows, targets, names = [], [], []
    for i, score in enumerate(batch["score"].tolist()):
        if score < 1.8 or random.random() >= probability:
            continue
        said, options = PHONES[phones[i]], []
        if said in VOWELS:
            options.append(("vowel_quality", [v for v in sorted(VOWELS) if v != said]))
        if said in ("T", "D"):
            options.append(("interdental", ["TH", "DH"]))
        if initial[i] and said in VOICED.values():
            options.append(("aspiration", [k for k, v in VOICED.items() if v == said]))
        if options:
            name, sounds = random.choice(options)
            rows.append(i)
            targets.append(PHONE_ID[random.choice(sounds)])
            names.append(FAMILIES.index(name))
    if rows:
        device = batch["phones"].device
        batch["phones"][rows, 1] = torch.tensor(targets, device=device)
        batch["family"][rows] = torch.tensor(names, device=device)
        batch["error"][rows] = 1.0


@torch.no_grad()
def predict(head, frames, sounds, index) -> dict:
    head.eval()
    parts = [head(data.make_batch(frames, sounds, i)) for i in index.split(4096)]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def pearson(x, y) -> float:
    return torch.corrcoef(torch.stack([x.double(), y.double()]))[0, 1].item()


def average_precision(score, wrong) -> float:
    hits = wrong[score.argsort(descending=True)].double()
    rank = torch.arange(1, len(hits) + 1, device=hits.device)
    return ((hits.cumsum(0) / rank) * hits).sum().item() / hits.sum().item()


def f1_at(score, wrong, threshold) -> dict:
    flagged = score >= threshold
    hit = (flagged & wrong).sum().item()
    precision, recall = hit / max(1, flagged.sum().item()), hit / wrong.sum().item()
    f1 = 2 * hit / (flagged.sum().item() + wrong.sum().item())
    return {"f1": f1, "precision": precision, "recall": recall}


def best_threshold(score, wrong) -> float:
    ranked, order = score.sort(descending=True)
    hits = wrong[order].double().cumsum(0)
    size = torch.arange(1, len(hits) + 1, device=hits.device)
    return ranked[(2 * hits / (size + wrong.sum())).argmax()].item()


def calibration_error(probability, wrong, bins: int = 10) -> float:
    """Expected calibration error over equally filled bins."""
    chunks = zip(*(x[probability.argsort()].chunk(bins) for x in (probability, wrong.float())))
    return sum(len(p) * (p.mean() - w.mean()).abs().item() for p, w in chunks) / len(wrong)


def family_scores(predicted, gold) -> dict:
    names = [[FAMILIES[i] for i in x.tolist()] for x in (predicted, gold)]
    per = {}
    for f in FAMILIES:
        hit = sum(p == g == f for p, g in zip(*names))
        size = names[0].count(f) + names[1].count(f)
        per[f] = {"f1": 2 * hit / size if size else None, "support": names[1].count(f)}
    return {"macro_f1": macro_f1(*names), "per_family": per}


def calibrate(head, logit, wrong) -> None:
    """Platt scaling on development speakers, then the threshold with the best F1 there."""
    x, y = logit.double(), wrong.double()
    w = torch.zeros(2, dtype=torch.double, device=x.device, requires_grad=True)
    optimiser = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def step():
        optimiser.zero_grad()
        # exp keeps the slope positive, so calibration never changes the ranking
        value = F.binary_cross_entropy_with_logits(w[0].exp() * x + w[1], y)
        value.backward()
        return value

    optimiser.step(step)
    head.scale.fill_(w[0].exp().item())
    head.shift.fill_(w[1].item())
    head.threshold.fill_(best_threshold(head.probability(logit), wrong))


def split_speakers(sounds: dict, dev_speakers: int = 25):
    """Official test split untouched; development speakers are taken from the training split."""
    train = sounds["speaker"][~sounds["test"]].unique().cpu()
    order = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(0))]
    dev = torch.isin(sounds["speaker"], order[:dev_speakers].to(sounds["speaker"].device))
    return [x.nonzero()[:, 0] for x in (~sounds["test"] & ~dev, dev, sounds["test"])]


def train(
    head, frames, sounds, train_index, dev_index, seed, swap, graded, epochs=30, batch=64
) -> dict:
    """Settings from the slides: AdamW 3e-4, decay 1e-2, 500 warm-up steps, cosine, 30 epochs."""
    torch.manual_seed(seed)
    random.seed(seed)
    parameters = [p for p in head.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(parameters, 3e-4, weight_decay=1e-2, fused=True)
    steps = epochs * math.ceil(len(train_index) / batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))),
    )
    wrong = sounds["score"][dev_index] < 0.5
    gold = sounds["family"][dev_index][wrong]
    best = {"dev": -1.0}
    for epoch in range(epochs):
        head.train()
        for index in train_index[torch.randperm(len(train_index), device=frames.device)].split(batch):
            b = data.make_batch(frames, sounds, index, jitter=2, graded=graded)
            swap_targets(b, swap)
            optimiser.zero_grad()
            loss(head(b), b).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimiser.step()
            schedule.step()
        out = predict(head, frames, sounds, dev_index)
        precision = average_precision(out["error"], wrong)
        f1 = family_scores(out["family"][wrong].argmax(-1), gold)["macro_f1"]
        # Macro-F1 alone, as on the slides, rests on a handful of rare errors here.
        if precision + f1 > best["dev"]:
            state = {k: v.clone() for k, v in head.state_dict().items()}
            best = {"dev": precision + f1, "epoch": epoch + 1, "ap": precision, "f1": f1}
    head.load_state_dict(state)
    calibrate(head, predict(head, frames, sounds, dev_index)["error"], wrong)
    return best


def majority_family(sounds, train_index, index):
    """Baseline without audio: the most common training error for this sound and position."""
    key = lambda i: (sounds["phones"][i, 1].item(), *sounds["position"][i].tolist())
    seen: dict[tuple, list[int]] = {}
    for i in train_index[sounds["family"][train_index] >= 0].tolist():
        seen.setdefault(key(i), []).append(sounds["family"][i].item())
    fallback = FAMILIES.index("other")
    return torch.tensor(
        [max(set(v), key=v.count) if (v := seen.get(key(i))) else fallback for i in index.tolist()]
    )


@torch.no_grad()
def evaluate(head, frames, sounds, train_index, dev_index, test_index) -> dict:
    out = predict(head, frames, sounds, test_index)
    score = sounds["score"][test_index]
    wrong = score < 0.5
    probability = head.probability(out["error"])
    gop, dev_gop = [
        torch.cat(
            [
                -head.reference(
                    (b["frames"].float() - head.reference.mean) / head.reference.std,
                    b["mask"].float(), b["phones"][:, 1], b["duration"],
                )[0][:, 3]
                for i in index.split(4096)
                for b in [data.make_batch(frames, sounds, i)]
            ]
        )
        for index in (test_index, dev_index)
    ]  # fmt: skip
    errors = test_index[wrong]
    gold = sounds["family"][errors]
    torch.manual_seed(0)
    moved = [data.make_batch(frames, sounds, i, jitter=2) for i in test_index.split(4096)]
    shift = torch.cat([b["shift"] for b in moved])
    guess = torch.cat([head(b)["span"] for b in moved])
    swapped = {}
    for name, said, targets in (
        ("aspiration", list(VOICED.values()), {v: k for k, v in VOICED.items()}),
        ("interdental", ["T", "D"], {"T": "TH", "D": "DH"}),
    ):
        ids = torch.tensor([PHONE_ID[s] for s in said], device=frames.device)
        ok = torch.isin(sounds["phones"][test_index, 1], ids) & (score >= 1.8)
        if name == "aspiration":
            ok &= sounds["position"][test_index, 0]
        b = data.make_batch(frames, sounds, test_index[ok])
        for source, target in targets.items():
            b["phones"][b["phones"][:, 1] == PHONE_ID[source], 1] = PHONE_ID[target]
        o = head(b)
        swapped[name] = {
            "n": int(ok.sum()),
            "flagged": (head.probability(o["error"]) >= COACH_AT).float().mean().item(),
            "false_alarms_without_swap": (probability[ok] >= COACH_AT).float().mean().item(),
        }
    return {
        "sounds": len(test_index),
        "wrong": int(wrong.sum()),
        "detection": {
            "pcc": pearson(-out["error"].sigmoid(), score),
            "average_precision": average_precision(out["error"], wrong),
            "as_coached": f1_at(probability, wrong, COACH_AT),
            "best_f1_cutoff": f1_at(probability, wrong, head.threshold),
            "gop_pcc": pearson(-gop, score),
            "gop_average_precision": average_precision(gop, wrong),
            "gop_f1": f1_at(
                gop, wrong, best_threshold(dev_gop, sounds["score"][dev_index] < 0.5)
            )["f1"],
        },
        "calibration_error": calibration_error(probability, wrong),
        "family": {
            **family_scores(out["family"][wrong].argmax(-1), gold),
            "no_audio_baseline": family_scores(majority_family(sounds, train_index, errors), gold),
        },
        "span_frames": {
            "error_before": shift.abs().mean().item(),
            "error_after": (shift - guess).abs().mean().item(),
        },
        "swapped_targets": swapped,
    }


def average(runs: list[dict]):
    """Mean and standard deviation over seeds, keeping the nesting."""
    if isinstance(runs[0], dict):
        return {k: average([r[k] for r in runs]) for k in runs[0]}
    if not isinstance(runs[0], float) and len(set(runs)) == 1:
        return runs[0]  # counts, and scores that are undefined for every seed
    sd = statistics.stdev(runs) if len(runs) > 1 else 0.0
    return {"mean": round(statistics.mean(runs), 4), "sd": round(sd, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    encode = commands.add_parser("encode", help="run HuBERT once and cache the frames")
    encode.add_argument("--learner", type=Path, required=True, help="speechocean762 folder")
    search = commands.add_parser("search", help="compare settings on development speakers")
    search.add_argument("--layer", type=int, choices=LAYERS, required=True)
    search.add_argument("--seeds", type=int, default=3)
    fit = commands.add_parser("fit", help="train the best setting found and test it once")
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--seeds", type=int, default=5)
    for p in (encode, search, fit):
        p.add_argument("--work", type=Path, required=True, help="folder with the MFA output")
        p.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.command == "encode":
        encoder = data.features.load_encoder(args.device)
        native = data.encode_native(encoder, args.work / "native", args.work / "native_align", LAYERS)
        torch.save(native, args.work / "native.pt")
        corpus = load_corpus(args.learner)
        learner = data.encode_learners(
            encoder, args.learner, args.work / "learner_align", corpus, LAYERS
        )
        torch.save(learner, args.work / "learner.pt")
        print("native frames", len(native["labels"]), "sounds", len(learner["sounds"]["score"]))
        print("skipped", len(learner["skipped"]), learner["skipped"][:10])
        return

    native = torch.load(args.work / "native.pt")
    learner = torch.load(args.work / "learner.pt")
    native["labels"] = native["labels"].to(args.device)
    sounds = {k: v.to(args.device) for k, v in learner["sounds"].items()}
    splits = split_speakers(sounds)

    def run(layer, swap, graded, seed):
        torch.manual_seed(seed)
        head = DiagnosticHead().to(args.device)
        accuracy = fit_native(head, native["frames"][layer].to(args.device), native)
        frames = learner["frames"][layer].to(args.device)
        best = train(head, frames, sounds, splits[0], splits[1], seed, swap, graded)
        return head, frames, best | {"native_accuracy": accuracy}

    if args.command == "search":
        trials = []
        for swap, graded in itertools.product((0.0, 0.05), (False, True)):
            runs = [run(args.layer, swap, graded, seed)[2] for seed in range(args.seeds)]
            trials.append({"layer": args.layer, "swap": swap, "graded": graded, **average(runs)})
            print(json.dumps(trials[-1]), flush=True)
        (args.work / f"search-{args.layer}.json").write_text(json.dumps(trials))
        return

    trials = [t for f in sorted(args.work.glob("search-*.json")) for t in json.loads(f.read_text())]
    chosen = max(trials, key=lambda t: t["dev"]["mean"])
    setting = {k: chosen[k] for k in ("layer", "swap", "graded")}
    print("chosen", setting, "train/dev/test sounds", [len(s) for s in splits], flush=True)
    runs = []
    for seed in range(args.seeds):
        head, frames, best = run(**setting, seed=seed)
        runs.append(evaluate(head, frames, sounds, *splits))
        print(seed, json.dumps(best), json.dumps(runs[-1]), flush=True)
        if seed == 0:  # fixed in advance, so the released weights are not picked on test results
            args.out.mkdir(parents=True, exist_ok=True)
            state = {k: v.half().cpu() if v.dim() else v.cpu() for k, v in head.state_dict().items()}
            torch.save({"layer": setting["layer"], "state": state}, args.out / "head.pt")
            released = runs[0]
    report = {
        "chosen": setting, "search": trials, "seeds": args.seeds,
        "test": average(runs), "released_weights": released,
    }  # fmt: skip
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
