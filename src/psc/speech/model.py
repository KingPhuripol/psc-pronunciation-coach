"""Multi-task diagnostic head over frozen HuBERT frames (paper section 2.2).

The paper fixes the inputs, the three outputs and the three losses. Layer sizes are ours.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .labels import FAMILIES, PHONES, STOPS, VOICED, VOWELS

PHONE_ID = {p: i for i, p in enumerate(PHONES)}
SILENCE = len(PHONES)  # class for frames outside any sound; also the neighbour at a sentence edge
LOSS_WEIGHTS = {"correct": 1.0, "family": 0.7, "span": 0.3}  # from the conference slides


def possible_families(phone: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    """(B, families) mask from the label rules: "k" inside "six" cannot lack aspiration."""

    def one_of(sounds):
        return torch.isin(phone, torch.tensor([PHONE_ID[s] for s in sounds], device=phone.device))

    initial, final, cluster = position.bool().unbind(1)
    rules = {
        "final_stop": final & one_of(STOPS),
        "aspiration": initial & one_of(VOICED),
        "cluster": cluster,
        "vowel_quality": one_of(VOWELS),
        "interdental": one_of(("TH", "DH")),
        "other": torch.ones_like(final),
    }
    return torch.stack([rules[f] for f in FAMILIES], 1)


class NativeReference(nn.Module):
    """What native speech sounds like: the paper's canonical reference pool, plus GOP."""

    def __init__(self, dim: int = 1024):
        super().__init__()
        n = len(PHONES)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.register_buffer("prototypes", torch.zeros(n, dim))  # mean native frame per sound
        self.register_buffer("log_duration", torch.zeros(n, 2))  # mean and std per sound
        self.phone_classifier = nn.Linear(dim, n + 1).requires_grad_(False)

    def forward(self, frames, mask, phone, duration):
        """frames (B, T, D) already normalised. Returns cues that depend on the expected sound."""
        weight = (mask / mask.sum(1, keepdim=True))[..., None]
        similarity = F.normalize((frames * weight).sum(1), dim=-1) @ F.normalize(
            self.prototypes, dim=-1
        ).T
        posterior = (self.phone_classifier(frames).log_softmax(-1) * weight).sum(1)
        row = torch.arange(len(phone), device=phone.device)
        own_gop, own_sim = posterior[row, phone], similarity[row, phone]
        others = F.one_hot(phone, len(PHONES)).bool()
        rival_gop = posterior[:, :SILENCE].masked_fill(others, -1e4).max(1).values
        rival_sim = similarity.masked_fill(others, -1e4).max(1).values
        mean, std = self.log_duration[phone].unbind(-1)
        z_duration = (duration.clamp_min(0.01).log() - mean) / std.clamp_min(1e-3)
        cues = torch.stack(
            [own_sim, own_sim - rival_sim, own_gop / 5, (own_gop - rival_gop) / 5, z_duration], -1
        )
        return cues, posterior / 5


class DiagnosticHead(nn.Module):
    def __init__(self, dim: int = 1024, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.reference = NativeReference(dim)
        self.phone = nn.Embedding(len(PHONES) + 1, 32)
        self.frames = nn.Linear(3 * dim, hidden)
        inputs = hidden + 3 * 32 + 5 + (len(PHONES) + 1) + 3 + 2
        self.body = nn.Sequential(
            nn.LayerNorm(inputs), nn.Dropout(dropout),
            nn.Linear(inputs, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
        )  # fmt: skip
        self.correct = nn.Linear(hidden, 1)  # logit that the sound is wrong
        self.family = nn.Linear(hidden, len(FAMILIES))
        self.span = nn.Linear(hidden, 2)  # start and end corrections, in HuBERT frames
        # Set on development speakers after training.
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("shift", torch.tensor(0.0))
        self.register_buffer("threshold", torch.tensor(0.5))

    def forward(self, batch: dict) -> dict:
        ref = self.reference
        frames = (batch["frames"].float() - ref.mean) / ref.std
        mask = batch["mask"].float()
        edges = (batch["edges"].float() - ref.mean) / ref.std  # (B, 2, D): just outside the sound
        middle = (frames * (mask / mask.sum(1, keepdim=True))[..., None]).sum(1)
        cues, posterior = ref(frames, mask, batch["phones"][:, 1], batch["duration"])
        h = self.body(
            torch.cat(
                [
                    self.frames(torch.cat([edges[:, 0], middle, edges[:, 1]], -1)),
                    self.phone(batch["phones"]).flatten(1),  # previous, expected, next
                    cues, posterior, batch["position"].float(), batch["acoustic"].float(),
                ],
                -1,
            )
        )  # fmt: skip
        allowed = possible_families(batch["phones"][:, 1], batch["position"])
        return {
            "error": self.correct(h)[:, 0],
            "family": self.family(h).masked_fill(~allowed, -1e4),
            "span": self.span(h),
        }

    def probability(self, logit: torch.Tensor) -> torch.Tensor:
        """Calibrated probability that a sound is wrong."""
        return torch.sigmoid(self.scale * logit + self.shift)


def loss(out: dict, batch: dict) -> torch.Tensor:
    """BCE for correctness, CE for family (wrong sounds only), Huber for span corrections."""
    total = LOSS_WEIGHTS["correct"] * F.binary_cross_entropy_with_logits(
        out["error"], batch["error"]
    )
    wrong = batch["family"] >= 0
    if wrong.any():
        total = total + LOSS_WEIGHTS["family"] * F.cross_entropy(
            out["family"][wrong], batch["family"][wrong]
        )
    return total + LOSS_WEIGHTS["span"] * F.huber_loss(out["span"], batch["shift"])


def gather(frames: torch.Tensor, first: torch.Tensor, last: torch.Tensor, lo, hi, longest=50):
    """Cut sounds out of a long (N, D) frame table.

    first/last are inclusive row numbers; lo/hi are the rows of the utterance each sound belongs
    to. Sounds longer than `longest` frames (1 s) keep their first second.
    """
    last = torch.minimum(last, first + longest - 1)
    steps = torch.arange(int((last - first).max()) + 1, device=frames.device)
    rows = first[:, None] + steps
    mask = rows <= last[:, None]
    edges = torch.stack([torch.maximum(first - 1, lo), torch.minimum(last + 1, hi)], 1)
    return frames[torch.minimum(rows, last[:, None])], mask, frames[edges]
