# PSC: Personalized Sentence-Level Pronunciation Coaching

Code for "PSC: Personalized Sentence-Level Pronunciation Coaching Framework for Thai EFL Learners", AIED 2026 ([doi:10.1007/978-3-032-29744-0_31](https://doi.org/10.1007/978-3-032-29744-0_31)).

> **This is a re-implementation written from the published paper, started in December 2026.**
> The original training code, checkpoints, recordings and study data are no longer available and are not in this repository. The results below come from the paper and have not been reproduced with this code.

PSC finds the word a learner mispronounced, decides which error matters most for a Thai speaker, and returns one short tip they can act on.

```mermaid
flowchart LR
    L([Learner audio]) --> J[Judge: transcript + semantic gate]
    J -- wrong content --> R[Ask for the sentence again]
    J -- content ok --> S[Speaking: diagnosis]
    S --> A[L1-aware adapter]
    A --> E[Evidence Card]
    E --> C[Coach: one tip, up to 20 words]
    C --> L
```

## Status

| Part | Paper | State |
|---|---|---|
| L1-aware adapter, Thai profile | 2.3, Table 1 | Done |
| Evidence Card | 2.3, Fig. 2 | Done |
| Semantic gate | 2.4, Eq. 1 | Done |
| Coach prompt, guardrails, fallback | 2.5 | Done; no LLM connected yet |
| MAE, span F1, family macro-F1, FixRate | 3.1 | Done |
| Forced alignment, HuBERT features, diagnostic head | 2.2 | Not started |
| Band scoring and calibration | 2.6 | Not started |
| Whisper ASR, Gemini, web app | 3.2 | Not started |

There is no speech model here yet, so the code cannot diagnose a recording. The demo uses a hand-written diagnosis.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer. The package has no runtime dependencies.

```bash
uv run python -m psc   # the paper's "Please pack the blue bag today." example
uv run pytest
```

To support another first language, copy `src/psc/configs/thai.json`, change the families and weights, and pass its path to `load_profile()`.

## Results

### Reported in the paper

| Metric | CHAI | PSC |
|---|---|---|
| Span F1 @ IoU > 0.5 | 0.55 [0.51, 0.59] | 0.72 [0.69, 0.75] |
| Family macro-F1 | 0.58 [0.55, 0.61] | 0.74 [0.71, 0.77] |
| Pronunciation MAE (IELTS bands) | 0.43 | 0.38 |

The paper also reports an eight-week classroom study (N = 80) with a mean pronunciation gain of 0.85 bands for PSC and 0.32 for the control group.

### Reproduced here

None yet.

## Roadmap

1. **Diagnostic model.** Forced alignment, a frozen HuBERT encoder, the three-task head and calibration, trained on public data. The results will differ from the paper because the original Thai corpus is not available.
2. **Web app.** Record a sentence, then get a transcript, an Evidence Card and a tip.

[docs/spec.md](docs/spec.md) maps each part of the paper to the code and lists what the paper leaves open.

## Cite

```bibtex
@inproceedings{polasa2026psc,
  title     = {{PSC}: Personalized Sentence-Level Pronunciation Coaching Framework for {Thai} {EFL} Learners},
  author    = {Polasa, Phurinat and Rodjananant, Narabodee and Thanadunpremdet, Thanapon and Laoaree, Settapun and Kruawuthikun, Chonlana and Kritsuthikul, Nattapol},
  booktitle = {Artificial Intelligence in Education},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  year      = {2026},
  doi       = {10.1007/978-3-032-29744-0_31}
}
```

No license has been chosen yet, so all rights are reserved.
