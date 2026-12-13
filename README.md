<img src="docs/assets/cover.png" alt="PSC: personalized sentence-level pronunciation coaching for Thai learners of English. Two spectrograms compare the words pack and back: pack has 50 milliseconds of air after the p, back has 6.">

# PSC: Personalized Sentence-Level Pronunciation Coaching

PSC listens to a learner read a sentence, finds the sound that went wrong, decides which error matters most for a Thai speaker, and returns one short tip they can act on.

[Paper, AIED 2026](https://doi.org/10.1007/978-3-032-29744-0_31) | [Diagnostic model](docs/speech-model.md) | [From the paper to the code](docs/spec.md) | [Cite](#cite)

> **This is a re-implementation written from the published paper, started in December 2026.**
> The original training code, checkpoints, recordings and study data are no longer available. The model here is trained on public recordings of Mandarin speakers, not Thai speakers, so its results cannot be compared with the paper's.

## What it does

<img src="docs/assets/practice-page.png" width="640" alt="The practice page after a recording. The word thought is highlighted in the sentence, with the tip: put your tongue lightly between your teeth and blow.">

This is the system's real reply to a test recording in which the experts heard a "d" at the start of "thought". It is one of its successes, chosen as an illustration. Most errors are missed: see [Results](#results).

```mermaid
flowchart LR
    L([Learner audio]) --> J[Judge<br>transcript and meaning]
    J -- wrong words --> R[Ask for the<br>sentence again]
    J -- right words --> S[Speaking<br>score every sound]
    S --> A[L1-aware adapter<br>rank by importance]
    A --> E[Evidence Card]
    E --> C[Coach<br>one short tip]
    C --> L
    classDef agent fill:#2034b4,stroke:#2034b4,color:#ffffff
    classDef result fill:#ff9d8a,stroke:#ff9d8a,color:#17204f
    class J,S,A,C agent
    class E result
```

| Part | Paper | State |
|---|---|---|
| L1-aware adapter, Thai profile | 2.3, Table 1 | Done |
| Evidence Card | 2.3, Fig. 2 | Done |
| Semantic gate, with Whisper | 2.4, Eq. 1 | Done |
| Coach prompt, guardrails, fallback | 2.5 | Done; works with any OpenAI-compatible model |
| Alignment, HuBERT features, diagnostic head | 2.2 | Done; trained on public data |
| Practice page | 3.2 | Done, as a local demo |
| IELTS band scores and their calibration | 2.6 | Not possible yet: no recordings with examiner bands |

## Try it

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

The decision logic has no dependencies and runs at once, on a diagnosis written by hand:

```bash
uv run python -m psc
```

For real audio, first install the Montreal Forced Aligner as described in [docs/speech-model.md](docs/speech-model.md#run-it). Then start the practice page and open http://localhost:8770 in Chrome or Edge:

```bash
uv run --extra speech python -m psc.web
```

Each recording takes about three seconds on a GPU server, nearly all of it alignment. The page listens on your own computer only and keeps no recordings.

By default the Coach answers with fixed templates. To use a language model, set `PSC_LLM_URL` (such as `http://localhost:8000/v1`), `PSC_LLM_MODEL` and, if needed, `PSC_LLM_KEY`. Replies that fail the guardrails are replaced with a template. The guardrails only check length, topic and wording: in a trial with Qwen3.5-4B, odd advice such as "Tighten your lips like a drum skin" still passed. Keep the templates for real learners.

Run the tests with `uv run --extra speech pytest`.

### Another first language

Copy `src/psc/configs/thai.json`, change the families and weights, and pass its path to `load_profile()`. The model does not need retraining.

## Results

### Reproduced here

On the official test split of [speechocean762](https://github.com/jimbozhang/speechocean762) (125 Mandarin speakers), mean of five seeds:

| Metric | Baseline | This model |
|---|---|---|
| Finding wrong sounds, average precision | 0.135 (GOP) | 0.174 ± 0.011 |
| Correlation with expert scores | 0.349 (GOP) | 0.403 ± 0.007 |
| Family macro-F1 | 0.561 (no audio) | 0.681 ± 0.024 |

At the cut-off the Coach uses, 27% of its corrections are right and it finds 4% of the errors. Most of the family gain comes from two families with only 12 test errors. It also misses "back" for "pack", the example on the cover. [The full results and limits](docs/speech-model.md#results) explain why.

### Reported in the paper

On the original Thai recordings, which are not available:

| Metric | CHAI | PSC |
|---|---|---|
| Span F1 @ IoU > 0.5 | 0.55 [0.51, 0.59] | 0.72 [0.69, 0.75] |
| Family macro-F1 | 0.58 [0.55, 0.61] | 0.74 [0.71, 0.77] |
| Pronunciation MAE (IELTS bands) | 0.43 | 0.38 |

The paper also reports an eight-week classroom study (N = 80) with a mean pronunciation gain of 0.85 bands for PSC and 0.32 for the control group.

## Before using it with learners

- The model corrects sounds that were fine and misses most that were not. It is a research baseline.
- Four of the five mouth cues are drafts that a pronunciation teacher or linguist still has to review. See [docs/spec.md](docs/spec.md#draft-teaching-content).
- It has never been tested on Thai speakers.

## Next

1. Record and label Thai speakers, even a small set. Nothing else here can show whether the model works for them.
2. Add [L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/), which has more examples of missing final consonants.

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

No license has been chosen for this code yet, so all rights are reserved. The trained weights and the cover use [speechocean762](https://www.openslr.org/101/) and [LibriSpeech](https://www.openslr.org/12/), both CC BY 4.0.
