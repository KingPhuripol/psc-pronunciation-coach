# From the paper to the code

The published paper is the specification. Where the conference slides disagree with it, the code follows the paper.

## Implemented

| Paper | Code |
|---|---|
| 2.2 alignment, features, diagnostic head, losses | `speech/` |
| 2.3 priority weight, prior added to the logits | `adapter.py` |
| Table 1 families and weights | `configs/thai.json` |
| 2.3 and Fig. 2 Evidence Card | `card.py` |
| 2.4 and Eq. 1 semantic gate | `judge.py` |
| 2.5 system prompt, verification, fallback | `coach.py` |
| 2.1 order of the agents | `pipeline.py` |
| 3.2 practice page, Whisper, Coach model | `web/`, `llm.py` |
| 3.1 metrics | `metrics.py` |

## Choices the paper leaves open

| Question | What the paper says | What the code does |
|---|---|---|
| How a 1.5x weight is "added to the logits" | Weights are multipliers in Table 1 and additive priors in the text | Adds `log(W_c)`, which multiplies the odds by `W_c` |
| Which of several errors is coached | Table 1 describes the weight as a selection probability | Picks the highest `p_error * W_c`, so the same attempt always gives the same card |
| Values of `I_c`, `F_L1`, alpha, beta | Not given | Stores the final weights from Table 1 |
| Error detection threshold | Not given | 0.5 on a calibrated probability, adjustable |
| Semantic gate threshold | Not given | 0.5, adjustable |
| Keywords for read-aloud items | Only role-play keywords are described | Every word in the sentence |
| Length limit | "Under 20 words" | At most 20, as on the slides |
| A reply that fails the checks | Replaced with a fallback template | One retry with a stricter prompt, as on the slides, then the fallback |
| Error outside the five families | Not discussed | Detected as "other" and not coached |
| Calibration | A linear step, then isotonic, for IELTS bands | Platt scaling for the error probability. Bands need examiner scores, and we have no public recordings with them. An isotonic fit after a linear one equals the isotonic fit alone |
| Chain-of-thought before the reply | Mentioned, no prompt given | Not implemented |

## Known limit of the guardrails

The Coach checks match keywords, as the paper describes, so they cannot see negation. "No puff of air here" passes the aspiration check even though it is bad advice. They cannot judge whether advice makes sense either. This needs a stronger check before an LLM coaches real learners, so the Coach uses templates unless a model is set.

## Draft teaching content

The paper gives a mouth cue and keywords for aspiration only. The other four mouth cues, all keyword lists except aspiration's, and all fallback replies were written for this repository. **A pronunciation teacher or linguist should review them before any learner uses them.** Cues marked `"cue_source": "draft"` in `thai.json` are the new ones.

The minimal pairs are the example words from Table 1. `cat / ca` and `think / tink` show the error but are not pairs of real English words, so they need better replacements too.

## Training settings

[speech-model.md](speech-model.md) describes the model. These settings appear only on the conference slides, not in the paper. The code uses them, except for the split, which follows the public corpus:

| Setting | Value |
|---|---|
| Encoder | HuBERT-Large, about 316M parameters, frozen |
| Loss weights | correctness 1.0, family 0.7, span 0.3 |
| Optimiser | AdamW, learning rate 3e-4, weight decay 1e-2 |
| Schedule | 500 warm-up steps, cosine decay, up to 30 epochs |
| Batch | 64 segments, up to 4 s each |
| Dropout | 0.1 |
| Split | 120 / 20 / 20 speakers, no speaker in two splits |

One version of the slides lists different error families (liquids and past-tense endings instead of clusters and interdentals). The code uses the five in Table 1.

## Not available

Training code, model weights, the Thai learner recordings, examiner labels, the CEFR sentence bank, reference audio and the classroom study data.
