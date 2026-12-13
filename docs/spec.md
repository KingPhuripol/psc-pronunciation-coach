# From the paper to the code

The published paper is the specification. Where the conference slides disagree with it, the code follows the paper.

## Implemented

| Paper | Code |
|---|---|
| 2.3 priority weight, prior added to the logits | `adapter.py` |
| Table 1 families and weights | `configs/thai.json` |
| 2.3 and Fig. 2 Evidence Card | `card.py` |
| 2.4 and Eq. 1 semantic gate | `judge.py` |
| 2.5 system prompt, verification, fallback | `coach.py` |
| 2.1 order of the agents | `pipeline.py` |
| 3.1 metrics | `metrics.py` |

## Choices the paper leaves open

| Question | What the paper says | What the code does |
|---|---|---|
| How a 1.5x weight is "added to the logits" | Weights are multipliers in Table 1 and additive priors in the text | Adds `log(W_c)`, which multiplies the odds by `W_c` |
| Which of several errors is coached | Table 1 describes the weight as a selection probability | Picks the highest `p_error * W_c`, so the same attempt always gives the same card |
| Values of `I_c`, `F_L1`, alpha, beta | Not given | Stores the final weights from Table 1 |
| Error detection threshold | Not given | 0.5, adjustable |
| Semantic gate threshold | Not given | 0.5, adjustable |
| Keywords for read-aloud items | Only role-play keywords are described | Every word in the sentence |
| Length limit | "Under 20 words" | At most 20, as on the slides |
| A reply that fails the checks | Replaced with a fallback template | One retry with a stricter prompt, as on the slides, then the fallback |
| Chain-of-thought before the reply | Mentioned, no prompt given | Not implemented |

## Known limit of the guardrails

The Coach checks match keywords, as the paper describes, so they cannot see negation. "No puff of air here" passes the aspiration check even though it is bad advice. This needs a stronger check before an LLM is connected for real learners.

## Draft teaching content

The paper gives a mouth cue and keywords for aspiration only. The other four mouth cues, all keyword lists except aspiration's, and all fallback replies were written for this repository. **A pronunciation teacher or linguist should review them before any learner uses them.** Cues marked `"cue_source": "draft"` in `thai.json` are the new ones.

The minimal pairs are the example words from Table 1. `cat / ca` and `think / tink` show the error but are not pairs of real English words, so they need better replacements too.

## For the diagnostic model

Architecture from section 2.2: MFA alignment, frozen HuBERT embeddings, cosine similarity to reference speech, VOT, frication energy and GOP, then a head for correctness (binary cross-entropy), error family (cross-entropy) and span (Huber).

These settings appear only on the slides, not in the paper, so treat them as a starting point:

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
