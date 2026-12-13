# Diagnostic model

This is the Speaking agent from section 2.2 of the paper, rebuilt and trained on public data. Read [Limits](#limits) before using it with learners.

## Data

| Data | Used for | Licence |
|---|---|---|
| [speechocean762](https://github.com/jimbozhang/speechocean762) at commit `613968e` | Training, development and test: 5,000 sentences by 250 Mandarin speakers, half of them children, each sound scored by five experts | [CC BY 4.0](https://www.openslr.org/101/) |
| [LibriSpeech dev-clean](https://www.openslr.org/12/) | Native reference: what each sound should look like | CC BY 4.0 |

The paper's Thai recordings are not available, and we found no open corpus of Thai-accented English with sound-level labels. [L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/) is a good next addition: it includes Vietnamese speakers, who also tend to drop final consonants. It is CC BY-NC 4.0 and each user has to request it.

The official test split (125 speakers) is kept apart. Development uses 25 speakers taken from the training split.

### From annotations to error families

The corpus records the expected sound and the sound that was heard, not an error family. [`labels.py`](../src/psc/speech/labels.py) maps them with our own rules, based on Table 1:

| Family | Rule | Train and dev | Test |
|---|---|---|---|
| Final stop | Word-final p, t, k, b, d, g missing or distorted | 100 | 62 |
| Aspiration | Word-initial p, t, k heard as b, d, g | 3 | 3 |
| Cluster | L, R, W, Y after the first consonant of a word missing | 15 | 9 |
| Vowel quality | Vowel heard as another vowel | 582 | 410 |
| Interdental | TH or DH distorted, or heard as another consonant | 50 | 39 |
| Other | Every other error | 1,241 | 889 |

An error is a sound with a mean expert score below 0.5 out of 2, the corpus's own cut-off for recording what was heard.

## Method

1. The Montreal Forced Aligner finds where each expected sound starts and ends.
2. A frozen HuBERT-Large (layer 12, chosen on development speakers) turns the audio into one vector every 20 ms.
3. Native speech supplies a prototype of each sound (for cosine similarity) and a linear sound classifier (for goodness of pronunciation, GOP).
4. Voice onset time and the share of energy above 3 kHz are measured from the waveform.
5. A small network with three outputs predicts whether the sound is wrong, which family the error belongs to, and how far the aligned edges are off. The losses are binary cross-entropy, cross-entropy and Huber, weighted 1.0 / 0.7 / 0.3.
6. Platt scaling on development speakers turns the first output into a probability.

Where the paper is silent, or the public data forced a change:

- **Graded targets.** The correctness target is the experts' mean score, not a yes or no. Chosen on development speakers.
- **Swapped targets.** Some correct sounds get a different expected sound, so a clear "d" becomes a wrong "t". This applies to 5% of the sounds it can apply to: vowels, t, d, and word-initial b and g. This creates aspiration, interdental and vowel errors that the corpus hardly contains. Also chosen on development speakers.
- **Span targets.** The corpus has no hand-marked boundaries. Training moves the aligned edges by up to two frames and the span output learns to move them back, so it can only imitate the aligner. The card therefore uses the aligner's edges.
- **Impossible families** are ruled out by position: the "k" in "six" cannot lack aspiration. This was added after a first run had been scored on the test split. See [Two runs](#two-runs).
- **Early stopping** uses average precision plus family macro-F1 on development speakers. Macro-F1 alone, as on the slides, would rest on a handful of rare errors.

## Results

Official test split, mean and standard deviation over five seeds. The full report, including every setting tried, is in [`results/speechocean762.json`](../results/speechocean762.json).

The test split has 47,369 sounds, of which 1,412 (3%) are wrong.

### Is the sound wrong?

| Metric | This model | GOP only |
|---|---|---|
| Correlation with expert scores | 0.403 ± 0.007 | 0.349 ± 0.001 |
| Average precision | 0.174 ± 0.011 | 0.135 ± 0.001 |
| F1 at the best development cut-off | 0.258 ± 0.012 | 0.219 ± 0.004 |

It is better than the GOP baseline on all three, but not by much. A sound is corrected only when its error probability is at least 0.5. At that cut-off the model is right about 27% of the time (precision 0.271 ± 0.085) and finds 4% of the errors (recall 0.044 ± 0.027).

The probability itself is well calibrated on average: expected calibration error 0.018 ± 0.001.

### Which kind of error is it?

F1 on the 1,412 wrong sounds. The baseline uses no audio: it always answers with the family most common for that sound in training.

| Family | Test errors | This model | No audio |
|---|---|---|---|
| Final stop | 62 | 0.698 | 0.715 |
| Aspiration | 3 | 0.492 | 0.000 |
| Cluster | 9 | 0.552 | 0.333 |
| Vowel quality | 410 | 0.746 | 0.712 |
| Interdental | 39 | 0.827 | 0.830 |
| Other | 889 | 0.768 | 0.777 |
| **Macro-F1** | 1,412 | **0.681 ± 0.024** | **0.561** |

Most of the difference in macro-F1 comes from aspiration and cluster, which have 12 errors between them. On the other families the model does about as well as the baseline, because the expected sound and its position already say most of the answer.

### Artificial errors

Correct test sounds given a wrong expected sound, and the share the model would correct at 0.5:

| Error | Sounds | Corrected |
|---|---|---|
| Aspiration (a "d" where "t" is expected) | 1,478 | 11% ± 11 |
| Interdental (a "t" or "d" where "th" is expected) | 5,254 | 57% ± 27 |

The large spread between seeds means this ability is not stable.

### Two runs

The test split was scored twice, so these numbers are not from a fully untouched test set. After the first run we ruled out impossible families and raised the cut-off for corrections from the best-F1 value to 0.5, because the first model corrected too much. A code review then found that the duration feature gave away the true edges in the span task, and that the report used a different cut-off from the coach. Both were fixed and everything was trained again.

The first run detected errors slightly better (average precision 0.190, best-cut-off F1 0.269) with layer 24. Development speakers chose layer 12 in the second run, and we kept that choice instead of picking by test score. The differences between layers were within the spread of the seeds.

## Limits

- **No Thai speech.** All training and test speakers are Mandarin speakers, and half of them are children. Nothing here shows how the model does on Thai speakers.
- **It misses most errors, and most of its corrections are wrong.** See the precision and recall above.
- **It misses the paper's own example.** A synthetic voice saying "back" for "pack" got an error probability of 0.06, so no card appeared. Missing aspiration matters most for Thai speakers, and the training data has three examples of it.
- **Aspiration and cluster scores rest on 3 and 9 test errors.** They can change a lot with one more example.
- **The span output only imitates the aligner.** It lowers the edge error from 1.18 to 0.68 frames on edges we moved ourselves. The corpus has no hand-marked edges, so the paper's span F1 cannot be computed.
- **One pronunciation per word.** The aligner expects the most common American form. Another correct form, such as "the" before a vowel, can be marked as an error.
- **Alignment is not fully repeatable.** Running MFA again moved 0.9% of learner sounds by more than 10 ms.

## Run it

Alignment needs the [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/), a separate conda program:

```bash
conda create -n mfa -c conda-forge montreal-forced-aligner
conda activate mfa
mfa model download acoustic english_us_arpa
mfa model download dictionary english_us_arpa
```

With `mfa` on your PATH, diagnose a 16 kHz recording. Every word has to be in the MFA dictionary. HuBERT (1.3 GB) is downloaded on first use.

```bash
uv run --extra speech python -m psc.speech.diagnose recording.wav "Please pack the blue bag today."
```

Use `ffmpeg -i input.m4a -ar 16000 -ac 1 recording.wav` to convert other formats. Add `--device cuda` for a GPU.

### Train it again

```bash
git clone https://github.com/jimbozhang/speechocean762 data/speechocean762
curl -L https://www.openslr.org/resources/12/dev-clean.tar.gz | tar xz -C data
python -m psc.speech.align --learner data/speechocean762 --native data/LibriSpeech/dev-clean --work work
python -m psc.speech.train encode --learner data/speechocean762 --work work
for layer in 12 18 24; do python -m psc.speech.train search --layer $layer --work work; done
python -m psc.speech.train fit --work work --out out
```

On one NVIDIA B200 the encoding takes about three minutes, the search about 30 minutes per layer and the final fit about two minutes. The cached frames need about 12 GB of disk. The released run used Python 3.12, torch 2.15.0, transformers 5.27.1 and MFA 3.4.5.

## Released weights

`src/psc/speech/head.pt` (2 MB) holds only the small network and the native reference, from seed 0, which was fixed before testing. It was trained on speechocean762 and LibriSpeech, both CC BY 4.0, so keep the attribution above if you redistribute it. HuBERT is downloaded from [facebook/hubert-large-ll60k](https://huggingface.co/facebook/hubert-large-ll60k).
