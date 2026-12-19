# Representation Beats Classifier: A Falsifiable In-Browser Demonstration, and the Integrity Checks That Make It Believable

**Research documentation / pre-submission draft**
Target: arXiv `cs.LG` / `cs.CV` · ICLR Blogposts · *Teaching ML* workshops

Artifact: <https://rchuvilev.github.io/dejavu/> ·
Studio: <https://rchuvilev.github.io/dejavu/studio.html> ·
Source: <https://github.com/rchuvilev/dejavu>

---

## Abstract (draft)

We present a browser-resident classification system in which a frozen
feature extractor feeds a softmax head small enough (**~1 KB**, 81
parameters in the demo configuration) to store in a database row, and we
use it to make one claim falsifiable in a single page load:
**representation dominates classifier**. A 26-dimensional
rotation-invariant encoding reaches **94.4%** where a 224-dimensional
absolute-orientation encoding reaches **38.9%** — *8.6× fewer
dimensions, ~56 points higher accuracy, byte-identical classifier*. We
show the mechanism rather than asserting it: under v1, rotating the same
square displaces its embedding **further (0.713)** than changing the
shape class does **(0.414)**, so within-class variation exceeds
between-class separation and no amount of training can succeed. We then
argue that the harder contribution is not the result but the
**integrity apparatus** required to believe any small-sample accuracy
figure, and report three bugs it caught that would each have produced a
publishable-looking but false number.

---

## 0. Results and controls at a glance

| Result | Control |
|---|---|
| **38.9% → 94.4%**, 224-d → 26-d, byte-identical classifier | **Shuffled labels collapse to chance: 31.1% vs 33.3%** |
| Rotation gap **0.713** > between-class **0.414** under v1 | Explains the failure mechanistically rather than asserting it |
| Audio separation **1.27 → 26.24** | One global offset replacing a textbook per-band default |
| Features **2.26** vs classifier-head exports **1.40** | The exact extracted tensor is recorded with the model |
| Models **~1 KB** | Inference uses the extractor recorded *in the model*, never the current selection |

**The control earned its keep:** equal-radius shapes let a circle cover
πr² and a triangle ~1.3r², so mean brightness alone identified the class.
A property test asserting *brightness must not predict the class* caught
it. Accuracy also swings **88.9–97.2%** with sample size alone, so the
suite asserts a band, never a point.

---

## 1. The core result

| representation | dim | inference | separation | test acc |
|---|---|---|---|---|
| v1 absolute orientation | 224 | ~3 ms | 0.99 | **38.9%** |
| **v2 rotation-invariant** | **26** | ~5 ms | 1.99 | **94.4%** |
| DINOv2-small CLS (pretrained) | 384 | ~2.1 s | 2.26 | **100.0%** |

The classifier is **identical** across rows. Only the encoding changes.

### v1 is a deliberately broken control, and that is the point

```
        rotation gap   between-class gap   ratio
v1         0.713            0.414          0.58   ← rotation dominates
v2         0.196            0.395          2.01   ← class dominates
```

A control that is *designed* to fail, and whose failure is *explained by
a measured ratio*, is worth more than another baseline that merely
scores lower. It converts "features matter" from a slogan into a
mechanism: when within-class variation exceeds between-class separation,
the Bayes-optimal classifier on that representation is already bad, and
capacity cannot repair it.

### Practical claim

**Measure the within/between ratio of your embedding before training
anything.** It is cheap, it predicts the ceiling, and it tells you
whether to buy a bigger model or a better feature. In this artifact the
answer was a 26-dimensional hand-built encoding beating a 224-d one.

---

## 2. The second finding: normalisation that destroys the signal

### Measurement

In the audio path, per-band mean subtraction — a routine, textbook
preprocessing step — forces each band's time-average to zero and
destroys spectral shape. Replacing it with **one global offset** moved
measured class separation from **1.27 to 26.24**: a **20×** improvement
from changing *where* the mean is subtracted, not *what model* consumes
it.

### Why it matters

Per-band (per-coefficient) normalisation is default behaviour in many
audio pipelines. When the discriminative information *is* the relative
level between bands, that default erases the label. This is the audio
analogue of §1: a representation decision, invisible in the model
architecture, dominating the outcome by more than any classifier choice
would.

### RQ1

Characterise the regime: as a function of how much class information
lives in inter-band ratios versus intra-band dynamics, where does
per-band normalisation cross from helpful to harmful? Deliverable: a
decision rule practitioners can apply without an ablation.

---

## 3. The third finding: pretrained ≠ pretrained

### Measurement

Most ImageNet-era exports ship a **classifier head**, not features.
Measured separation: **1.40 for classifier-head exports versus 2.26 for
true features** (DINOv2-small `last_hidden_state`).

### Why it matters

"We used a pretrained backbone" is underspecified in a way that changes
results by a wide margin. A logit vector is a 1000-way *decision*
projected for ImageNet classes; a hidden state is a representation. For
transfer to classes ImageNet never had, the difference is large and
systematic.

### Practical claim

**Report the exact tensor you extract, not just the model name.** This
is a reproducibility defect that is nearly invisible in papers and is
trivially fixable.

---

## 4. The contribution that matters most: integrity apparatus

Accuracy on a small sample is **not evidence**. The artifact treats this
as a first-class engineering problem, and the checks are the part most
worth transferring.

Every training run asserts:

| Check | The false result it prevents |
|---|---|
| train/test keys disjoint, no duplicate vectors | testing on memorised data |
| test images are not near-copies of training ones | leakage that disjointness alone misses |
| balanced test set | majority-class accuracy read as skill |
| 5-fold stratified CV agreement | single-split luck |
| **shuffled labels must collapse to chance** | the decisive one |

### The decisive check

With more features than samples, a head that memorised noise still
scores high. Permuting labels must destroy performance. **Measured:
31.1% against 33.3% chance** — the model learns nothing from noise,
therefore its real score reflects signal.

> This is the single most transferable idea in the artifact. A reported
> accuracy without a shuffled-label control is an unfalsified claim, and
> running the control costs one training pass.

### Bugs the apparatus actually caught

1. **Brightness leaked the label.** An earlier generator sized shapes by
   equal *radius* — but a circle covers πr² and a triangle only ~1.3r².
   Mean brightness alone identified the class. A property test asserting
   *brightness must not predict the class* caught it; shapes are now
   sized for equal filled **area**.
2. **Accuracy swings 88.9–97.2% purely with sample size** — so a tight
   assertion on an accuracy figure is itself a bug, and the test suite
   encodes the band rather than a point.
3. **Duplicate feature vectors** inflate scores silently when the same
   sample lands in both splits; detection plus one-click removal is in
   the UI, not just the test suite.

### Practical claim

**Finding 1 is only believable because of §4.** A 56-point gap is
exactly the kind of result that is usually an artifact. The integrity
apparatus is what converts it from a suspicious number into a reportable
one — and it is reusable independently of this artifact.

---

## 5. Why ~1 KB models are a research setting, not a gimmick

A frozen extractor plus a softmax head yields a model that **fits in a
database row** and trains in a browser tab from a handful of examples.
That is not a scaled-down version of a real setting; it *is* the setting
for on-device personalisation, privacy-constrained deployment, and
per-user models that cannot be centrally trained.

Design decisions this forces, all implemented:

- **Inference always uses the extractor recorded in the model**, never
  the currently selected one — two embedding spaces are incomparable, so
  a mismatch yields confident nonsense rather than a visible error.
- **Trainability gating**: refuses <2 labels or <3 examples per label;
  warns above 5:1 imbalance instead of training a majority-class
  predictor.
- **25% stratified holdout per label**, with integrity checks run only
  when the split is large enough to mean anything — and the UI says the
  score is on training data when it is not.

### RQ2

Quantify the exchange rate: across few-shot budgets (3, 5, 10, 25
examples per class), plot hand-crafted 26-d against frozen DINOv2 384-d
at matched **wall-clock** cost (~5 ms versus ~2.1 s per image, a 420×
gap). Hypothesis: a crossover exists below which the cheap
representation wins on accuracy-per-second, and its location is the
number practitioners actually need.

---

## 6. Joint claim with the sibling artifact

`dino-coach` independently finds that a physics-derived scalar
(time-to-contact) is **2.8× more predictive** than the raw distance it
is computed from, with the largest benefit in the lowest-capacity
learners. Combined with §1:

> **Representation engineering substitutes for model capacity in
> resource-constrained online learning** — supervised and reinforcement,
> both in-browser, both reproducible by opening a URL.

Two independent domains, one mechanism, both measured.

---

## 7. What must be added before submission

1. **Confidence intervals on every accuracy figure.** Given the measured
   88.9–97.2% swing with sample size, point estimates are indefensible.
2. **Per-class results**, not aggregate accuracy, on the three-class
   demo.
3. **A second real-world dataset** beyond synthetic shapes — the shapes
   demo proves the mechanism, not generality.
4. **Statistical test on the 1.27 → 26.24 separation improvement**, with
   the sample size that produced it.
5. **Formal definition of "separation"** used throughout, with the
   estimator and its bias stated.
6. **Human baseline** on the shapes task to bound the ceiling.

## 8. Threats to validity

- **Synthetic data.** The v1/v2 contrast is sharpest precisely because
  shapes are synthetic. Generality must be argued separately.
- **Single author, single implementation.** v1 may be weaker than a
  competent absolute-orientation encoding would be. Mitigate by stating
  v1's construction fully and inviting a stronger control.
- **Browser timing.** The ~5 ms versus ~2.1 s comparison depends on
  hardware; report the device and the distribution.
- **Separation is not accuracy.** Report both; do not let a separation
  improvement stand in for a task result.

## 9. Anchor citations

- Carlini et al. / Kaufman et al. — leakage in ML evaluation
- Oquab et al., *DINOv2*, 2023 — the frozen-feature baseline used here
- Smith et al., *Teachable Machine* — browser frozen-extractor lineage
- Recht et al., *Do ImageNet Classifiers Generalize to ImageNet?*, 2019
- Bengio et al., *Representation Learning: A Review*, TPAMI 2013
