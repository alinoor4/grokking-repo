# Reproducing Grokking: Does Weight Decay Cause Generalization by Shrinking Weights?

Reproduces the "grokking" phenomenon from Power et al. 2022 on a modular
arithmetic task, then directly tests *why* weight decay induces it by tracking
weight norm during training — not just accuracy curves.

**Paper:** Power, Burda, Edwards, Babuschkin, Misra (2022), *"Grokking: Generalization
Beyond Overfitting on Small Algorithmic Datasets"* — [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)

## Setup

A 2-layer causal transformer (width 64, 4 heads — scaled down from the paper's
width 128 to run on a single CPU core) trained to predict `c` in `a / b = c (mod 97)`,
with `a`, `b`, `c`, and the operator/equals tokens fed as arbitrary discrete symbols
(no numeric structure given to the model). 50% of all valid equations used for
training, 50% held out for validation. AdamW optimizer, batch size 512.

> **Note on compute:** developed and run on a single CPU core. ~6000 steps
> takes ~3-4 minutes. If you have a GPU, bump `d_model` back to 128 (the
> paper's setting) and increase `--steps` — the CLI supports both.

## Hypothesis

The paper's central claim: for tasks like this, there exist two very different
solutions that both fit the training data perfectly — a **memorizing** solution
(effectively a lookup table, requiring large weights) and a **generalizing**
solution (the true modular-arithmetic rule, requiring small weights). Gradient
descent finds the memorizing solution first because it's higher-dimensional and
easier to reach; weight decay penalizes weight magnitude every step, which should
bias training toward the generalizing solution and shrink the delay between
"perfect training accuracy" and "perfect validation accuracy."

Prediction: increasing weight decay should (a) shrink the memorize→generalize gap,
up to a point, beyond which the penalty is too strong to fit the training data at
all; and (b) weight norm should visibly drop around the same time validation
accuracy rises.

## Experiment 1: Weight decay sweep

Fixed budget of 6000 steps, sweeping `weight_decay ∈ {0.0, 0.1, 1.0, 3.0}`.

| weight_decay | final train acc | final val acc | outcome |
|---|---|---|---|
| 0.0 | 100% | 1.7% | pure memorization, no generalization |
| 0.1 | 100% | 2.4% | still memorizing — too weak in this budget |
| 1.0 | 100% | 100% | fast, clean generalization |
| 3.0 | 17% | 12% | penalty too strong — can't even fit training data |

![Weight decay sweep](results/weight_decay_sweep.png)

A clear non-monotonic ("Goldilocks") relationship between weight decay strength
and outcome, consistent with the paper's own ablations.

## Experiment 2: Mechanism check — weight norm over training

To test *why* weight decay works (not just *that* it works), I logged total
parameter norm `||w||` at every eval step, for `wd ∈ {0.0, 1.0}`, 3 seeds each.

![Weight norm mechanism](results/weight_norm_mechanism.png)

- **wd = 0**: weight norm grows monotonically throughout training (≈87 → ≈98);
  validation accuracy stays flat near chance the entire time. No shrinkage,
  no generalization — consistent across all 3 seeds.
- **wd = 1.0**: weight norm collapses sharply in the first ~1000–2000 steps
  (≈87 → ≈25–30) at almost exactly the same steps where validation accuracy
  jumps from chance to ~100%. Consistent across all 3 seeds.

This is direct evidence for the proposed mechanism, not just the outcome: the
model's transition to the generalizing solution is temporally coupled to a
sharp drop in weight magnitude, exactly as the "small weights ↔ generalizing
solution" hypothesis predicts.

## What this does and doesn't establish

**Supports:**
- Weight decay strength causally affects whether/how fast this model
  generalizes, in a non-monotonic way (too little → no generalization in
  budget; right amount → fast generalization; too much → can't even fit
  training data).
- The weight-norm trace is consistent with the claimed mechanism (bias toward
  small-norm, generalizing solutions), across 3 seeds per condition.

**Does not establish (limitations, stated honestly):**
- Only one task (`div mod 97`) and one data split (50%) were tested here —
  the paper's claims span multiple operations and data fractions.
- 3 seeds gives basic variance information, not a rigorous statistical test.
- We haven't controlled for other confounds (learning rate, optimizer choice,
  batch size) independently of weight decay.
- Model was intentionally scaled down (width 64 vs. paper's 128) for CPU
  feasibility; larger-scale replication was not attempted.

## Repo structure

```
├── src/
│   ├── grok.py                     # model + dataset + training loop (CLI + importable)
│   ├── sweep_wd.py                 # weight decay sweep driver
│   ├── weight_norm_experiment.py   # mechanism probe (multi-seed, logs weight norm)
│   └── plot_results.py             # regenerates both plots from the JSON logs
├── results/
│   ├── weight_decay_sweep.png
│   ├── weight_norm_mechanism.png
│   ├── sweep_wd_all.json           # raw numbers behind the sweep plot
│   └── weight_norm_results.json    # raw numbers behind the mechanism plot
├── requirements.txt
└── LICENSE
```

## Running it

```bash
pip install -r requirements.txt

# single run
python src/grok.py --op div --p 97 --weight_decay 1.0 --steps 6000

# reproduce the weight decay sweep (results/sweep_wd_all.json)
python src/sweep_wd.py

# reproduce the multi-seed weight-norm mechanism check (results/weight_norm_results.json)
python src/weight_norm_experiment.py

# regenerate both plots from the JSON logs
python src/plot_results.py
```
