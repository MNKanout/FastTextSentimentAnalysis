# Methodology

This document describes the dataset preparation, modeling approach, and experimental setup used to train a binary sentiment classifier with **FastText** on Amazon product reviews.

> Current, reproducible results are reported in the repository's README and the
> [pipeline notebook](notebooks/sentiment_analysis_pipeline.ipynb).

---

## Overview

**Task:** Predict sentiment polarity from review text.
**Model:** FastText supervised text classifier.
**Primary questions:**

1. Does including the **review title** improve performance compared to using review text alone?
2. Does **hyperparameter tuning** (FastText autotune / Optuna) improve performance compared to a baseline configuration?

---

## Data

### Dataset Fields

Each review record contains:

| Field | Description |
|-------|-------------|
| Score | Star rating (1–5) |
| Title | Review title |
| Text  | Review body |

### Label Mapping

The task is cast as **binary classification**:

- **Negative:** 1–2 stars
- **Positive:** 4–5 stars

Neutral 3-star reviews are excluded to reduce label ambiguity.

### FastText Input Format

FastText expects one training example per line:

```
__label__<class> <text>
```

---

## Preprocessing Pipeline

The pipeline converts raw CSV rows into FastText-ready `.txt` files.

1. **Cleaning and validation** — Drop rows with missing fields, standardize labels into FastText format (`__label__`).
2. **Class balance check** — Inspect class counts to ensure the dataset is not severely imbalanced.
3. **Feature construction** — Two text representations are compared:
   - *Text only:* `label + text`
   - *Title + text:* `label + title + text`
4. **Text normalization** — Remove special characters, collapse whitespace, convert to lowercase.
5. **Train/validation split** — 90/10 split for model selection (avoids leaking test data).
6. **Export** — Write `train.txt`, `valid.txt`, and `test.txt` in FastText format.

---

## Modeling

### Baseline Training

Train a supervised FastText model on `train.txt` with default hyperparameters (learning rate, epochs, embedding dimension, word n-grams). Exact values are stored in `config.yaml`.

### Title Ablation

To measure title impact:

1. Train/evaluate using **text only**.
2. Train/evaluate using **title + text**.
3. Compare accuracy on the same split and preprocessing.

### Hyperparameter Tuning

Two optimization methods are compared:

- **FastText autotune** — Built-in search within a time budget, tuned against the validation set.
- **Optuna** — Bayesian hyperparameter search over a defined search space (lr, epochs, dim, wordNgrams, etc.).

---

## Evaluation

Metrics reported:

- **Accuracy** (primary, for parity with earlier experiments)
- **Confusion matrix** for the best model

---

## Practical Considerations

- Large review datasets can stress memory and I/O. The pipeline prepares data as FastText text files and trains directly from disk.
- Deterministic splits (seeded sampling) and centralized configuration (`config.yaml`) ensure reproducibility.
