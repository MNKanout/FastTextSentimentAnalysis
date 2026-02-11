# SentimentAnalysis

Practical large-scale sentiment classification using FastText on Amazon customer reviews, exploring feature engineering and efficiency-focused NLP workflows. The project investigates how lightweight NLP approaches can achieve competitive performance while maintaining scalability and low computational overhead.

---

## Problem Framing

Large-scale customer feedback analysis requires models that balance predictive performance with computational efficiency. While modern transformer-based models can achieve strong accuracy, they may introduce unnecessary complexity or resource overhead for many production scenarios. In addition to model experimentation, the project emphasizes building a modular and reusable ML experimentation architecture. The pipeline separates preprocessing, training, evaluation, and configuration to reflect real-world applied machine learning workflows and improve reproducibility.


This project explores practical sentiment classification using FastText on the Amazon Review Polarity dataset, focusing on:

- Efficient large-scale text classification
- Feature engineering strategies (review body vs. title + body)
- Hyperparameter optimization workflows
- Accuracy vs computational efficiency tradeoffs

The objective is to evaluate realistic NLP workflows where simplicity, speed, and scalability are considered alongside model performance.

---

## Key Results (TL;DR)

- FastText baseline achieved ~92.7% accuracy using review text only.
- Incorporating review titles improved performance to ~94.3%.
- Hyperparameter optimization (Autotune and Optuna) provided incremental gains while maintaining efficiency.
- Results demonstrate that lightweight NLP models can achieve competitive performance without heavy deep learning architectures.

---

## Main Notebook

- `notebooks/sentiment_analysis_pipeline.ipynb` is the consolidated, end-to-end pipeline.
- Legacy notebooks are kept in `notebooks/archive/` for reference.

---

## Results

Results below are from the consolidated notebook run on the Amazon Review Polarity CSV dataset.

| Model | Method | Accuracy |
| --- | --- | --- |
| Baseline (text only) | baseline | 0.9276 |
| Baseline (with title) | baseline | 0.9428 |
| Autotune (with title) | autotune | 0.9422 |
| Optuna (with title) | optuna | 0.9435 |

---

## Model Choice Rationale

FastText was selected due to its strong performance-to-compute ratio for large-scale text classification tasks. Compared to transformer-based architectures, FastText offers:

- Fast training and inference
- Low memory requirements
- Robust performance on large datasets
- Simpler experimentation and deployment workflows

This project emphasizes practical model selection decisions where computational efficiency and scalability are prioritized alongside accuracy. Transformer-based architectures were intentionally avoided to prioritize lightweight experimentation, faster iteration cycles, and reduced computational requirements. The project focuses on evaluating practical NLP solutions where efficiency and simplicity are important constraints.
---

## Quickstart

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Download the dataset and place CSVs in `data/raw/` as `train.csv` and `test.csv`.

3. Run the notebook:

```bash
jupyter notebook notebooks/sentiment_analysis_pipeline.ipynb
```

## Data Source

- Kaggle dataset: https://www.kaggle.com/datasets/nourkanout/amazon-review-polarity-csv/data

> Note: The processed `.ft.txt` files shipped in `data/processed/` were generated with 1–5 star labels. To follow the documented binary setup (1–2 negative, 4–5 positive, drop 3), regenerate processed files using the preprocessing pipeline.

## Approach

FastText supervised classification on Amazon reviews with binary sentiment labels (1–2 stars negative, 4–5 stars positive; 3-star neutral dropped). The pipeline compares text-only vs title-enhanced features, and evaluates FastText autotune and Optuna for hyperparameter optimization.

→ [Full methodology details](APPROACH.md)

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for preprocessing and module details.

## Key Insights and Tradeoffs

- Feature engineering (combining review title and body text) provided larger performance improvements than aggressive hyperparameter tuning alone.

- FastText provides strong baseline performance without requiring complex deep learning infrastructure.

- Hyperparameter optimization yielded incremental gains compared to representation-level improvements.

- Lightweight NLP approaches remain effective for many real-world sentiment analysis scenarios where efficiency is critical.

## Project Scope

This project focuses on structured experimentation and workflow design rather than production deployment. The objective is to demonstrate practical NLP experimentation, model evaluation, and tradeoff analysis within a scalable data science pipeline representative of real-world workflows.

See [LICENSE](LICENSE) for details.