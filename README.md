# SentimentAnalysis
FastText-based sentiment analysis on Amazon review polarity data, focusing on feature engineering and hyperparameter optimization.

## Main Notebook

- [notebooks/sentiment_analysis_pipeline.ipynb](notebooks/sentiment_analysis_pipeline.ipynb) is the consolidated, end-to-end pipeline.
- Legacy notebooks are kept in [notebooks/archive/](notebooks/archive) for reference.

## Results

Results below are from the consolidated notebook run on the Amazon Review Polarity CSV dataset.

| Model | Method | Accuracy |
| --- | --- | --- |
| Baseline (text only) | baseline | 0.9276 |
| Baseline (with title) | baseline | 0.9428 |
| Autotune (with title) | autotune | 0.9422 |
| Optuna (with title) | optuna | 0.9435 |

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

## Approach

FastText supervised classification on Amazon reviews with binary sentiment labels. The pipeline compares text-only vs title-enhanced features, and evaluates FastText autotune and Optuna for hyperparameter optimization.

→ [Full methodology details](APPROACH.md)

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for preprocessing and module details.
