"""
Evaluation module for model metrics and comparison.

Provides functions for computing model performance metrics, comparing models,
and generating evaluation reports.
"""

from typing import Dict, Tuple, Any, Optional
import logging

import fasttext
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

import yaml
from pathlib import Path

from .exceptions import ModelNotFoundError

logger = logging.getLogger(__name__)


def _load_config() -> dict:
    """Load project configuration from config.yaml (cached)."""
    if not hasattr(_load_config, "_cache"):
        config_path = Path(__file__).parent.parent / "config.yaml"
        with open(config_path, "r", encoding="utf-8") as f:
            _load_config._cache = yaml.safe_load(f)
    return _load_config._cache


def compute_metrics(
    model: fasttext.FastText._FastText,
    test_file: str,
    k: Optional[int] = None,
) -> Dict[str, float]:
    """
    Compute comprehensive metrics for a fastText model.

    Parameters
    ----------
    model : fasttext.FastText._FastText
        Trained fastText model
    test_file : str
        Path to test file in fastText format (__label__ prefix)

    Returns
    -------
    Dict[str, float]
        Dictionary with keys:
        - 'accuracy': Accuracy (0-1 range)
        - 'samples': Number of test samples
        - 'loss': Cross-entropy loss (if available)

    Raises
    ------
    FileNotFoundError
        If test_file does not exist
    """
    if not model:
        raise ModelNotFoundError("Model is None or invalid")

    try:
        config_k = _load_config().get("fasttext", {}).get("evaluation", {}).get("k", 1)
        k_val = k if k is not None else config_k

        # fastText returns tuple: (samples, precision@k, recall@k)
        samples, precision_at_k, recall_at_k = model.test(test_file, k=k_val)
        logger.info(
            f"Test metrics - Samples: {samples}, P@{k_val}: {precision_at_k:.4f}, R@{k_val}: {recall_at_k:.4f}"
        )

        return {
            "accuracy": precision_at_k,
            "samples": samples,
            "recall_at_k": recall_at_k,
            "k": k_val,
        }
    except Exception as e:
        logger.error(f"Error computing metrics: {str(e)}")
        raise


def get_predictions(
    model: fasttext.FastText._FastText, texts: list
) -> Tuple[list, list]:
    """
    Get model predictions and confidence scores for a list of texts.

    Parameters
    ----------
    model : fasttext.FastText._FastText
        Trained fastText model
    texts : list
        List of text strings to predict

    Returns
    -------
    Tuple[list, list]
        Tuple of (predictions, confidence_scores)
        - predictions: List of predicted labels (str)
        - confidence_scores: List of confidence scores (float)

    Raises
    ------
    ModelNotFoundError
        If model is None or invalid
    """
    if not model:
        raise ModelNotFoundError("Model is None or invalid")

    predictions = []
    confidences = []
    prefix = _load_config().get("dataset", {}).get("label_prefix", "__label__")

    for text in texts:
        # fastText predict returns tuple: (labels, scores)
        label_tuple, score_tuple = model.predict(text)
        # labels and scores are tuples, extract first element
        label = label_tuple[0]
        if prefix and label.startswith(prefix):
            label = label[len(prefix):]
        score = score_tuple[0]
        predictions.append(label)
        confidences.append(score)

    return predictions, confidences


def compute_confusion_matrix(
    predictions: list, true_labels: list
) -> Tuple[np.ndarray, list]:
    """
    Compute confusion matrix from predictions and true labels.

    Parameters
    ----------
    predictions : list
        List of predicted labels (strings or integers)
    true_labels : list
        List of true labels (strings or integers)

    Returns
    -------
    Tuple[np.ndarray, list]
        Tuple of (confusion_matrix, labels)
        - confusion_matrix: 2D numpy array of shape (n_classes, n_classes)
        - labels: List of unique labels in sorted order

    Raises
    ------
    ValueError
        If predictions and true_labels have different lengths

    Examples
    --------
    >>> predictions = ['positive', 'negative', 'positive', 'negative']
    >>> true_labels = ['positive', 'positive', 'negative', 'negative']
    >>> cm, labels = compute_confusion_matrix(predictions, true_labels)
    >>> labels
    ['negative', 'positive']
    """
    if len(predictions) != len(true_labels):
        raise ValueError(
            f"Predictions ({len(predictions)}) and true_labels ({len(true_labels)}) "
            "must have the same length"
        )

    # Get unique labels and sort them
    unique_labels = sorted(set(true_labels + predictions))

    # Compute confusion matrix
    cm = confusion_matrix(true_labels, predictions, labels=unique_labels)

    logger.info(f"Computed confusion matrix for {len(unique_labels)} classes")

    return cm, unique_labels


def compare_models(
    baseline_metrics: Dict[str, float],
    enhanced_metrics: Dict[str, float],
    model_names: Tuple[str, str] = ("Baseline", "Enhanced"),
) -> Dict[str, Any]:
    """
    Compare metrics between two models.

    Parameters
    ----------
    baseline_metrics : Dict[str, float]
        Metrics dictionary from compute_metrics for baseline model
    enhanced_metrics : Dict[str, float]
        Metrics dictionary from compute_metrics for enhanced model
    model_names : Tuple[str, str], optional
        Names for the models (default: ("Baseline", "Enhanced"))

    Returns
    -------
    Dict[str, Any]
        Comparison results with keys:
        - 'baseline_accuracy': Baseline model accuracy
        - 'enhanced_accuracy': Enhanced model accuracy
        - 'improvement': Absolute improvement (enhanced - baseline)
        - 'improvement_pct': Percentage improvement
        - 'better_model': Name of the better model
        - 'detailed_metrics': Full metrics for both models
    """
    baseline_acc = baseline_metrics.get("accuracy", 0)
    enhanced_acc = enhanced_metrics.get("accuracy", 0)

    improvement = enhanced_acc - baseline_acc
    improvement_pct = (improvement / baseline_acc * 100) if baseline_acc > 0 else 0

    better = model_names[1] if enhanced_acc > baseline_acc else model_names[0]

    logger.info(
        f"Model Comparison: {model_names[0]} ({baseline_acc:.4f}) "
        f"vs {model_names[1]} ({enhanced_acc:.4f}) - "
        f"Improvement: {improvement_pct:.2f}%"
    )

    return {
        "baseline_accuracy": baseline_acc,
        "enhanced_accuracy": enhanced_acc,
        "improvement": improvement,
        "improvement_pct": improvement_pct,
        "better_model": better,
        "detailed_metrics": {
            model_names[0]: baseline_metrics,
            model_names[1]: enhanced_metrics,
        },
    }


def generate_report(
    model_name: str,
    metrics: Dict[str, float],
    predictions: Optional[list] = None,
    true_labels: Optional[list] = None,
) -> str:
    """
    Generate a formatted evaluation report.

    Parameters
    ----------
    model_name : str
        Name of the model
    metrics : Dict[str, float]
        Metrics dictionary from compute_metrics
    predictions : Optional[list]
        List of predictions (for detailed metrics)
    true_labels : Optional[list]
        List of true labels (for detailed metrics)

    Returns
    -------
    str
        Formatted evaluation report
    """
    report = f"\n{'='*60}\n"
    report += f"Evaluation Report: {model_name}\n"
    report += f"{'='*60}\n\n"

    report += "Test Metrics:\n"
    report += f"  Accuracy:  {metrics.get('accuracy', 0):.4f}\n"
    report += f"  Samples:   {int(metrics.get('samples', 0))}\n"
    if "loss" in metrics:
        report += f"  Loss:      {metrics.get('loss', 0):.4f}\n"

    # If predictions and labels provided, compute additional metrics
    if predictions is not None and true_labels is not None:
        if len(predictions) == len(true_labels):
            # Convert string labels to integers if needed for metrics
            try:
                unique_labels = sorted(set(true_labels + predictions))
                label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}

                y_true = [label_to_idx.get(label, 0) for label in true_labels]
                y_pred = [label_to_idx.get(label, 0) for label in predictions]

                precision = precision_score(y_true, y_pred, average="weighted")
                recall = recall_score(y_true, y_pred, average="weighted")
                f1 = f1_score(y_true, y_pred, average="weighted")

                report += "\nDetailed Metrics:\n"
                report += f"  Precision: {precision:.4f}\n"
                report += f"  Recall:    {recall:.4f}\n"
                report += f"  F1 Score:  {f1:.4f}\n"
            except Exception as e:
                logger.warning(f"Could not compute detailed metrics: {str(e)}")

    report += f"\n{'='*60}\n"
    return report


def print_report(report: str) -> None:
    """
    Print an evaluation report.

    Parameters
    ----------
    report : str
        Report string from generate_report
    """
    print(report)
    logger.info(report)
