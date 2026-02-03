"""
SentimentAnalysis - FastText-based sentiment classification for Amazon reviews.

This package provides modular tools for:
- Data preprocessing and text normalization
- FastText model training with hyperparameter tuning
- Model evaluation and metrics computation
- Result visualization and comparison
"""

__version__ = "0.1.0"

# Import key functions for easy access
from .preprocessing import (
    load_csv_raw_data,
    load_fasttext_formatted_txt,
    preprocess_text,
    format_fasttext_label,
    combine_text_with_title,
    combine_text_only,
    prepare_csv_for_fasttext,
    export_fasttext_file,
)

from .exceptions import DataLoadError, InvalidDataError

__all__ = [
    "load_csv_raw_data",
    "load_fasttext_formatted_txt",
    "preprocess_text",
    "format_fasttext_label",
    "combine_text_with_title",
    "combine_text_only",
    "prepare_csv_for_fasttext",
    "export_fasttext_file",
    "DataLoadError",
    "InvalidDataError",
]
