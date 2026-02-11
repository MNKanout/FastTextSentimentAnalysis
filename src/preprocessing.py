"""
Data loading and preprocessing functions for sentiment analysis.

This module handles two distinct workflows:
1. Raw data processing: Load CSV → Clean → Format → Export (for training)
2. Pre-formatted data loading: Load FastText TXT files (already processed)

Operations:
- Loading raw Amazon review CSV data and pre-formatted FastText TXT files
- Text normalization and cleaning
- FastText label formatting
- Exporting processed data to FastText format
"""

import re
from pathlib import Path
from typing import Optional, List

import yaml

import pandas as pd

from .exceptions import DataLoadError, InvalidDataError


_CONFIG_CACHE = None


def _load_config() -> dict:
    """Load project configuration from config.yaml (cached)."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is None:
        config_path = Path(__file__).parent.parent / "config.yaml"
        with open(config_path, "r", encoding="utf-8") as f:
            _CONFIG_CACHE = yaml.safe_load(f)
    return _CONFIG_CACHE


def load_csv_raw_data(
    csv_path: str,
    columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Load raw Amazon review CSV data (unprocessed).
    
    Loads raw review data with score, title, and text columns.
    This is the starting point for data preprocessing.
    
    Args:
        csv_path: Path to CSV file
        columns: Column names to use. If None, uses ['score', 'title', 'text']
        
    Returns:
        DataFrame with specified columns
        
    Raises:
        DataLoadError: If file not found or cannot be read
        InvalidDataError: If DataFrame is empty after loading
        
    Example:
        >>> df = load_csv_raw_data('data/raw/train.csv')
        >>> df.columns
        Index(['score', 'title', 'text'], dtype='object')
    """
    if columns is None:
        columns = ['score', 'title', 'text']
    
    csv_path = Path(csv_path)
    
    if not csv_path.exists():
        raise DataLoadError(f"CSV file not found: {csv_path}")
    
    try:
        df = pd.read_csv(csv_path, header=0, names=columns)
    except Exception as e:
        raise DataLoadError(f"Failed to read CSV file {csv_path}: {str(e)}")
    
    if df.empty:
        raise InvalidDataError(f"Loaded DataFrame is empty: {csv_path}")
    
    # Validate expected columns exist
    for col in columns:
        if col not in df.columns:
            raise InvalidDataError(f"Expected column '{col}' not found in DataFrame")
    
    return df


def load_fasttext_formatted_txt(txt_path: str) -> List[str]:
    """
    Load pre-formatted FastText training data.
    
    Loads TXT files that are already in FastText format (__label__X text).
    These are files that have been preprocessed and exported, ready for training.
    
    Args:
        txt_path: Path to .txt file (one example per line in FastText format)
        
    Returns:
        List of lines from file
        
    Raises:
        DataLoadError: If file not found or cannot be read
        InvalidDataError: If file is empty
        
    Example:
        >>> lines = load_fasttext_formatted_txt('data/processed/train.txt')
        >>> lines[0]
        '__label__5 This product is amazing'
    """
    txt_path = Path(txt_path)
    
    if not txt_path.exists():
        raise DataLoadError(f"TXT file not found: {txt_path}")
    
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except Exception as e:
        raise DataLoadError(f"Failed to read TXT file {txt_path}: {str(e)}")
    
    if not lines:
        raise InvalidDataError(f"TXT file is empty: {txt_path}")
    
    return lines


def preprocess_text(
    text: str,
    *,
    lowercase: Optional[bool] = None,
    remove_punctuation: Optional[bool] = None,
    normalize_whitespace: Optional[bool] = None,
    min_text_length: Optional[int] = None,
) -> str:
    """
    Clean and normalize text for FastText training.
    
    Operations are driven by config.yaml (preprocessing section) unless overridden:
    - Remove punctuation (keep alphanumeric, whitespace, apostrophes) when enabled
    - Normalize whitespace (collapse multiple spaces) when enabled
    - Convert to lowercase when enabled
    - Strip leading/trailing whitespace
    - Enforce minimum length; return empty string if below threshold
    
    Args:
        text: Raw text string to preprocess
        
    Returns:
        Cleaned and normalized text string
        
    Example:
        >>> preprocess_text("This is  AMAZING!!!  ")
        'this is amazing'
    """
    if not isinstance(text, str):
        text = str(text)

    config = _load_config().get("preprocessing", {})
    lowercase = config.get("lowercase", True) if lowercase is None else lowercase
    remove_punctuation = config.get("remove_punctuation", True) if remove_punctuation is None else remove_punctuation
    normalize_whitespace = config.get("normalize_whitespace", True) if normalize_whitespace is None else normalize_whitespace
    min_text_length = config.get("min_text_length", 1) if min_text_length is None else min_text_length

    cleaned = text

    if remove_punctuation:
        cleaned = re.sub(r"[^\w\s\']", " ", cleaned)
    if normalize_whitespace:
        cleaned = re.sub(r"\s+", " ", cleaned)
    if lowercase:
        cleaned = cleaned.lower()

    cleaned = cleaned.strip()

    # Drop text that is too short after cleaning (ignoring leading label token)
    text_only = cleaned
    if cleaned.startswith("__label__"):
        parts = cleaned.split(" ", 1)
        text_only = parts[1] if len(parts) > 1 else ""

    if len(text_only) < min_text_length:
        return ""

    return cleaned


def format_fasttext_label(
    score: pd.Series,
    *,
    label_prefix: Optional[str] = None,
    binary: bool = True
) -> pd.Series:
    """
    Convert numeric scores to FastText label format.

    If ``binary`` is True (default), map 1–2 → negative, 4–5 → positive and
    drop neutral 3-star rows. If set to False, keep original numeric labels.
    
    Args:
        score: Pandas Series of numeric scores
        label_prefix: Prefix for FastText labels (default from config: '__label__')
        binary: Whether to map scores to binary sentiment classes
        
    Returns:
        Series with formatted labels (e.g., '__label__positive')
        
    Raises:
        InvalidDataError: If scores are non-numeric or outside 1–5 when binary mapping
    """
    config_prefix = _load_config().get("dataset", {}).get("label_prefix", "__label__")
    prefix = label_prefix or config_prefix

    numeric_scores = pd.to_numeric(score, errors="coerce")
    if numeric_scores.isna().any():
        raise InvalidDataError("Scores must be numeric to format FastText labels")

    if not binary:
        return prefix + numeric_scores.astype(int).astype(str)

    neutral_mask = numeric_scores.eq(3)
    mapped = pd.Series(index=score.index, dtype="object")
    mapped[numeric_scores <= 2] = "negative"
    mapped[numeric_scores >= 4] = "positive"

    if mapped.isna().any():
        raise InvalidDataError("Scores must be in the range 1–5 for binary mapping")

    # Drop neutral rows
    mapped = mapped[~neutral_mask]
    return prefix + mapped


def combine_text_with_title(
    df: pd.DataFrame,
    label_col: str = 'score',
    title_col: str = 'title',
    text_col: str = 'text',
    output_col: str = 'combined'
) -> pd.DataFrame:
    """
    Combine label, title, and text into FastText training format.
    
    Creates a new column with format: "__label__5 title text"
    
    Args:
        df: Input DataFrame
        label_col: Name of label column
        title_col: Name of title column
        text_col: Name of text column
        output_col: Name of output combined column
        
    Returns:
        DataFrame with new combined column
        
    Raises:
        InvalidDataError: If required columns are missing
        
    Example:
        >>> df = pd.DataFrame({
        ...     'score': ['__label__5'],
        ...     'title': ['Great product'],
        ...     'text': ['Loved it']
        ... })
        >>> combine_text_with_title(df)
           score         title      text              combined
        0  __label__5  Great product  Loved it  __label__5 Great product Loved it
    """
    # Validate required columns exist
    required_cols = [label_col, title_col, text_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise InvalidDataError(f"Missing required columns: {missing_cols}")
    
    df = df.copy()
    df[output_col] = df[label_col] + ' ' + df[title_col] + ' ' + df[text_col]
    return df


def combine_text_only(
    df: pd.DataFrame,
    label_col: str = 'score',
    text_col: str = 'text',
    output_col: str = 'combined'
) -> pd.DataFrame:
    """
    Combine label and text into FastText training format (no title).
    
    Creates a new column with format: "__label__5 text"
    
    Args:
        df: Input DataFrame
        label_col: Name of label column
        text_col: Name of text column
        output_col: Name of output combined column
        
    Returns:
        DataFrame with new combined column
        
    Raises:
        InvalidDataError: If required columns are missing
    """
    # Validate required columns exist
    required_cols = [label_col, text_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise InvalidDataError(f"Missing required columns: {missing_cols}")
    
    df = df.copy()
    df[output_col] = df[label_col] + ' ' + df[text_col]
    return df


def prepare_csv_for_fasttext(
    csv_path: str,
    include_title: bool = True,
    preprocess: bool = True,
    columns: Optional[List[str]] = None,
    label_prefix: Optional[str] = None,
    binary_labels: bool = True,
) -> pd.DataFrame:
    """
    Load and prepare CSV data for FastText training.
    
    Complete pipeline:
    1. Load CSV
    2. Drop missing values
    3. Format labels (binary mapping by default)
    4. Combine text (with or without title)
    5. Preprocess text (optional)
    
    Args:
        csv_path: Path to CSV file
        include_title: Whether to include title in combined text
        preprocess: Whether to apply text preprocessing
        columns: Column names (default: ['score', 'title', 'text'])
        label_prefix: Override the FastText label prefix (default from config)
        binary_labels: Map 1–2 → negative, 4–5 → positive and drop 3-star rows
        
    Returns:
        Prepared DataFrame with 'combined' column ready for export
        
    Raises:
        DataLoadError: If file cannot be loaded
        InvalidDataError: If data is invalid or empty after processing
        
    Example:
        >>> df = prepare_csv_for_fasttext('train.csv', include_title=True)
        >>> df['combined'].iloc[0]
        '__label__5 great product loved it'
    """
    # Load data
    df = load_csv_raw_data(csv_path, columns)
    
    # Drop missing values
    initial_len = len(df)
    df = df.dropna()
    dropped = initial_len - len(df)

    if dropped > 0:
        print(f"Dropped {dropped} rows with missing values ({dropped/initial_len*100:.1f}%)")

    if df.empty:
        raise InvalidDataError("DataFrame is empty after dropping missing values")

    # Format labels (binary by default) and drop neutral rows
    formatted_labels = format_fasttext_label(
        df['score'], label_prefix=label_prefix, binary=binary_labels
    )
    df = df.loc[formatted_labels.index].copy()
    df['score'] = formatted_labels
    neutral_dropped = initial_len - len(df) - dropped
    if neutral_dropped > 0:
        print(f"Dropped {neutral_dropped} neutral (3-star) rows for binary labels")
    
    # Combine text
    if include_title:
        df = combine_text_with_title(df)
    else:
        df = combine_text_only(df)

    # Preprocess if requested
    if preprocess:
        df['combined'] = df['combined'].map(preprocess_text)

    # Drop rows with empty combined text or below min length after preprocessing
    before_len = len(df)
    df = df[df['combined'].str.strip() != '']
    after_len = len(df)
    if before_len != after_len:
        print(f"Dropped {before_len - after_len} rows with empty/short combined text")

    if df.empty:
        raise InvalidDataError("No data left after preprocessing and filtering")

    return df


def export_fasttext_file(
    df: pd.DataFrame,
    output_path: str,
    text_column: str = 'combined'
) -> None:
    """
    Export DataFrame to FastText format file.
    
    Writes one training example per line without header.
    
    Args:
        df: DataFrame with text column
        output_path: Path to output file
        text_column: Column name containing FastText-formatted text
        
    Raises:
        InvalidDataError: If text column is missing or DataFrame is empty
        IOError: If file cannot be written
        
    Example:
        >>> df = pd.DataFrame({'combined': ['__label__5 great', '__label__1 bad']})
        >>> export_fasttext_file(df, 'train.txt')
        # Creates train.txt with:
        # __label__5 great
        # __label__1 bad
    """
    if df.empty:
        raise InvalidDataError("Cannot export empty DataFrame")
    
    if text_column not in df.columns:
        raise InvalidDataError(f"Text column '{text_column}' not found in DataFrame")
    
    output_path = Path(output_path)
    
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, columns=[text_column], index=False, header=False)
    except Exception as e:
        raise IOError(f"Failed to write file {output_path}: {str(e)}")
