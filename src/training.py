"""
Model training functions for FastText sentiment analysis.

This module provides functions for training FastText models with support for:
- Baseline training
- Hyperparameter tuning with FastText autotune
- Optuna-based hyperparameter search
- Model checkpointing and metadata tracking
"""

import json
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from collections import Counter

import fasttext
import optuna
import yaml
from sklearn.model_selection import train_test_split

from .exceptions import DataLoadError, InvalidDataError, TrainingError, ModelNotFoundError
from .models import TrainingResult


def _load_config() -> Dict[str, Any]:
    """Load configuration from config.yaml."""
    config_path = Path(__file__).parent.parent / 'config.yaml'
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def _train_baseline(
    train_path: Path,
    hyperparameters: Dict[str, Any],
    verbose: int
) -> Tuple[fasttext.FastText._FastText, Dict[str, Any]]:
    """Train a baseline FastText model with given hyperparameters."""
    model = fasttext.train_supervised(
        input=str(train_path),
        lr=hyperparameters['lr'],
        epoch=hyperparameters['epoch'],
        wordNgrams=hyperparameters['wordNgrams'],
        dim=hyperparameters['dim'],
        ws=hyperparameters['ws'],
        minCount=hyperparameters['minCount'],
        loss=hyperparameters['loss'],
        verbose=verbose
    )
    return model, hyperparameters


def _train_autotune(
    train_path: Path,
    valid_path: Path,
    duration: int,
    metric: str,
    verbose: int
) -> Tuple[fasttext.FastText._FastText, Dict[str, Any]]:
    """Train a FastText model using built-in autotune."""
    model = fasttext.train_supervised(
        input=str(train_path),
        autotuneValidationFile=str(valid_path),
        autotuneMetric=metric,
        autotuneDuration=duration,
        verbose=verbose
    )
    hyperparameters = {
        'autotune_duration': duration,
        'autotune_metric': metric
    }
    return model, hyperparameters


def _optuna_objective(
    trial: optuna.Trial,
    train_file: str,
    valid_file: str,
    search_space: Dict[str, Any],
    verbose: int,
    metric: str
) -> float:
    """Objective function for Optuna - samples hyperparameters and returns validation accuracy."""
    lr = trial.suggest_float('lr', search_space['lr'][0], search_space['lr'][1])
    epoch = trial.suggest_int('epoch', search_space['epoch'][0], search_space['epoch'][1])
    wordNgrams = trial.suggest_int('wordNgrams', search_space['wordNgrams'][0], search_space['wordNgrams'][1])
    dim = trial.suggest_int('dim', search_space['dim'][0], search_space['dim'][1])
    ws = trial.suggest_int('ws', search_space['ws'][0], search_space['ws'][1])
    minCount = trial.suggest_int('minCount', search_space['minCount'][0], search_space['minCount'][1])
    
    model = fasttext.train_supervised(
        input=train_file,
        lr=lr,
        epoch=epoch,
        wordNgrams=wordNgrams,
        dim=dim,
        ws=ws,
        minCount=minCount,
        verbose=verbose
    )
    
    result = model.test(valid_file)

    # FastText returns (n, precision, recall). Treat precision as accuracy/P@1.
    if metric == 'recall':
        return result[2]
    return result[1]


def _train_optuna(
    train_path: Path,
    valid_path: Path,
    n_trials: int,
    search_space: Dict[str, Any],
    verbose: int,
    metric: str
) -> Tuple[fasttext.FastText._FastText, Dict[str, Any], optuna.Study]:
    """Train a FastText model using Optuna hyperparameter optimization."""
    study = optuna.create_study(direction='maximize')
    study.optimize(
        lambda trial: _optuna_objective(
            trial, str(train_path), str(valid_path), search_space, verbose, metric
        ),
        n_trials=n_trials
    )
    
    # Train final model with best parameters
    best = study.best_params
    best_model = fasttext.train_supervised(
        input=str(train_path),
        lr=best['lr'],
        epoch=best['epoch'],
        wordNgrams=best['wordNgrams'],
        dim=best['dim'],
        ws=best['ws'],
        minCount=best['minCount'],
        verbose=verbose
    )
    
    return best_model, best, study


def train_model(
    train_file: str,
    validation_file: Optional[str] = None,
    method: str = 'baseline',
    hyperparameters: Optional[Dict[str, Any]] = None,
    autotune_duration: Optional[int] = None,
    autotune_metric: Optional[str] = None,
    optuna_trials: Optional[int] = None,
    optuna_search_space: Optional[Dict[str, Any]] = None,
    optuna_metric: Optional[str] = None,
    verbose: Optional[int] = None
) -> TrainingResult:
    """
    Train a FastText model using one of three methods.
    
    All default parameters are read from config.yaml. You can override them by
    passing explicit values.
    
    Args:
        train_file: Path to FastText-formatted training file
        validation_file: Path to validation file (required for 'autotune' and 'optuna')
        method: Training method - 'baseline', 'autotune', or 'optuna'
        hyperparameters: Dict of hyperparameters for baseline training (overrides config)
        autotune_duration: Duration in seconds for FastText autotune (overrides config)
        autotune_metric: Metric to optimize for autotune (overrides config)
        optuna_trials: Number of trials for Optuna optimization (overrides config)
        optuna_search_space: Custom search space for Optuna (overrides config)
        optuna_metric: Metric to maximize for Optuna (overrides config)
        verbose: Verbosity level (0=silent, 1=progress, 2=detailed, overrides config)
        
    Returns:
        TrainingResult containing:
            - model: Trained FastText model
            - method: Training method used
            - hyperparameters: Final hyperparameters
            - study: Optuna study (only for method='optuna')
            - metadata: Training metadata with timestamp
        
    Raises:
        DataLoadError: If training/validation files cannot be read
        InvalidDataError: If method or parameters are invalid
        TrainingError: If training fails
        
    Examples:
        >>> result = train_model('train.txt', method='baseline')
        >>> print(result.method)
        'baseline'
        >>> print(result.hyperparameters)
        {'lr': 0.1, 'epoch': 25, ...}
        
        >>> result = train_model('train.txt', 'valid.txt', method='optuna')
        >>> if result.study:
        ...     print(result.study.best_params)
    """
    # Load config
    config = _load_config()
    
    # Validate method
    valid_methods = ['baseline', 'autotune', 'optuna']
    if method not in valid_methods:
        raise InvalidDataError(
            f"Invalid method '{method}'. Must be one of {valid_methods}"
        )
    
    # Validate files
    train_path = Path(train_file)
    if not train_path.exists():
        raise DataLoadError(f"Training file not found: {train_file}")
    
    if method in ['autotune', 'optuna']:
        if not validation_file:
            raise InvalidDataError(
                f"validation_file is required for method '{method}'"
            )
        valid_path = Path(validation_file)
        if not valid_path.exists():
            raise DataLoadError(f"Validation file not found: {validation_file}")
    
    # Get verbose level from config if not provided
    if verbose is None:
        log_level = config.get('logging', {}).get('level', 'INFO')
        verbose = 2 if log_level == 'DEBUG' else 1 if log_level == 'INFO' else 0
    
    try:
        if method == 'baseline':
            # Merge user hyperparameters with config defaults
            default_params = config['fasttext']['baseline']
            if hyperparameters is not None:
                merged_params = {**default_params, **hyperparameters}
            else:
                merged_params = default_params
            model, final_params = _train_baseline(train_path, merged_params, verbose)
            return TrainingResult(
                model=model,
                method=method,
                hyperparameters=final_params
            )
            
        elif method == 'autotune':
            if autotune_duration is None:
                autotune_duration = config['fasttext']['autotune']['duration']
            if autotune_metric is None:
                autotune_metric = config['fasttext']['autotune']['metric']
            model, final_params = _train_autotune(
                train_path, valid_path, autotune_duration, autotune_metric, verbose
            )
            return TrainingResult(
                model=model,
                method=method,
                hyperparameters=final_params
            )
            
        else:  # method == 'optuna'
            if optuna_trials is None:
                optuna_trials = config['hyperparameter_search']['optuna']['n_trials']
            if optuna_search_space is None:
                optuna_search_space = config['hyperparameter_search']['optuna']['search_space']
            if optuna_metric is None:
                optuna_metric = config['hyperparameter_search']['optuna'].get('metric', 'accuracy')
            model, final_params, study = _train_optuna(
                train_path, valid_path, optuna_trials, optuna_search_space, verbose, optuna_metric
            )
            return TrainingResult(
                model=model,
                method=method,
                hyperparameters=final_params,
                study=study
            )
            
    except Exception as e:
        raise TrainingError(f"Training failed with method '{method}': {str(e)}")


def create_train_valid_split(
    input_file: str,
    train_output: str,
    valid_output: str,
    valid_size: Optional[float] = None,
    random_state: Optional[int] = None
) -> Tuple[str, str]:
    """
    Split a FastText training file into train and validation sets.
    
    IMPORTANT: This function should be used on TRAINING data only, not test data.
    The original Optuna implementation had a bug where it used test data for this split.
    
    Default split size and random state are read from config.yaml.
    
    Args:
        input_file: Path to input FastText file (training data)
        train_output: Path for training output file
        valid_output: Path for validation output file
        valid_size: Fraction for validation set (0-1), overrides config
        random_state: Random seed for reproducibility, overrides config
        
    Returns:
        Tuple of (train_output_path, valid_output_path)
        
    Raises:
        DataLoadError: If input file cannot be read
        InvalidDataError: If valid_size is invalid
        IOError: If output files cannot be written
        
    Example:
        >>> train_path, valid_path = create_train_valid_split(
        ...     'data/processed/train.txt',
        ...     'data/processed/train_split.txt',
        ...     'data/processed/valid_split.txt'
        ... )
    """
    # Load config for defaults
    config = _load_config()
    split_config = config['split']
    
    if valid_size is None:
        valid_size = split_config['validation_size']
    if random_state is None:
        random_state = split_config['random_state']
    stratify_flag = split_config.get('stratify', False)
    
    if not 0 < valid_size < 1:
        raise InvalidDataError(f"valid_size must be between 0 and 1, got {valid_size}")
    
    input_path = Path(input_file)
    if not input_path.exists():
        raise DataLoadError(f"Input file not found: {input_file}")
    
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            data = f.readlines()
    except Exception as e:
        raise DataLoadError(f"Failed to read input file {input_file}: {str(e)}")
    
    if not data:
        raise InvalidDataError(f"Input file is empty: {input_file}")
    
    # Extract labels for optional stratification
    labels = [line.split()[0] for line in data if line.strip()]
    stratify_labels = None
    if stratify_flag:
        counts = Counter(labels)
        if len(counts) > 1 and min(counts.values()) >= 2:
            stratify_labels = labels

    # Split data
    train_data, valid_data = train_test_split(
        data,
        test_size=valid_size,
        random_state=random_state,
        stratify=stratify_labels
    )
    
    # Write output files
    try:
        Path(train_output).parent.mkdir(parents=True, exist_ok=True)
        Path(valid_output).parent.mkdir(parents=True, exist_ok=True)
        
        with open(train_output, 'w', encoding='utf-8') as f:
            f.writelines(train_data)
        
        with open(valid_output, 'w', encoding='utf-8') as f:
            f.writelines(valid_data)
            
        return train_output, valid_output
    except Exception as e:
        raise IOError(f"Failed to write split files: {str(e)}")


def save_model(
    model: fasttext.FastText._FastText,
    model_path: str,
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Save FastText model with optional metadata.
    
    Args:
        model: Trained FastText model
        model_path: Path to save model (.ftz or .bin extension)
        metadata: Optional metadata dict to save alongside model
        
    Raises:
        IOError: If model cannot be saved
        
    Example:
        >>> metadata = {
        ...     'model_type': 'baseline',
        ...     'include_title': True,
        ...     'training_samples': 3600000,
        ...     'hyperparameters': {'lr': 0.1, 'epoch': 25}
        ... }
        >>> save_model(model, 'models/baseline/model.ftz', metadata)
    """
    model_path = Path(model_path)
    
    try:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(model_path))
    except Exception as e:
        raise IOError(f"Failed to save model to {model_path}: {str(e)}")
    
    # Save metadata if provided
    if metadata:
        metadata_path = model_path.with_suffix('.json')
        try:
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2)
        except Exception as e:
            raise IOError(f"Failed to save metadata to {metadata_path}: {str(e)}")


def load_model(model_path: str) -> fasttext.FastText._FastText:
    """
    Load a saved FastText model.
    
    Args:
        model_path: Path to saved model file
        
    Returns:
        Loaded FastText model
        
    Raises:
        ModelNotFoundError: If model file doesn't exist
        IOError: If model cannot be loaded
        
    Example:
        >>> model = load_model('models/baseline/model.ftz')
        >>> result = model.test('data/processed/test.txt')
    """
    model_path = Path(model_path)
    
    if not model_path.exists():
        raise ModelNotFoundError(f"Model file not found: {model_path}")
    
    try:
        model = fasttext.load_model(str(model_path))
        return model
    except Exception as e:
        raise IOError(f"Failed to load model from {model_path}: {str(e)}")
