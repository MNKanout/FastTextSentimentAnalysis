"""
Data classes and containers for the sentiment analysis project.

This module contains dataclasses that provide consistent interfaces
for passing data between modules.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any

import fasttext
import optuna


@dataclass
class TrainingResult:
    """
    Container for training results with consistent structure.
    
    This class provides a unified return type for all training methods,
    making it easier to work with training outputs regardless of the
    method used (baseline, autotune, or optuna).
    
    Attributes:
        model: Trained FastText model
        method: Training method used ('baseline', 'autotune', 'optuna')
        hyperparameters: Final hyperparameters used for training
        study: Optuna study object (only for method='optuna', None otherwise)
        metadata: Additional training metadata (timestamp, duration, etc.)
    """
    model: fasttext.FastText._FastText
    method: str
    hyperparameters: Dict[str, Any]
    study: Optional[optuna.Study] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Add timestamp and method to metadata automatically."""
        self.metadata['trained_at'] = datetime.now().isoformat()
        self.metadata['method'] = self.method
