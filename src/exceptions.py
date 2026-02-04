"""
Custom exceptions for the SentimentAnalysis package.

This module defines exception classes used throughout the preprocessing and training modules.
Additional exception classes will be added as evaluation modules are implemented.
"""


class DataLoadError(Exception):
    """Exception raised when data loading fails (file not found, cannot be read, etc.)."""
    pass


class InvalidDataError(Exception):
    """Exception raised when data validation fails (empty, missing columns, invalid format, etc.)."""
    pass


class TrainingError(Exception):
    """Exception raised when model training fails."""
    pass


class ModelNotFoundError(Exception):
    """Exception raised when a model file cannot be found."""
    pass
