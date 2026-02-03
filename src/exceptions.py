"""
Custom exceptions for the SentimentAnalysis package.

This module defines exception classes used throughout the preprocessing module.
Additional exception classes will be added as training and evaluation modules are implemented.
"""


class DataLoadError(Exception):
    """Exception raised when data loading fails (file not found, cannot be read, etc.)."""
    pass


class InvalidDataError(Exception):
    """Exception raised when data validation fails (empty, missing columns, invalid format, etc.)."""
    pass
