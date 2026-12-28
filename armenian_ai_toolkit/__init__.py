"""Offline utilities for Armenian NLP and AI dataset preparation."""
from .text import normalize, tokenize, analyze, to_latin
from .classifier import TextClassifier
from .dataset import DatasetReport, validate_dataset

__all__ = ["normalize", "tokenize", "analyze", "to_latin",
           "DatasetReport", "validate_dataset", "TextClassifier"]
__version__ = "0.1.0"
