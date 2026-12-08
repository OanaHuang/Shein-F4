"""Validate model inputs and save or load project artifacts."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .features import FEATURE_COLUMNS


def finite_vector(values, name='values', positive=False) -> np.ndarray:
    result = np.asarray(values, dtype='float64')
    if result.ndim != 1 or len(result) == 0 or not np.isfinite(result).all():
        raise ValueError(f'{name} must be a nonempty finite vector')
    if positive and not (result > 0).all():
        raise ValueError(f'{name} must be strictly positive')
    return result


def positive_prediction(values, minimum: float = 1e-6) -> np.ndarray:
    result = finite_vector(values, 'predictions')
    if not np.isfinite(minimum) or minimum <= 0:
        raise ValueError('minimum prediction must be finite and positive')
    return np.maximum(result, minimum)


def _validate_matrix(matrix: pd.DataFrame):
    if not isinstance(matrix, pd.DataFrame) or matrix.empty or matrix.columns.duplicated().any():
        raise ValueError('Model matrix must be a nonempty DataFrame with unique columns')
    extra = set(matrix.columns) - set(FEATURE_COLUMNS)
    if extra:
        raise ValueError(f'Unsupported or forbidden model features: {sorted(extra)}')
    for column in matrix:
        if not is_numeric_dtype(matrix[column]) or np.isinf(matrix[column].to_numpy()).any():
            raise ValueError(f'Model feature must be numeric without infinity: {column}')


def save_model(model, path):
    """Only load these pickle artifacts from trusted local project runs."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as stream:
        pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)


def load_model(path):
    """Load a trusted local artifact, never an arbitrary downloaded pickle."""
    with Path(path).open('rb') as stream:
        return pickle.load(stream)
