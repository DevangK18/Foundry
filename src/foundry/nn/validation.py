"""Input validation utilities for neural network layers."""

from typing import Any

import numpy as np

from ..core.tensor import Tensor


def validate_tensor(x: Any, name: str = "input") -> None:
    """Validate that input is a Tensor."""
    if not isinstance(x, Tensor):
        raise TypeError(f"Expected input tensor, got {type(x)}")


def validate_dim_size(size: int, name: str = "size") -> None:
    """Validate dimension size."""
    if not isinstance(size, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    if size <= 0:
        raise ValueError(f"{name} must be positive, got {size}")


def validate_dense_input(x: Tensor, input_features: int) -> None:
    """Validate Dense layer input."""
    validate_tensor(x)
    if x.shape[-1] != input_features:
        raise ValueError(
            f"Input tensor must have shape (batch_size, {input_features}), got {x.shape}"
        )


def validate_batchnorm_input(
    x: Tensor, num_features: int, spatial: bool = False
) -> None:
    """Validate BatchNorm input."""
    validate_tensor(x)
    if spatial:  # BatchNorm2D
        if len(x.shape) != 4:
            raise ValueError(
                "Expected 4D input tensor (batch, channels, height, width)"
            )
        if x.shape[1] != num_features:
            raise ValueError("Expected input tensor with given number of channels")
    else:  # BatchNorm1D
        if len(x.shape) != 2:
            raise ValueError(
                f"Expected input tensor with shape (batch_size, {num_features})"
            )
        if x.shape[1] != num_features:
            raise ValueError(
                f"Expected input tensor with shape (batch_size, {num_features})"
            )


def validate_dropout_input(x: Tensor) -> None:
    """Validate Dropout input."""
    if x is None:
        raise ValueError("Expected input tensor, got None")
    validate_tensor(x)


def validate_probability(p: float, name: str = "probability") -> None:
    """Validate probability value."""
    if not isinstance(p, (int, float, np.number)):
        raise TypeError(f"{name} must be a number")
    if not 0 <= p <= 1:
        raise ValueError(f"{name} must be between 0 and 1, got {p}")
