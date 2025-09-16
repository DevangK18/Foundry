"""Tests for neural network layers."""

import numpy as np
import pytest

from foundry.core.tensor import Tensor
from foundry.nn.layers import BatchNorm1D, Dense, Dropout


def test_dense_layer_validation():
    """Test input validation for Dense layer."""
    # Test valid initialization
    layer = Dense(10, 5)
    assert layer.input_features == 10
    assert layer.output_features == 5

    # Test invalid input dimensions
    with pytest.raises(ValueError, match="Input tensor must have shape.*"):
        x = Tensor(np.random.randn(5, 8))  # Wrong input features
        layer.forward(x)

    # Test invalid activation
    with pytest.raises(ValueError, match="Unsupported activation.*"):
        Dense(10, 5, activation="invalid")

    # Test invalid weight initialization
    with pytest.raises(ValueError, match="Unsupported initialization method.*"):
        Dense(10, 5, weight_init="invalid")

    # Test negative dimensions
    with pytest.raises(ValueError, match=".*must be positive.*"):
        Dense(-1, 5)
    with pytest.raises(ValueError, match=".*must be positive.*"):
        Dense(10, -5)


def test_batchnorm1d_validation():
    """Test input validation for BatchNorm1D layer."""
    # Test valid initialization
    layer = BatchNorm1D(10)

    # Test invalid number of features
    with pytest.raises(ValueError, match=".*must be positive.*"):
        BatchNorm1D(0)

    # Test invalid momentum
    with pytest.raises(ValueError, match="momentum must be between 0 and 1.*"):
        BatchNorm1D(10, momentum=1.5)

    # Test invalid epsilon
    with pytest.raises(ValueError, match="eps must be positive.*"):
        BatchNorm1D(10, eps=-1e-5)

    # Test input shape validation
    x = Tensor(np.random.randn(32, 8))  # Wrong feature dimension
    with pytest.raises(ValueError, match="Expected input tensor with.*"):
        layer.forward(x)


def test_dropout_validation():
    """Test input validation for Dropout layer."""
    # Test valid initialization
    layer = Dropout(0.5)

    # Test invalid probability
    with pytest.raises(ValueError, match=".*must be between 0 and 1.*"):
        Dropout(-0.1)
    with pytest.raises(ValueError, match=".*must be between 0 and 1.*"):
        Dropout(1.1)

    # Test input validation - basic tensor input should work
    x = Tensor(np.random.randn(32, 10))
    output = layer.forward(x)  # Should work
    assert output.shape == x.shape


def test_layer_mode_switching():
    """Test layer training/eval mode switching."""
    layers = [Dense(10, 5), BatchNorm1D(10), Dropout(0.5)]

    for layer in layers:
        assert layer.training is True  # Default mode

        layer.eval()
        assert layer.training is False

        layer.train()
        assert layer.training is True


def test_dense_forward_pass():
    """Test Dense layer forward pass."""
    layer = Dense(3, 2)
    x = Tensor(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    output = layer.forward(x)
    assert output.shape == (2, 2)


def test_batchnorm1d_forward_pass():
    """Test BatchNorm1D layer forward pass."""
    layer = BatchNorm1D(3)
    x = Tensor(np.random.randn(4, 3))  # Batch size 4, features 3
    output = layer.forward(x)
    assert output.shape == x.shape


def test_dropout_forward_pass():
    """Test Dropout layer forward pass."""
    layer = Dropout(0.5)
    x = Tensor(np.random.randn(10, 5))

    # In training mode
    layer.train()
    output_train = layer.forward(x)
    assert output_train.shape == x.shape

    # In evaluation mode
    layer.eval()
    output_eval = layer.forward(x)
    assert output_eval.shape == x.shape
    assert np.array_equal(output_eval.data, x.data)  # Should be unchanged in eval mode


if __name__ == "__main__":
    pytest.main([__file__])
