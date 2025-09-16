"""Tests for weight initialization methods."""

import numpy as np
import pytest

from foundry.nn.layers import BatchNorm1D, Dense


def test_xavier_uniform_initialization():
    """Test Xavier uniform initialization."""
    input_dim = 100
    output_dim = 50

    # Test Dense layer
    dense = Dense(input_dim, output_dim, weight_init="xavier_uniform")
    bound = np.sqrt(6.0 / (input_dim + output_dim))
    assert np.all(dense.weight.data >= -bound)
    assert np.all(dense.weight.data <= bound)


def test_he_uniform_initialization():
    """Test He uniform initialization."""
    input_dim = 100
    output_dim = 50

    # Test Dense layer
    dense = Dense(input_dim, output_dim, weight_init="he_uniform")
    bound = np.sqrt(6.0 / input_dim)
    assert np.all(dense.weight.data >= -bound)
    assert np.all(dense.weight.data <= bound)


def test_xavier_normal_initialization():
    """Test Xavier normal initialization."""
    input_dim = 1000  # Large dimension for better statistics
    output_dim = 500

    # Test Dense layer
    dense = Dense(input_dim, output_dim, weight_init="xavier_normal")
    std = np.sqrt(2.0 / (input_dim + output_dim))
    # Check mean and std (allowing for some statistical variation)
    assert abs(np.mean(dense.weight.data)) < 0.1
    assert abs(np.std(dense.weight.data) - std) < 0.1


def test_he_normal_initialization():
    """Test He normal initialization."""
    input_dim = 1000  # Large dimension for better statistics
    output_dim = 500

    # Test Dense layer
    dense = Dense(input_dim, output_dim, weight_init="he_normal")
    std = np.sqrt(2.0 / input_dim)
    # Check mean and std (allowing for some statistical variation)
    assert abs(np.mean(dense.weight.data)) < 0.1
    assert abs(np.std(dense.weight.data) - std) < 0.1


def test_invalid_initialization():
    """Test invalid initialization method handling."""
    with pytest.raises(ValueError, match="Unsupported initialization method.*"):
        Dense(10, 5, weight_init="invalid_method")


def test_batchnorm_initialization():
    """Test BatchNorm1D parameter initialization."""
    num_features = 10
    bn = BatchNorm1D(num_features)

    # Test weight (gamma) initialization
    assert bn.weight.shape == (num_features,)
    assert np.all(bn.weight.data == 1.0)

    # Test bias (beta) initialization
    assert bn.bias.shape == (num_features,)
    assert np.all(bn.bias.data == 0.0)

    # Test running_mean initialization
    assert bn.running_mean.shape == (num_features,)
    assert np.all(bn.running_mean == 0.0)

    # Test running_var initialization
    assert bn.running_var.shape == (num_features,)
    assert np.all(bn.running_var == 1.0)


if __name__ == "__main__":
    pytest.main([__file__])
