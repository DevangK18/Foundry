"""Tests for optimization algorithms."""

import numpy as np
import pytest

from foundry.core.tensor import Tensor
from foundry.optim.optimizers import SGD, Adam, RMSprop


def test_optimizer_initialization():
    """Test optimizer parameter validation."""
    params = [Tensor(np.random.randn(3, 3), requires_grad=True)]

    # Test invalid learning rate
    with pytest.raises(ValueError, match="Learning rate must be positive.*"):
        SGD(params, lr=-0.1)

    # Test invalid momentum
    with pytest.raises(ValueError, match="Momentum must be between 0 and 1.*"):
        SGD(params, momentum=1.5)

    # Test invalid weight decay
    with pytest.raises(ValueError, match="Weight decay must be non-negative.*"):
        SGD(params, weight_decay=-0.1)

    # Test invalid max_grad_norm
    with pytest.raises(ValueError, match="max_grad_norm must be positive.*"):
        SGD(params, max_grad_norm=-1.0)


def test_gradient_clipping():
    """Test gradient clipping functionality."""
    # Create a parameter with large gradients
    param = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
    param.grad = np.array([[10.0, 20.0], [30.0, 40.0]])  # Large gradients

    # Test SGD with gradient clipping
    max_grad_norm = 1.0
    optimizer = SGD([param], lr=0.1, max_grad_norm=max_grad_norm)

    # Store original gradient for comparison
    original_grad = param.grad.copy()

    # Apply gradient clipping
    optimizer.clip_gradients()

    # Check that gradient norm is now at most max_grad_norm
    grad_norm = np.sqrt(np.sum(param.grad**2))
    assert grad_norm <= max_grad_norm + 1e-6, "Gradient norm exceeds max_grad_norm"

    # Check that gradients were scaled proportionally
    scale = np.linalg.norm(param.grad) / np.linalg.norm(original_grad)
    assert np.allclose(param.grad, original_grad * scale)


def test_adam_initialization():
    """Test Adam optimizer initialization."""
    params = [Tensor(np.random.randn(3, 3), requires_grad=True)]

    # Test invalid beta parameters
    with pytest.raises(ValueError, match="Invalid beta parameter.*"):
        Adam(params, betas=(1.1, 0.999))

    # Test invalid epsilon
    with pytest.raises(ValueError, match="Invalid epsilon value.*"):
        Adam(params, eps=-1e-8)


def test_rmsprop_initialization():
    """Test RMSprop optimizer initialization."""
    params = [Tensor(np.random.randn(3, 3), requires_grad=True)]

    # Test invalid alpha
    with pytest.raises(ValueError, match="Invalid alpha parameter.*"):
        RMSprop(params, alpha=1.5)

    # Test invalid epsilon
    with pytest.raises(ValueError, match="Invalid epsilon value.*"):
        RMSprop(params, eps=-1e-8)


def test_optimization_with_clipping():
    """Test optimization process with gradient clipping."""
    # Test a single parameter case first
    param = Tensor(np.random.randn(2, 2), requires_grad=True)
    # Set a large gradient that should be clipped
    param.grad = np.ones_like(param.data) * 10.0

    optimizer = SGD([param], lr=0.01, max_grad_norm=1.0)

    # Test gradient clipping directly
    optimizer.clip_gradients()
    grad_norm = np.sqrt(np.sum(param.grad**2))
    assert (
        grad_norm <= 1.0 + 1e-6
    ), f"Gradient norm {grad_norm} exceeds max_grad_norm 1.0"

    # Clean up
    optimizer.zero_grad()


def test_optimizer_state():
    """Test optimizer state maintenance."""
    param = Tensor(np.random.randn(2, 2), requires_grad=True)

    # Test momentum state in SGD
    sgd = SGD([param], momentum=0.9)
    assert id(param) in sgd.velocity
    assert sgd.velocity[id(param)].shape == param.shape

    # Test moment estimates in Adam
    adam = Adam([param])
    assert id(param) in adam.m
    assert id(param) in adam.v
    assert adam.m[id(param)].shape == param.shape
    assert adam.v[id(param)].shape == param.shape

    # Test running average in RMSprop
    rmsprop = RMSprop([param], momentum=0.9)
    assert id(param) in rmsprop.square_avg
    assert id(param) in rmsprop.momentum_buffer
    assert rmsprop.square_avg[id(param)].shape == param.shape
    assert rmsprop.momentum_buffer[id(param)].shape == param.shape


if __name__ == "__main__":
    pytest.main([__file__])
