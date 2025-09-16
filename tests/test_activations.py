"""Comprehensive tests for activation functions."""

import numpy as np
import pytest

from foundry.core.tensor import Tensor
from foundry.nn.activations import (
    ELUActivation,
    GELUActivation,
    LeakyReLUActivation,
    MishActivation,
    ReLUActivation,
    SigmoidActivation,
    SoftmaxActivation,
    SwishActivation,
    TanhActivation,
    elu,
    gelu,
    leaky_relu,
    mish,
    relu,
    sigmoid,
    softmax,
    swish,
    tanh,
)


# Test data
@pytest.fixture
def test_data():
    """Provide test input data."""
    return Tensor(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]), requires_grad=True)


def test_activation_base_classes():
    """Test activation class interfaces."""
    activations = [
        ReLUActivation(),
        SigmoidActivation(),
        TanhActivation(),
        SoftmaxActivation(),
        LeakyReLUActivation(),
        ELUActivation(),
        GELUActivation(),
        SwishActivation(),
        MishActivation(),
    ]
    x = Tensor(np.array([1.0, 2.0]), requires_grad=True)

    for activation in activations:
        # Test __call__ method
        y1 = activation(x)
        # Test forward method
        y2 = activation.forward(x)
        assert np.array_equal(y1.data, y2.data)
        assert y1.requires_grad == x.requires_grad


def test_activation_numerical_ranges(test_data):
    """Test activation functions produce values in expected ranges."""
    # ReLU: [0, inf)
    y = relu(test_data)
    assert np.all(y.data >= 0)

    # Sigmoid: (0, 1)
    y = sigmoid(test_data)
    assert np.all(y.data > 0) and np.all(y.data < 1)

    # Tanh: (-1, 1)
    y = tanh(test_data)
    assert np.all(y.data > -1) and np.all(y.data < 1)

    # Softmax: (0, 1) and sums to 1
    y = softmax(test_data)
    assert np.all(y.data > 0) and np.all(y.data < 1)
    assert np.allclose(np.sum(y.data), 1.0)


def test_activation_gradients(test_data):
    """Test gradient computation for all activation functions."""
    activations = [
        (relu, lambda x: np.where(x > 0, 1.0, 0.0)),
        (
            sigmoid,
            lambda x: sigmoid(Tensor(x, requires_grad=False)).data
            * (1 - sigmoid(Tensor(x, requires_grad=False)).data),
        ),
        (tanh, lambda x: 1 - tanh(Tensor(x, requires_grad=False)).data ** 2),
        (lambda x: leaky_relu(x, 0.1), lambda x: np.where(x > 0, 1.0, 0.1)),
    ]

    for activation_fn, grad_fn in activations:
        x = test_data.detach()
        x.requires_grad = True
        y = activation_fn(x)
        y.backward(np.ones_like(y.data))

        expected_grad = grad_fn(x.data)
        assert np.allclose(x.grad, expected_grad, rtol=1e-5)


def test_leaky_relu_slope():
    """Test LeakyReLU with different negative slopes."""
    x = Tensor(np.array([-1.0, 1.0]))
    slopes = [0.01, 0.1, 0.3]

    for slope in slopes:
        y = leaky_relu(x, negative_slope=slope)
        assert np.allclose(y.data[0], -slope)
        assert np.allclose(y.data[1], 1.0)


def test_elu_alpha():
    """Test ELU with different alpha values."""
    x = Tensor(np.array([-1.0, 1.0]))
    alphas = [0.1, 1.0, 2.0]

    for alpha in alphas:
        y = elu(x, alpha=alpha)
        expected_neg = alpha * (np.exp(-1.0) - 1)
        assert np.allclose(y.data[0], expected_neg, rtol=1e-5)
        assert np.allclose(y.data[1], 1.0)


def test_activation_stability():
    """Test numerical stability of activation functions."""
    # Test with extreme values
    x = Tensor(np.array([-1e3, -1e2, 0.0, 1e2, 1e3]))

    # All these should run without numerical overflow
    activations = [
        relu,
        sigmoid,
        tanh,
        softmax,
        lambda x: leaky_relu(x, 0.01),
        lambda x: elu(x, 1.0),
        gelu,
        swish,
        mish,
    ]

    for activation in activations:
        y = activation(x)
        assert not np.any(np.isnan(y.data))
        assert not np.any(np.isinf(y.data))


def test_activation_shapes():
    """Test activation functions preserve input shapes."""
    shapes = [(1,), (2, 3), (2, 3, 4)]

    for shape in shapes:
        x = Tensor(np.random.randn(*shape))
        activations = [
            relu,
            sigmoid,
            tanh,
            lambda x: leaky_relu(x, 0.01),
            lambda x: elu(x, 1.0),
            gelu,
            swish,
            mish,
        ]

        for activation in activations:
            y = activation(x)
            assert y.shape == x.shape


def test_softmax_axes():
    """Test softmax along different axes."""
    np.random.seed(42)  # For reproducible results
    x = Tensor(np.random.randn(2, 3, 4))

    for axis in range(x.ndim):
        y = softmax(x, axis=axis)
        # Sum along softmax axis should be 1
        sum_along_axis = np.sum(y.data, axis=axis)
        assert np.allclose(sum_along_axis, 1.0)


def test_gelu_accuracy():
    """Test GELU implementation matches the mathematical definition."""
    x = Tensor(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
    y = gelu(x)

    # GELU(x) = 0.5x(1 + tanh(sqrt(2/π)(x + 0.044715x³)))
    sqrt_2_over_pi = np.sqrt(2 / np.pi)
    expected = (
        0.5 * x.data * (1 + np.tanh(sqrt_2_over_pi * (x.data + 0.044715 * x.data**3)))
    )
    assert np.allclose(y.data, expected, rtol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__])
