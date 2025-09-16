"""
Activation functions for Foundry.

This module provides various activation functions that can be used as layers
or applied directly to tensors.
"""

import numpy as np

from ..core.autograd import Function
from ..core.tensor import Tensor


class Activation:
    """Base class for activation functions."""

    def __call__(self, x: Tensor) -> Tensor:
        """Apply the activation function to the input tensor."""
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass of the activation function."""
        raise NotImplementedError


class ReLUActivation(Activation):
    """Rectified Linear Unit activation function."""

    def forward(self, x: Tensor) -> Tensor:
        """Apply ReLU activation: max(0, x)."""
        return x.relu()


class SigmoidActivation(Activation):
    """Sigmoid activation function."""

    def forward(self, x: Tensor) -> Tensor:
        """Apply sigmoid activation: 1 / (1 + exp(-x))."""
        return x.sigmoid()


class TanhActivation(Activation):
    """Hyperbolic tangent activation function."""

    def forward(self, x: Tensor) -> Tensor:
        """Apply tanh activation: tanh(x)."""
        return x.tanh()


class SoftmaxActivation(Activation):
    """Softmax activation function."""

    def __init__(self, axis: int = -1):
        """
        Initialize the softmax activation.

        Args:
            axis: Axis along which to apply softmax.
        """
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        """Apply softmax activation."""
        return x.softmax(axis=self.axis)


class LeakyReLUActivation(Activation):
    """Leaky ReLU activation function."""

    def __init__(self, negative_slope: float = 0.01):
        """
        Initialize the Leaky ReLU activation.

        Args:
            negative_slope: Slope for negative inputs.
        """
        self.negative_slope = negative_slope

    def forward(self, x: Tensor) -> Tensor:
        """Apply Leaky ReLU activation."""
        return leaky_relu(x, self.negative_slope)


class ELUActivation(Activation):
    """Exponential Linear Unit activation function."""

    def __init__(self, alpha: float = 1.0):
        """
        Initialize the ELU activation.

        Args:
            alpha: Alpha parameter for ELU.
        """
        self.alpha = alpha

    def forward(self, x: Tensor) -> Tensor:
        """Apply ELU activation."""
        return elu(x, self.alpha)


class GELUActivation(Activation):
    """Gaussian Error Linear Unit activation function."""

    def forward(self, x: Tensor) -> Tensor:
        """Apply GELU activation."""
        return gelu(x)


class SwishActivation(Activation):
    """Swish activation function (x * sigmoid(x))."""

    def forward(self, x: Tensor) -> Tensor:
        """Apply Swish activation."""
        return x * x.sigmoid()


class MishActivation(Activation):
    """Mish activation function (x * tanh(softplus(x)))."""

    def forward(self, x: Tensor) -> Tensor:
        """Apply Mish activation."""
        return mish(x)


# Convenience functions for direct tensor operations
def relu(x: Tensor) -> Tensor:
    """Apply ReLU activation to a tensor."""
    return x.relu()


def sigmoid(x: Tensor) -> Tensor:
    """Apply sigmoid activation to a tensor."""
    return x.sigmoid()


def tanh(x: Tensor) -> Tensor:
    """Apply tanh activation to a tensor."""
    return x.tanh()


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Apply softmax activation to a tensor."""
    return x.softmax(axis=axis)


class LeakyReLUFunction(Function):
    """Leaky ReLU function implementation for autograd."""

    def forward(self, x: Tensor, negative_slope: float = 0.01):
        from ..core.tensor import Tensor

        self.saved_tensors.append(x)
        self.negative_slope = negative_slope

        result = Tensor(
            np.where(x.data > 0, x.data, negative_slope * x.data),
            requires_grad=x.requires_grad,
            _children=(x,) if x.requires_grad else (),
        )
        return result

    def backward(self, gradient: np.ndarray):
        x = self.saved_tensors[0]
        mask = x.data > 0
        grad = np.where(mask, gradient, gradient * self.negative_slope)
        return (grad,)


def leaky_relu(x: Tensor, negative_slope: float = 0.01) -> Tensor:
    """Apply Leaky ReLU activation to a tensor."""
    return LeakyReLUFunction()(x, negative_slope=negative_slope)


class ELUFunction(Function):
    """ELU function implementation for autograd."""

    def forward(self, x: Tensor, alpha: float = 1.0):
        from ..core.tensor import Tensor

        self.saved_tensors.append(x)
        self.alpha = alpha

        # Clip extreme negative values for numerical stability
        clipped = np.clip(x.data, -88.0, None)
        exp_result = np.exp(clipped)
        result_data = np.where(x.data > 0, x.data, alpha * (exp_result - 1))

        result = Tensor(
            result_data,
            requires_grad=x.requires_grad,
            _children=(x,) if x.requires_grad else (),
        )
        return result

    def backward(self, gradient: np.ndarray):
        x = self.saved_tensors[0]
        mask = x.data > 0
        exp_neg = np.exp(np.clip(x.data, -88.0, None))
        grad = np.where(mask, gradient, gradient * self.alpha * exp_neg)
        return (grad,)


def elu(x: Tensor, alpha: float = 1.0) -> Tensor:
    """Apply ELU activation to a tensor."""
    return ELUFunction()(x, alpha=alpha)


def gelu(x: Tensor) -> Tensor:
    """Apply GELU activation to a tensor."""
    # GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
    sqrt_2_over_pi = np.sqrt(2 / np.pi)
    inner = sqrt_2_over_pi * (x.data + 0.044715 * x.data**3)
    tanh_inner = np.tanh(inner)
    result_data = 0.5 * x.data * (1 + tanh_inner)

    from ..core.tensor import Tensor

    return Tensor(
        result_data,
        requires_grad=x.requires_grad,
        _children=(x,) if x.requires_grad else (),
    )


def swish(x: Tensor) -> Tensor:
    """Apply Swish activation to a tensor."""
    return x * x.sigmoid()


def mish(x: Tensor) -> Tensor:
    """Apply Mish activation to a tensor."""
    # Mish(x) = x * tanh(softplus(x))
    # softplus(x) = log(1 + exp(x))
    clipped = np.clip(x.data, -15.0, 15.0)
    softplus = np.log(1 + np.exp(clipped))
    tanh_softplus = np.tanh(softplus)
    result_data = x.data * tanh_softplus

    from ..core.tensor import Tensor

    return Tensor(
        result_data,
        requires_grad=x.requires_grad,
        _children=(x,) if x.requires_grad else (),
    )
